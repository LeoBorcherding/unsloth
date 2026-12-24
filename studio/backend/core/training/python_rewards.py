# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Python GRPO rewards: user code scored in one long-lived worker inside the OS sandbox.

The worker is launched through the same ``os_sandbox`` path as the chat Python tool (MXC on Windows,
bubblewrap on Linux, Seatbelt on macOS), always in ``required`` mode: a host that cannot start the
sandbox runs no reward code. The server process only parses the code (``ast``); it never runs it.
"""

from __future__ import annotations

import ast
import atexit
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.training import reward_worker_main as _worker_io

try:
    import resource as _resource
except ImportError:  # Windows
    _resource = None

logger = logging.getLogger(__name__)

ENTRY = _worker_io.ENTRY
MAX_CODE_CHARS = 20_000
MAX_SCORE = _worker_io.MAX_SCORE
READY_TIMEOUT_SECONDS = 120.0
BATCH_TIMEOUT_SECONDS = 300.0
HEARTBEAT_SECONDS = 10.0
_POLL_SECONDS = 0.002
_WORKER_SOURCE = Path(__file__).with_name("reward_worker_main.py")
# TRL passes these next to the dataset columns; none of them mean anything outside the trainer.
_TRAINER_KWARGS = frozenset(
    {"trainer_state", "completion_ids", "log_extra", "log_metric", "environments"}
)
_HASH_ANSWER = re.compile(r"####[ \t]*([^\n]+?)\s*\Z")
TEMPLATE_HINT = f"def {ENTRY}(prompts, completions, **kwargs)"


class PythonRewardError(RuntimeError):
    pass


def validate_code(code: Optional[str]) -> None:
    """Parses only, never runs: the code must define ``reward`` taking ``completions`` (or **kwargs)."""
    from core.training.grpo import GRPOConfigError

    if not (code or "").strip():
        raise GRPOConfigError(f"The python reward needs code that defines {TEMPLATE_HINT}.")
    if len(code) > MAX_CODE_CHARS:
        raise GRPOConfigError(f"Python reward code is limited to {MAX_CODE_CHARS:,} characters.")
    try:
        tree = ast.parse(code, "<reward>")
    except SyntaxError as exc:
        raise GRPOConfigError(
            f"The python reward has a syntax error on line {exc.lineno}: {exc.msg}."
        ) from None
    except ValueError as exc:  # null bytes
        raise GRPOConfigError(f"The python reward cannot be parsed: {exc}.") from None
    entry = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == ENTRY:
            entry = node
    if entry is None:
        raise GRPOConfigError(f"The python reward must define {TEMPLATE_HINT} at the top level.")
    if isinstance(entry, ast.AsyncFunctionDef):
        raise GRPOConfigError(f"The python reward's {ENTRY} must be a plain def, not async def.")
    args = entry.args
    named = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    if args.posonlyargs:
        raise GRPOConfigError(
            f"The python reward's {ENTRY} is called with keyword arguments; drop the positional-only marker."
        )
    if "completions" not in named and args.kwarg is None:
        raise GRPOConfigError(
            f"The python reward's {ENTRY} must take completions (or **kwargs): {TEMPLATE_HINT}."
        )


def sandbox_refusal() -> Optional[str]:
    """Why Python rewards cannot run on this host, in plain words, or None when the OS sandbox is there."""
    from core.inference import os_sandbox

    capability = os_sandbox.capability_snapshot(
        execution_kind = "python", selected_executable = sys.executable
    )
    if capability.available:
        return None
    return refusal_text(capability.reason, capability.remediation)


def refusal_text(reason: str, remediation: str = "") -> str:
    from core.inference.os_sandbox import _FALLBACK_NOTE

    # The remediation is written for the chat tools, whose fallback does not apply to rewards.
    detail = (remediation or "").replace(_FALLBACK_NOTE, "").strip()
    if not detail:
        # "OS_ISOLATION_UNAVAILABLE: ... SandboxUnavailableError: why" -> "why"
        detail = re.sub(r"^(?:[A-Z_]+:\s*)?(?:.*?\b\w+Error:\s*)?", "", str(reason)).strip()
        detail = detail[:1].upper() + detail[1:]
        if detail and not detail.endswith("."):
            detail += "."
    return " ".join(
        f"Python rewards run only inside the OS sandbox, and this system cannot start it. {detail}".split()
    )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _jsonable(tolist())
    return str(value)


def _final_answers(kwargs: dict[str, Any]) -> dict[str, Any]:
    # GSM8K answers end in "#### 72"; the notebooks strip that before their rewards see it, so Python
    # rewards get the bare answer too, with the full text under answer_raw.
    answers = kwargs.get("answer")
    if not isinstance(answers, (list, tuple)):
        return kwargs
    parsed = []
    for value in answers:
        match = _HASH_ANSWER.search(value) if isinstance(value, str) else None
        parsed.append(match.group(1) if match else value)
    return {"answer_raw": list(answers), **kwargs, "answer": parsed}


def _safe_env(workdir: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": workdir,
        "TMP": workdir,
        "TEMP": workdir,
        "TMPDIR": workdir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    for key in ("SystemRoot", "PATHEXT", "VIRTUAL_ENV"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _kill_tree(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                timeout = 10,
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check = False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - fall through to a plain kill
        pass
    try:
        proc.kill()
        proc.wait(timeout = 10)
    except Exception:  # noqa: BLE001
        pass


def _kill_group(proc, job = None) -> None:
    # The worker leads its own group (setsid), so a reward's children stay in it after the worker exits.
    if job is not None:
        try:
            job.terminate()
        except Exception:  # noqa: BLE001
            pass
        job.close()
        return
    if os.name == "nt" or proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


# Reward code is user code: one worker must not fill the disk or memory. No CPU cap, since one
# worker scores a whole run; the batch timeout bounds a stuck call.
REWARD_FSIZE_BYTES = 100 * 1024 * 1024
# RLIMIT_FSIZE caps one file (and Windows has none), so the host also caps the folder as a whole.
REWARD_WORKDIR_BYTES = 1024 * 1024 * 1024
REWARD_WORKDIR_ENTRIES = 100_000
REWARD_NOFILE = 4096
REWARD_NPROC = 10000
_QUOTA_CHECK_SECONDS = 1.0
_REPLY_LIMIT_BYTES = 16 * 1024 * 1024
# Resolved before the fork: the settings store cannot be read in the child.
_reward_as_bytes: Optional[int] = None


def _reward_worker_preexec() -> None:
    os.setsid()
    if _resource is None:
        return
    limits = [
        (_resource.RLIMIT_FSIZE, REWARD_FSIZE_BYTES),
        (_resource.RLIMIT_NOFILE, REWARD_NOFILE),
        (getattr(_resource, "RLIMIT_NPROC", None), REWARD_NPROC),
        (_resource.RLIMIT_AS, _reward_as_bytes),
    ]
    for limit, value in limits:
        if limit is None or value is None:
            continue
        try:
            _soft, hard = _resource.getrlimit(limit)
            target = value if hard == _resource.RLIM_INFINITY else min(value, hard)
            _resource.setrlimit(limit, (target, target))
        except (ValueError, OSError):
            pass


def _tree_cpu(pids) -> float:
    try:
        import psutil
    except ImportError:
        return 0.0
    total = 0.0
    for pid in pids:
        try:
            t = psutil.Process(pid).cpu_times()
            total += t.user + t.system
        except Exception:  # noqa: BLE001 - a process that just exited
            continue
    return total


_sandbox_check = None


def _seatbelt_members(workdir: Optional[str]) -> list[int]:
    """Every process in this worker's Seatbelt sandbox, including one a reward moved out of the worker's
    group and tree (setsid, then fork). macOS has no pid namespace, so membership is read from the
    sandbox itself: may write the worker's folder, may not write the temp folder holding it."""
    global _sandbox_check
    if sys.platform != "darwin" or not workdir:
        return []
    try:
        import ctypes
        import psutil

        if _sandbox_check is None:
            check = ctypes.CDLL(None).sandbox_check
            # Variadic: the path goes as a fourth argument beyond these.
            check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            check.restype = ctypes.c_int
            _sandbox_check = check
        pids = psutil.pids()
    except Exception:  # noqa: BLE001 - the tracked pids still apply
        return []
    own, parent = (ctypes.c_char_p(p.encode()) for p in (workdir, os.path.dirname(workdir)))

    def writable(pid, path):
        return _sandbox_check(pid, b"file-write-data", 1, path) == 0

    me = os.getpid()
    return [
        p
        for p in pids
        if p != me
        and _sandbox_check(p, None, 0) == 1
        and writable(p, own)
        and not writable(p, parent)
    ]


def _tree_rss(pid: int) -> int:
    # RLIMIT_AS is per process (and refused on macOS): the host sums the tree.
    try:
        import psutil
        procs = [psutil.Process(pid)]
        procs += procs[0].children(recursive = True)
    except Exception:  # noqa: BLE001 - a worker that just exited
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except Exception:  # noqa: BLE001
            continue
    return total


def _workdir_over_quota(root: str) -> bool:
    total = entries = 0
    stack = [root]
    while stack:
        try:
            it = os.scandir(stack.pop())
        except OSError:
            continue
        with it:
            for entry in it:
                entries += 1
                try:
                    if entry.is_dir(follow_symlinks = False):
                        stack.append(entry.path)
                    else:
                        st = entry.stat(follow_symlinks = False)
                        # Allocated blocks too: fallocate(KEEP_SIZE) takes disk without growing st_size.
                        total += max(st.st_size, getattr(st, "st_blocks", 0) * 512)
                except OSError:
                    continue
                if total > REWARD_WORKDIR_BYTES or entries > REWARD_WORKDIR_ENTRIES:
                    return True
    return False


WORKDIR_PREFIX = "unsloth-rewards-"


def _sweep_orphan_workdirs() -> None:
    # A host killed hard never runs close(); a live host rewrites "alive" every few seconds.
    stale = time.time() - 2 * _worker_io.ALIVE_TIMEOUT_SECONDS
    try:
        entries = list(os.scandir(tempfile.gettempdir()))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(WORKDIR_PREFIX):
            continue
        try:
            if not entry.is_dir(follow_symlinks = False):
                continue
            try:
                seen = os.lstat(os.path.join(entry.path, "alive")).st_mtime
            except FileNotFoundError:
                seen = entry.stat(follow_symlinks = False).st_mtime
            if seen < stale:
                shutil.rmtree(entry.path, ignore_errors = True)
        except OSError:
            continue


def _checked_result(result: Any, names: list[str], n: int) -> tuple[dict, dict]:
    """The worker's reply checked again here, since reward code runs in the worker and can write it."""
    result = result if isinstance(result, dict) else {}
    scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
    errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
    good: dict[str, list[Optional[float]]] = {}
    bad: dict[str, str] = {}
    for name in names:
        values = scores.get(name)
        if name in errors:
            bad[name] = str(errors[name])[:2000]
        elif not isinstance(values, list):
            bad[name] = "returned no scores"
        elif len(values) != n:
            bad[name] = f"returned {len(values)} scores for {n} completions"
        elif not all(
            v is None
            or (
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                # False for NaN and infinity too; isfinite() raises on an int past the float range.
                and abs(v) <= MAX_SCORE
            )
            for v in values
        ):
            bad[name] = "returned a score that is not None or a number from -1,000,000 to 1,000,000"
        else:
            good[name] = [None if v is None else float(v) for v in values]
    return good, bad


class RewardWorker:
    """One sandboxed process holding every Python reward of a run. ``mode`` is the os_sandbox mode;
    Studio always asks for ``required``, and only the tests pass another."""

    def __init__(
        self,
        specs: list[dict],
        *,
        mode: str = "required",
        batch_timeout: float = BATCH_TIMEOUT_SECONDS,
        strict: bool = True,
    ):
        self.specs = [{"name": s["name"], "code": s["code"]} for s in specs]
        self.mode = mode
        # Training refuses a reward that does not load; the test endpoint reports it per reward.
        self.strict = strict
        self.batch_timeout = batch_timeout
        self.backend: Optional[str] = None
        self.load_errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._seq = 0
        self._proc = None
        self._job = None
        self._prepared = None
        self._workdir: Optional[str] = None
        self._closed = threading.Event()
        self._over_quota: Optional[str] = None
        self._ready = False
        self._batches = 0
        # Every process seen in the worker tree (pid -> start time), so one that later leaves it is still killed.
        self._seen: dict[int, float] = {}

    def _heartbeat(self) -> None:
        # Without this a crashed trainer would leave the worker polling until its own timeout.
        last = None
        while not self._closed.wait(HEARTBEAT_SECONDS):
            if self._check_quota():
                return
            last = self._check_idle_cpu(last)
            if self._over_quota:
                return
            try:
                # Rewritten, not touched: touch() would follow a link the reward put there.
                _worker_io.put(os.path.join(self._workdir, "alive"), {})
            except (OSError, TypeError):
                return

    def start(self) -> "RewardWorker":
        from core.inference import os_sandbox

        if self._workdir is not None:
            raise PythonRewardError("This reward worker was already started.")
        global _reward_as_bytes
        try:
            from utils import sandbox_memory_limit
            _reward_as_bytes = sandbox_memory_limit.memory_limit_bytes()
        except Exception:  # noqa: BLE001 - no memory cap rather than no worker
            _reward_as_bytes = None
        _sweep_orphan_workdirs()
        self._workdir = tempfile.mkdtemp(prefix = WORKDIR_PREFIX)
        Path(self._workdir, "alive").touch()
        shutil.copyfile(_WORKER_SOURCE, os.path.join(self._workdir, "worker.py"))
        try:
            try:
                self._prepared = os_sandbox.prepare_tool_launch(
                    os_sandbox.ToolLaunchPlan(
                        argv = (sys.executable, "-u", os.path.join(self._workdir, "worker.py")),
                        workdir = self._workdir,
                        env = _safe_env(self._workdir),
                        preexec_fn = None if os.name == "nt" else _reward_worker_preexec,
                        requested_mode = self.mode,
                        execution_kind = "python",
                        model_cache_read_only = True,
                    )
                )
            except os_sandbox.SandboxUnavailableError as exc:
                raise PythonRewardError(refusal_text(str(exc), exc.remediation)) from exc
            popen_kwargs: dict[str, Any] = {
                "cwd": self._prepared.workdir,
                "env": self._prepared.env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "close_fds": self._prepared.close_fds,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                popen_kwargs["preexec_fn"] = self._prepared.preexec_fn
                if self._prepared.pass_fds:
                    popen_kwargs["pass_fds"] = tuple(self._prepared.pass_fds)
            self._proc = os_sandbox.spawn_prepared_launch(self._prepared, **popen_kwargs)
            self._job = self._windows_job()
            threading.Thread(target = self._heartbeat, daemon = True).start()
            # Only now: the worker waits for this before it runs any reward code.
            _worker_io.put(
                os.path.join(self._workdir, "rewards.json"),
                {"specs": self.specs, "memory_limit_bytes": _reward_as_bytes},
            )
            self.backend = self._prepared.backend
            ready = self._wait_for("ready.json", READY_TIMEOUT_SECONDS)
        except BaseException:
            self.close()
            raise
        self.load_errors = {str(k): str(v) for k, v in (ready.get("errors") or {}).items()}
        if self.load_errors and self.strict:
            self.close()
            raise PythonRewardError(
                "; ".join(
                    f"{name}: {message}" for name, message in sorted(self.load_errors.items())
                )
            )
        self._ready = True
        atexit.register(self.close)
        logger.info("Python reward worker started (%s)", self.backend)
        return self

    def _windows_job(self):
        # Windows has no process groups; a job holds every descendant and carries the memory cap.
        if os.name != "nt" or self._proc is None:
            return None
        try:
            from core.inference.tools import _windows_job_capture
            job = _windows_job_capture(self._proc)
        except Exception:  # noqa: BLE001 - taskkill on a live worker is the fallback
            return None
        if job is not None and _reward_as_bytes and not job.set_memory_limit(_reward_as_bytes):
            logger.warning("Python rewards: could not set the memory limit on Windows.")
        return job

    def _live_pids(self, proc) -> list[int]:
        """The worker and everything its rewards started, wherever it moved. Linux (bubblewrap's pid
        namespace with --die-with-parent) and Windows (the job) already take these down with the worker;
        on Seatbelt a setsid'd grandchild survives it, so it is found by sandbox membership."""
        if os.name == "nt" or proc is None:
            return []
        try:
            import psutil
        except ImportError:
            return []
        try:
            tree = [proc.pid] + [c.pid for c in psutil.Process(proc.pid).children(recursive = True)]
        except Exception:  # noqa: BLE001 - the worker already exited
            tree = []
        for pid in tree:
            if pid not in self._seen:
                try:
                    self._seen[pid] = psutil.Process(pid).create_time()
                except Exception:  # noqa: BLE001
                    continue
        live = []
        for pid, created in list(self._seen.items()):
            try:
                p = psutil.Process(pid)
                alive = p.create_time() == created and p.status() != psutil.STATUS_ZOMBIE
            except Exception:  # noqa: BLE001
                alive = False
            if alive:
                live.append(pid)
            else:
                self._seen.pop(pid, None)
        if self.backend == "macos-seatbelt":
            live += _seatbelt_members(self._workdir)
        return list(dict.fromkeys(live))

    def _kill_all(
        self,
        proc,
        job = None,
    ) -> None:
        _kill_tree(proc)
        _kill_group(proc, job)
        if os.name == "nt" or proc is None:
            return
        if self._workdir:
            # Seatbelt matches by path: a reward that removed its folder must still be found.
            os.makedirs(self._workdir, mode = 0o700, exist_ok = True)
        # Repeated: an escaped process can fork again while the first ones die.
        for _ in range(50):
            pids = self._live_pids(proc)
            if not pids:
                return
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.02)
        logger.warning("Python rewards: processes a reward started were still running at close.")

    def _check_idle_cpu(self, last):
        """Stops the worker when its processes burned CPU across a heartbeat with no batch in it (a thread or
        child a reward left running); returns this reading for the next call."""
        proc = self._proc
        if not self._ready or proc is None or self._lock.locked():
            return None
        now = (self._batches, _tree_cpu(self._live_pids(proc)))
        if last is not None and last[0] == now[0] and now[1] - last[1] > HEARTBEAT_SECONDS / 2:
            self._over_quota = "cpu"
            logger.warning("Python rewards: the reward worker kept using CPU between batches.")
            job, self._job = self._job, None
            self._kill_all(proc, job)
            return None
        return now

    def _check_quota(self) -> bool:
        workdir, proc = self._workdir, self._proc
        if self._over_quota or not workdir:
            return bool(self._over_quota)
        if _workdir_over_quota(workdir):
            self._over_quota = "disk"
        elif proc is not None and _reward_as_bytes and _tree_rss(proc.pid) > _reward_as_bytes:
            self._over_quota = "memory"
        if self._over_quota:
            logger.warning(
                "Python rewards: the reward worker went over its %s quota.", self._over_quota
            )
            if proc is not None:
                job, self._job = self._job, None
                self._kill_all(proc, job)
        return bool(self._over_quota)

    def _quota_error(self) -> PythonRewardError:
        if self._over_quota == "cpu":
            return PythonRewardError(
                "A Python reward kept using CPU after it returned its scores (a thread or process it "
                "started), so the reward worker was stopped."
            )
        if self._over_quota == "memory":
            return PythonRewardError(
                f"The Python rewards used more than {(_reward_as_bytes or 0) // (1024 * 1024)} MB "
                "of memory, so the reward worker was stopped."
            )
        return PythonRewardError(
            f"The Python rewards wrote more than {REWARD_WORKDIR_BYTES // (1024 * 1024)} MB "
            f"(or {REWARD_WORKDIR_ENTRIES} files) to disk, so the reward worker was stopped."
        )

    def _wait_for(self, filename: str, timeout: float) -> dict:
        path = os.path.join(self._workdir, filename)
        deadline = time.monotonic() + timeout
        next_check = time.monotonic() + _QUOTA_CHECK_SECONDS
        while not os.path.exists(path):
            now = time.monotonic()
            if now >= next_check:
                next_check = now + _QUOTA_CHECK_SECONDS
                if self._check_quota():
                    raise self._quota_error()
            if self._proc.poll() is not None:
                if self._over_quota:
                    raise self._quota_error()
                raise PythonRewardError(
                    f"The reward worker exited (code {self._proc.returncode}). {self.log_tail()}".strip()
                )
            if now > deadline:
                raise PythonRewardError(f"The reward worker did not answer within {timeout:.0f} s.")
            time.sleep(_POLL_SECONDS)
        # The reward can write this file itself: bound the read and keep a bad one its own error.
        try:
            return _worker_io.take(path, limit = _REPLY_LIMIT_BYTES)
        except (OSError, ValueError) as exc:
            try:
                os.remove(path)
            except OSError:
                pass
            raise PythonRewardError(
                f"The reward worker wrote an unreadable {filename}: {exc}"
            ) from None

    def log_tail(self, limit: int = 2000) -> str:
        try:
            text = _worker_io.read_text(os.path.join(self._workdir, "worker.log"), tail = limit * 4)
        except (OSError, TypeError):
            return ""
        return text[-limit:].strip()

    def score(
        self, names: list[str], prompts: Any, completions: Any, kwargs: dict[str, Any]
    ) -> dict:
        scores, errors = self.score_each(names, prompts, completions, kwargs)
        if errors:
            raise PythonRewardError(
                "; ".join(f"{name}: {message}" for name, message in sorted(errors.items()))
            )
        return scores

    def score_each(
        self, names: list[str], prompts: Any, completions: Any, kwargs: dict[str, Any]
    ) -> tuple[dict, dict]:
        """Scores of the rewards that ran, and each failing reward's own error."""
        request = {
            "rewards": names,
            "prompts": _jsonable(prompts),
            "completions": _jsonable(completions),
            "kwargs": {
                k: _jsonable(v)
                for k, v in _final_answers(kwargs).items()
                if k not in _TRAINER_KWARGS
            },
        }
        with self._lock:
            if self._over_quota:
                raise self._quota_error()
            if self._proc is None or self._proc.poll() is not None:
                raise PythonRewardError("The reward worker is not running.")
            seq = self._seq
            self._seq += 1
            self._batches += 1
            _worker_io.put(os.path.join(self._workdir, f"req-{seq}.json"), request)
            try:
                result = self._wait_for(f"res-{seq}.json", self.batch_timeout)
            except PythonRewardError:
                job, self._job = self._job, None
                self._kill_all(self._proc, job)
                raise
        n = len(request["completions"]) if isinstance(request["completions"], list) else 0
        return _checked_result(result, names, n)

    def close(self) -> None:
        self._closed.set()
        atexit.unregister(self.close)
        proc, self._proc = self._proc, None
        job, self._job = self._job, None
        if proc is not None and self._workdir:
            if os.name == "nt" and job is None:
                # No job: taskkill /T only reaches a reward's children while the worker lives.
                _kill_tree(proc)
            else:
                try:
                    _worker_io.put(os.path.join(self._workdir, "stop"), {})
                    proc.wait(timeout = 5)
                except Exception:  # noqa: BLE001
                    _kill_tree(proc)
            self._kill_all(proc, job)
        elif job is not None:
            job.close()
        if self._prepared is not None:
            self._prepared.cleanup()
            self._prepared = None
        if self._workdir:
            shutil.rmtree(self._workdir, ignore_errors = True)
            self._workdir = None


def _as_turns(values: Any, role: str) -> Any:
    # Notebook rewards read completion[0]["content"]: give plain strings the conversational shape.
    if not isinstance(values, list):
        return values
    return [[{"role": role, "content": v}] if isinstance(v, str) else v for v in values]


def make_reward_funcs(specs: list[dict], worker: RewardWorker) -> list[Callable]:
    """One TRL reward function per spec (``name`` set), all scored by ``worker``."""

    def make(name: str):
        def reward(
            prompts = None,
            completions = None,
            **kwargs,
        ):
            return worker.score(
                [name], _as_turns(prompts, "user"), _as_turns(completions, "assistant"), kwargs
            )[name]

        reward.__name__ = reward.__qualname__ = name
        reward.reward_worker = worker
        return reward

    return [make(s["name"]) for s in specs]


def score_sample(
    specs: list[dict],
    prompt: list,
    completion: str,
    kwargs: dict,
    timeout: float = 30.0,
):
    """Scores one sample with a fresh worker for the test endpoint: ({name: score}, {name: error})."""
    worker = RewardWorker(specs, batch_timeout = timeout, strict = False).start()
    try:
        names = [s["name"] for s in specs if s["name"] not in worker.load_errors]
        scores, errors = (
            worker.score_each(
                names, [prompt], [[{"role": "assistant", "content": completion}]], kwargs
            )
            if names
            else ({}, {})
        )
    finally:
        worker.close()
    errors = {**worker.load_errors, **errors}
    return {name: values[0] for name, values in scores.items()}, errors
