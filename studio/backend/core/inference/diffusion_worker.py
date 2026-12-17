# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch image generation in a child process (UNSLOTH_DIFFUSION_WORKER=1).

The child runs the real ``DiffusionBackend``; the server holds a proxy that forwards every
attribute and call over length-prefixed pickle frames on the child's stdin/stdout. The child is a
plain ``python -m`` run, not multiprocessing, so its interpreter can come from another venv
(``python_executable`` / UNSLOTH_DIFFUSION_WORKER_PYTHON)."""

from __future__ import annotations

import atexit
import collections
import importlib
import inspect
import itertools
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
import traceback
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

_BACKEND_PATH = str(Path(__file__).resolve().parent.parent.parent)
_ENABLE_TOKENS = frozenset({"1", "on", "true", "yes"})
_CHILD_ENV = "UNSLOTH_DIFFUSION_WORKER_CHILD"
_DEFAULT_TARGET = "core.inference.diffusion_worker:child_backend"
# Protocol 4 so a child on an older Python in another venv can still read the frames.
_PICKLE_PROTOCOL = 4
_HEADER = struct.Struct(">Q")
_READY_TIMEOUT_SECONDS = 120.0
_SHUTDOWN_TIMEOUT_SECONDS = 10.0
_STDERR_TAIL_LINES = 40
_CALLABLE = "__diffusion_worker_callable__"
# A server callable passed into a call (a load callback, an abort check), run back in the server.
_CALLBACK = "__diffusion_worker_callback__"
# A callable a call returned (a listener's remover), run in the worker on each call.
_HANDLE = "__diffusion_worker_handle__"
# A bare object() a call returned (a slot turn): only its identity matters, so it stays in the worker.
_TOKEN = "__diffusion_worker_token__"
# The slot turn and follow-up flag a route sets around generate, which a process boundary would drop.
_SLOT_CONTEXT = "_unsloth_worker_slot_context"
# A threading.Lock attribute (_lock, _generate_lock): acquired and released in the worker.
_LOCK = "__diffusion_worker_lock__"
_LOCK_TYPE = type(threading.Lock())
# A call to one of this module's worker-side helpers rather than to the backend.
_WORKER_FN = "@"
_RENDER_FLAGS = "_unsloth_worker_render_flags"


class DiffusionWorkerError(RuntimeError):
    """The image worker failed in a way that is not the backend's own error."""


class DiffusionWorkerCrashed(DiffusionWorkerError):
    """The image worker exited while a call was in flight."""


def worker_enabled() -> bool:
    if os.environ.get(_CHILD_ENV):
        return False
    return os.environ.get("UNSLOTH_DIFFUSION_WORKER", "").strip().lower() in _ENABLE_TOKENS


def _write_frame(stream, lock: threading.Lock, message: Any) -> None:
    data = pickle.dumps(message, protocol = _PICKLE_PROTOCOL)
    with lock:
        stream.write(_HEADER.pack(len(data)) + data)
        stream.flush()


def _read_exact(stream, size: int) -> Optional[bytes]:
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            return None
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream) -> Any:
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        raise EOFError
    body = _read_exact(stream, _HEADER.unpack(header)[0])
    if body is None:
        raise EOFError
    return pickle.loads(body)


class _RemoteRef:
    """Stands in for a child attribute that cannot cross (a load state holding a pipeline): truthy,
    and the same object for as long as the child holds the same one, so identity checks still work.
    Reading an attribute asks the worker for it on that exact object."""

    __slots__ = ("_ref_name", "_ref_serial", "_ref_generation", "_reader")

    def __init__(
        self,
        name: str,
        serial: int,
        generation: int,
        reader: Optional[Callable[["_RemoteRef", str], Any]] = None,
    ) -> None:
        self._ref_name = name
        self._ref_serial = serial
        self._ref_generation = generation
        self._reader = reader

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__") or self._reader is None:
            raise AttributeError(attr)
        return self._reader(self, attr)

    def __repr__(self) -> str:
        return f"<remote {self._ref_name} {self._ref_serial:#x}>"


class _Pending:
    __slots__ = ("event", "ok", "value", "generation")

    def __init__(self, generation: int = 0) -> None:
        self.event = threading.Event()
        self.ok = False
        self.value: Any = None
        # The child that answers; a respawned one reuses its ids, so results are read against this.
        self.generation = generation


class _Session:
    """One child process and the calls waiting on it; ``dead`` is set once, under ``lock``."""

    def __init__(self, proc: subprocess.Popen, generation: int) -> None:
        self.proc = proc
        self.generation = generation
        self.lock = threading.Lock()
        self.pending: dict[int, _Pending] = {}
        self.dead: Optional[str] = None
        self.ready = threading.Event()
        # Callback ids sent to this child, dropped when it dies; a replacement's are its own.
        self.callbacks: set[int] = set()


class DiffusionWorkerClient:
    """Owns the image worker. A crash fails the calls in flight; the next call starts a new child."""

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        target: str = _DEFAULT_TARGET,
        env: Optional[dict[str, str]] = None,
        ready_timeout: float = _READY_TIMEOUT_SECONDS,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.target = target
        self._env = env
        self._ready_timeout = ready_timeout
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._session: Optional[_Session] = None
        self._ids = itertools.count(1)
        self._callbacks: dict[int, Callable[..., Any]] = {}
        # Bumped per child: serials, handles and tokens are only meaningful to the child that made them.
        self.generation = 0
        self._forget: "queue.SimpleQueue[tuple[int, str, int]]" = queue.SimpleQueue()
        self.on_ref_dead: Callable[[int], None] = lambda serial: None
        self._stderr_tail: collections.deque = collections.deque(maxlen = _STDERR_TAIL_LINES)
        threading.Thread(
            target = self._send_forgets, daemon = True, name = "diffusion-worker-forget"
        ).start()

    @property
    def pid(self) -> Optional[int]:
        session = self._session
        return session.proc.pid if session is not None and session.dead is None else None

    def _child_env(self) -> dict[str, str]:
        env = dict(os.environ if self._env is None else self._env)
        env[_CHILD_ENV] = "1"
        env.pop("UNSLOTH_DIFFUSION_WORKER", None)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (_BACKEND_PATH, env.get("PYTHONPATH", "")) if p
        )
        env.setdefault("PYTHONUNBUFFERED", "1")
        return env

    def _ensure_started(self) -> _Session:
        with self._lock:
            session = self._session
            if session is None or session.dead is not None:
                self._stderr_tail.clear()
                try:
                    proc = subprocess.Popen(
                        [
                            self.python_executable,
                            "-m",
                            "core.inference.diffusion_worker",
                            self.target,
                        ],
                        stdin = subprocess.PIPE,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.PIPE,
                        cwd = _BACKEND_PATH,
                        env = self._child_env(),
                    )
                except OSError as exc:
                    raise DiffusionWorkerError(
                        f"Could not start the image worker with {self.python_executable}: {exc}"
                    ) from exc
                self.generation += 1
                session = self._session = _Session(proc, self.generation)
                threading.Thread(
                    target = self._drain_stderr,
                    args = (proc,),
                    daemon = True,
                    name = "diffusion-worker-stderr",
                ).start()
                threading.Thread(
                    target = self._read_loop,
                    args = (session,),
                    daemon = True,
                    name = "diffusion-worker-reader",
                ).start()
        if not session.ready.wait(self._ready_timeout) or session.dead is not None:
            self._kill(session.proc)
            self._mark_dead(session, "did not start")
            raise DiffusionWorkerError(session.dead)
        return session

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace")
            self._stderr_tail.append(line.rstrip("\n"))
            try:
                sys.stderr.write(line)
            except Exception:  # noqa: BLE001 - a closed server stderr must not stop the drain
                pass

    def _read_loop(self, session: _Session) -> None:
        proc = session.proc
        try:
            while True:
                message = _read_frame(proc.stdout)
                if message[0] == "ready":
                    session.ready.set()
                    continue
                if message[0] == "ref_dead":
                    self.on_ref_dead(message[1])
                    continue
                if message[0] == "forget_callback":
                    # The worker dropped its stub (a listener removed, a load ended): nothing can call it.
                    self._callbacks.pop(message[1], None)
                    continue
                if message[0] == "callback":
                    # Its own thread: a callback that calls into the worker must not stall this reader.
                    threading.Thread(
                        target = self._run_callback,
                        args = (session, *message[1:]),
                        daemon = True,
                        name = "diffusion-worker-callback",
                    ).start()
                    continue
                with session.lock:
                    pending = session.pending.pop(message[1], None)
                if pending is None:
                    continue
                if message[0] == "result":
                    try:
                        pending.value, pending.ok = pickle.loads(message[2]), True
                    except Exception as exc:  # noqa: BLE001 - a result class this side cannot import
                        pending.value = DiffusionWorkerError(
                            f"Could not read the image worker's result: {exc}"
                        )
                else:
                    pending.value = self._rebuild_error(message)
                pending.event.set()
        except Exception:  # noqa: BLE001 - EOF or a torn frame both mean the child is gone
            pass
        try:
            proc.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            self._kill(proc)
        # Let the stderr drain catch up so the error carries the child's last words.
        time.sleep(0.1)
        self._mark_dead(session, "exited")

    def register_callback(self, fn: Callable[..., Any]) -> tuple:
        call_id = next(self._ids)
        self._callbacks[call_id] = fn
        return (_CALLBACK, call_id)

    def release_callbacks(self, ids: list[int]) -> None:
        for call_id in ids:
            self._callbacks.pop(call_id, None)

    def is_live(self, generation: int) -> bool:
        """Whether that child is still the running one: dead counts as gone before any respawn."""
        session = self._session
        return session is not None and session.generation == generation and session.dead is None

    def forget(self, generation: int, kind: str, ident: int) -> None:
        """Tell the worker the server dropped its proxy for a handle or token. Safe from a finalizer:
        it takes no lock, only queues, and a sender thread writes the frame."""
        self._forget.put((generation, kind, ident))

    def _send_forgets(self) -> None:
        while True:
            generation, kind, ident = self._forget.get()
            session = self._session
            # A respawned child reuses ids, so a dead child's forget must never reach it.
            if session is None or session.dead is not None or generation != self.generation:
                continue
            try:
                _write_frame(session.proc.stdin, self._send_lock, ("forget", kind, ident))
            except (OSError, ValueError):
                pass

    def _run_callback(
        self, session: _Session, callback_id: int, request_id: int, body: bytes
    ) -> None:
        try:
            fn = self._callbacks.get(callback_id)
            if fn is None:
                raise DiffusionWorkerError("The server no longer holds this callback.")
            args, kwargs = pickle.loads(body)
            reply = (
                "callback_result",
                request_id,
                True,
                pickle.dumps(fn(*args, **kwargs), protocol = _PICKLE_PROTOCOL),
            )
        except BaseException as exc:  # noqa: BLE001 - the worker's caller gets the failure
            reply = ("callback_result", request_id, False, _error_frame(request_id, exc))
        try:
            _write_frame(session.proc.stdin, self._send_lock, reply)
        except (OSError, ValueError):
            pass

    def _mark_dead(self, session: _Session, what: str) -> None:
        with session.lock:
            if session.dead is None:
                code = session.proc.poll()
                tail = "\n".join(list(self._stderr_tail)[-10:])
                message = f"The image worker {what} (exit code {code})."
                session.dead = f"{message}\n{tail}" if tail else message
            pending, session.pending = session.pending, {}
            # Only the callbacks sent to this worker: a request may already have sent its own to a replacement.
            for callback_id in session.callbacks:
                self._callbacks.pop(callback_id, None)
            session.callbacks.clear()
        session.ready.set()
        for item in pending.values():
            item.value = DiffusionWorkerCrashed(session.dead)
            item.event.set()

    @staticmethod
    def _rebuild_error(message: tuple) -> BaseException:
        _, _, payload, type_name, text, child_tb = message
        if payload is not None:
            try:
                exc = pickle.loads(payload)
                if isinstance(exc, BaseException):
                    exc.__cause__ = DiffusionWorkerError(f"in the image worker:\n{child_tb}")
                    return exc
            except Exception:  # noqa: BLE001 - an error class the server cannot rebuild
                pass
        return DiffusionWorkerError(f"{type_name}: {text}")

    def submit(
        self,
        op: str,
        *payload: Any,
        account: Any = None,
        only_generation: Optional[int] = None,
        callbacks: Iterable[int] = (),
    ) -> tuple[int, _Pending]:
        # Pickled here, so an argument that cannot cross fails this call alone.
        body = pickle.dumps((account, *payload), protocol = _PICKLE_PROTOCOL)
        if only_generation is None:
            session = self._ensure_started()
        else:
            # Pinned to one child: never start another for it. The dead check below covers a race.
            session = self._session
            if session is None or session.generation != only_generation:
                raise DiffusionWorkerCrashed("The image worker that call was meant for is gone.")
        call_id = next(self._ids)
        pending = _Pending(session.generation)
        with session.lock:
            if session.dead is not None:
                raise DiffusionWorkerCrashed(session.dead)
            session.pending[call_id] = pending
            session.callbacks.update(callbacks)
        try:
            _write_frame(session.proc.stdin, self._send_lock, (op, call_id, body))
        except (OSError, ValueError) as exc:
            with session.lock:
                session.pending.pop(call_id, None)
            raise DiffusionWorkerCrashed("The image worker is unreachable.") from exc
        return call_id, pending

    def cancel(self, call_id: int) -> None:
        session = self._session
        if session is None or session.dead is not None:
            return
        try:
            _write_frame(session.proc.stdin, self._send_lock, ("cancel", call_id))
        except (OSError, ValueError):
            pass

    @staticmethod
    def result(pending: _Pending) -> Any:
        pending.event.wait()
        if pending.ok:
            return pending.value
        raise pending.value

    def call(
        self,
        method: str,
        *args: Any,
        account: Any = None,
        **kwargs: Any,
    ) -> Any:
        return self.call_from(method, *args, account = account, **kwargs)[0]

    def call_from(
        self,
        method: str,
        *args: Any,
        account: Any = None,
        only_generation: Optional[int] = None,
        sent_callbacks: Iterable[int] = (),
        **kwargs: Any,
    ) -> tuple[Any, int]:
        """The result and the generation of the child that produced it; ``only_generation`` pins the
        call to that child, failing with DiffusionWorkerCrashed rather than starting another."""
        _, pending = self.submit(
            "call",
            method,
            args,
            kwargs,
            account = account,
            only_generation = only_generation,
            callbacks = sent_callbacks,
        )
        return self.result(pending), pending.generation

    def getattr(self, name: str) -> Any:
        return self.getattr_from(name)[0]

    def getattr_from(
        self,
        name: str,
        only_generation: Optional[int] = None,
    ) -> tuple[Any, int]:
        _, pending = self.submit("getattr", name, only_generation = only_generation)
        return self.result(pending), pending.generation

    def shutdown(self, timeout: float = _SHUTDOWN_TIMEOUT_SECONDS) -> None:
        with self._lock:
            session, self._session = self._session, None
        if session is None or session.dead is not None:
            return
        try:
            _write_frame(session.proc.stdin, self._send_lock, ("shutdown", 0))
            session.proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            session.proc.wait(timeout = timeout)
        except subprocess.TimeoutExpired:
            self._kill(session.proc)
        self._mark_dead(session, "was shut down")

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout = 5)


class _RemoteToken:
    """Stands in for an identity token the worker handed out (a slot turn)."""

    __slots__ = ("ident", "generation", "__weakref__")

    def __init__(self, ident: int, generation: int) -> None:
        self.ident = ident
        self.generation = generation

    def __repr__(self) -> str:
        return f"<remote token {self.ident:#x}>"


class _RemoteLock:
    """A ``threading.Lock`` attribute of the worker backend (``_generate_lock``, ``_lock``), acquired
    and released in the worker, so the server's segmenter, detailer and handoff checks stay off its renders."""

    __slots__ = ("_client", "_name", "_held")

    def __init__(self, client: "DiffusionWorkerClient", name: str) -> None:
        self._client = client
        self._name = name
        self._held: Optional[int] = None

    def acquire(
        self,
        blocking: bool = True,
        timeout: float = -1,
    ) -> bool:
        acquired, generation = self._client.call_from(f"{self._name}.acquire", blocking, timeout)
        if acquired:
            self._held = generation
        return acquired

    def release(self) -> None:
        held, self._held = self._held, None
        # Pinned to the worker it was taken in: if that one died (respawned or not), the lock died with
        # it, so nothing is released and no worker is started to release a lock it never took.
        try:
            self._client.call_from(f"{self._name}.release", only_generation = held)
        except DiffusionWorkerCrashed:
            pass

    def locked(self) -> bool:
        return self._client.call(f"{self._name}.locked")

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


class DiffusionWorkerBackend:
    """Drop-in for ``DiffusionBackend`` whose pipeline lives in the worker. Anything not defined
    here is read from, or called on, the child's backend."""

    def __init__(self, client: Optional[DiffusionWorkerClient] = None) -> None:
        object.__setattr__(
            self,
            "_client",
            client
            or DiffusionWorkerClient(
                python_executable = os.environ.get("UNSLOTH_DIFFUSION_WORKER_PYTHON") or None
            ),
        )
        object.__setattr__(self, "_refs", {})
        self._client.on_ref_dead = self._ref_dead
        object.__setattr__(self, "_signatures", {})
        object.__setattr__(self, "_local_lock", threading.Lock())
        object.__setattr__(self, "_in_flight", 0)
        object.__setattr__(self, "_holders", [])
        object.__setattr__(self, "_tokens", weakref.WeakValueDictionary())
        object.__setattr__(self, "_cache_generation", 0)

    def _caches_for(self, generation: int) -> bool:
        """Call with ``_local_lock`` held. Drops proxies a dead child made, whose ids a new child reuses;
        False for a result from a child that is no longer current, which must not be cached."""
        current = self._client.generation
        if current != self._cache_generation:
            self._refs.clear()
            self._tokens.clear()
            object.__setattr__(self, "_cache_generation", current)
        return generation == current

    def _ref_dead(self, serial: int) -> None:
        with self._local_lock:
            self._refs.pop(serial, None)

    @staticmethod
    def _account() -> Any:
        from utils.account_context import current_account
        return current_account()

    def _wrap(self, name: str, value: Any, generation: int) -> Any:
        if isinstance(value, tuple) and len(value) == 2 and value[0] == _LOCK:
            return _RemoteLock(self._client, value[1])
        if isinstance(value, tuple) and len(value) == 3 and value[0] == _CALLABLE:

            def forward(*args: Any, **kwargs: Any) -> Any:
                # A callback lives as long as the worker holds its stub; a failed call may never build one.
                sent: list[int] = []
                args = tuple(self._outgoing(a, sent) for a in args)
                kwargs = {k: self._outgoing(v, sent) for k, v in kwargs.items()}
                try:
                    result, produced_by = self._client.call_from(
                        name, *args, account = self._account(), sent_callbacks = sent, **kwargs
                    )
                except BaseException:
                    self._client.release_callbacks(sent)
                    raise
                return self._incoming(result, produced_by)

            forward.__name__ = name
            # The routes probe the engine's signature to decide which options it takes.
            forward.__signature__ = _rebuild_signature(value[2])
            return forward
        if isinstance(value, tuple) and len(value) == 3 and value[0] == _RemoteRef.__name__:
            # Serials are never reused, so a cached proxy only ever means the object it was made for;
            # the worker says when that object dies, and the entry goes.
            serial = value[2]
            with self._local_lock:
                if not self._caches_for(generation):
                    return _RemoteRef(value[1], serial, generation, self._read_ref)
                ref = self._refs.get(serial)
                if ref is None:
                    ref = self._refs[serial] = _RemoteRef(
                        value[1], serial, generation, self._read_ref
                    )
            return ref
        return value

    def _read_ref(self, ref: _RemoteRef, attr: str) -> Any:
        name = f"{ref._ref_name}.{attr}"
        try:
            _, pending = self._client.submit(
                "refattr", ref._ref_serial, attr, only_generation = ref._ref_generation
            )
            value = self._client.result(pending)
        except DiffusionWorkerCrashed as exc:
            # The object died with its worker: nothing to read, so getattr(..., default) still works.
            raise AttributeError(attr) from exc
        return self._wrap(name, value, ref._ref_generation)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return self._wrap(name, *self._client.getattr_from(name))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{name} lives in the image worker and cannot be set from the server")

    def _outgoing(self, value: Any, sent: list[int]) -> Any:
        if isinstance(value, _RemoteToken):
            # A dead child's token names nothing in this one: sent as absent.
            return (_TOKEN, value.ident if self._client.is_live(value.generation) else None)
        if callable(value) and not isinstance(value, type):
            marker = self._client.register_callback(value)
            sent.append(marker[1])
            return marker
        return value

    def _incoming(self, value: Any, generation: int) -> Any:
        if not (isinstance(value, tuple) and len(value) == 2):
            return value
        kind, ident = value
        if kind == _TOKEN:
            # One proxy per worker object, so ``is`` and ``in`` on turns keep working in the server.
            with self._local_lock:
                if not self._caches_for(generation):
                    return _RemoteToken(ident, generation)
                token = self._tokens.get(ident)
                if token is None:
                    token = self._tokens[ident] = _RemoteToken(ident, generation)
                    weakref.finalize(token, self._client.forget, generation, _TOKEN, ident)
            return token
        if kind == _HANDLE:

            def call_handle(*args: Any, **kwargs: Any) -> Any:
                # What it would undo (a listener) died with the child that handed it out, and pinned,
                # so a crash before any respawn starts no worker to receive a handle it never issued.
                try:
                    return self._client.call_from(
                        _HANDLE,
                        ident,
                        *args,
                        account = self._account(),
                        only_generation = generation,
                        **kwargs,
                    )[0]
                except DiffusionWorkerCrashed:
                    # Its worker is gone or going (the pipe can close before the reader marks it dead):
                    # nothing left to undo, and a cleanup must not mask the failure it runs after.
                    return None

            weakref.finalize(call_handle, self._client.forget, generation, _HANDLE, ident)
            return call_handle
        return value

    @contextmanager
    def jump_slot_queue(self):
        # Held in the worker until this exits, like a queued waiter; only a place in line, so nothing waits on it.
        call_id, _ = self._client.submit("waiter", "jump_slot_queue", account = self._account())
        try:
            yield
        finally:
            self._client.cancel(call_id)

    def _slot_context(self, sent: list[int]) -> Optional[tuple]:
        diffusion = sys.modules.get("core.inference.diffusion")
        if diffusion is None:
            return None
        turn, follow_up = diffusion._RESERVED_SLOT_TURN.get(), diffusion._SLOT_FOLLOW_UP.get()
        if turn is None and not follow_up:
            return None
        return (self._outgoing(turn, sent), follow_up)

    def reclaimable_gpu_memory_gb(self, visible: list[int]) -> Optional[dict[int, float]]:
        """VRAM the worker's torch allocator holds per physical GPU, which unloading would free; read in
        the worker, since the server's allocator does not see it. ``visible`` maps ordinals when the
        parent visibility list is unknown."""
        return self._client.call(_WORKER_FN + "reclaimable_gpu_memory_gb", visible)

    # Idle checks (account retirement, a Stop) read these: with no worker running there is nothing to report,
    # and asking would start one.
    _replica_backends = None

    def _live_generation(self) -> Optional[int]:
        session = self._client._session
        return session.generation if session and self._client.is_live(session.generation) else None

    @property
    def _active_generate_account(self) -> Any:
        # Pinned to the running worker, so a check never starts one.
        generation = self._live_generation()
        if generation is None:
            return None
        try:
            return self._client.getattr_from("_active_generate_account", generation)[0]
        except DiffusionWorkerCrashed:
            return None

    def lend_text_encoder_vram(
        self,
        reason: str,
        at_least_mib: int = 0,
        need_mib: Optional[int] = None,
    ) -> int:
        """The resident worker model streams its text encoders from the host; 0 with no worker running."""
        generation = self._live_generation()
        if generation is None:
            return 0
        kwargs = {} if need_mib is None else {"need_mib": need_mib}
        try:
            return self._client.call_from(
                "lend_text_encoder_vram",
                reason,
                at_least_mib,
                only_generation = generation,
                **kwargs,
            )[0]
        except DiffusionWorkerCrashed:
            return 0

    def loading_repo_ids(self) -> Any:
        generation = self._live_generation()
        if generation is None:
            return []
        try:
            return self._client.call_from("loading_repo_ids", only_generation = generation)[0]
        except DiffusionWorkerCrashed:
            return []

    def generation_in_flight(self) -> bool:
        return self._in_flight > 0

    def generation_holder(self) -> Optional[object]:
        with self._local_lock:
            return self._holders[0] if self._holders else None

    @contextmanager
    def generation_waiter(self, cancel: threading.Event):
        # Registered in the child's backend, so a Stop during a load or unload reaches this waiter there.
        with self._held_with_stop("generation_waiter", cancel):
            yield

    @contextmanager
    def generation_rider(self, cancel: threading.Event):
        # A request riding an open coalesced batch: a Stop reaches it in the child's backend too.
        with self._held_with_stop("generation_rider", cancel):
            yield

    @contextmanager
    def _held_with_stop(self, method: str, cancel: threading.Event):
        call_id, pending = self._client.submit("waiter", method, account = self._account())

        def relay() -> None:
            pending.event.wait()
            if pending.ok and pending.value:
                cancel.set()

        threading.Thread(target = relay, daemon = True, name = "diffusion-worker-waiter").start()
        try:
            yield
        finally:
            self._client.cancel(call_id)

    @property
    def generate(self) -> Callable[..., dict[str, Any]]:
        signature = self._signatures.get("generate")
        if signature is None:
            remote = self._client.getattr("generate")
            signature = self._signatures["generate"] = _rebuild_signature(remote[2])

        def generate(**kwargs: Any) -> dict[str, Any]:
            return self._generate(**kwargs)

        generate.__signature__ = signature
        return generate

    def _generate(self, **kwargs: Any) -> dict[str, Any]:
        from core.inference.generation_ticket import bind_generation_cancel

        cancel = threading.Event()
        bind_generation_cancel(cancel)
        with self._local_lock:
            object.__setattr__(self, "_in_flight", self._in_flight + 1)
            self._holders.append(cancel)
        try:
            sent: list[int] = []
            kwargs = {k: self._outgoing(v, sent) for k, v in kwargs.items()}
            kwargs[_SLOT_CONTEXT] = self._slot_context(sent)
            from core.inference.diffusion_bg_compile import render_flags

            # auxiliary_pass() and friends are ContextVars here; the child only sees what is sent.
            flags = render_flags()
            if flags:
                kwargs[_RENDER_FLAGS] = flags
            try:
                call_id, pending = self._client.submit(
                    "call", "generate", (), kwargs, account = self._account(), callbacks = sent
                )
            except BaseException:
                self._client.release_callbacks(sent)
                raise
            stop_sent = False
            # The parent's ticket (Stop, a superseding load) sets ``cancel``; the child stops only this call.
            while not pending.event.wait(0.05):
                if not stop_sent and cancel.is_set():
                    self._client.cancel(call_id)
                    stop_sent = True
            return self._client.result(pending)
        finally:
            with self._local_lock:
                object.__setattr__(self, "_in_flight", self._in_flight - 1)
                self._holders.remove(cancel)

    def unload(
        self,
        *,
        only_if: Optional[Callable[[], bool]] = None,
        **kwargs: Any,
    ):
        # A callable cannot cross: checked here first, then rerun in the child under its load locks.
        if only_if is not None and not only_if():
            return None
        recheck = _recheck_spec(only_if, self._client.generation)
        if recheck is not None:
            kwargs[_RECHECK] = recheck
        return self._client.call("unload", account = self._account(), **kwargs)

    def shutdown(self) -> None:
        self._client.shutdown()


_worker_backend: Optional[DiffusionWorkerBackend] = None
_worker_lock = threading.Lock()


def get_diffusion_worker_backend() -> DiffusionWorkerBackend:
    global _worker_backend
    with _worker_lock:
        if _worker_backend is None:
            _worker_backend = DiffusionWorkerBackend()
            atexit.register(_worker_backend.shutdown)
        return _worker_backend


def shutdown_diffusion_worker() -> None:
    backend = _worker_backend
    if backend is not None:
        backend.shutdown()


def release_worker_device_cache() -> bool:
    """Hand the running image worker's cached device blocks back to the driver, so this process can use them.
    In process the allocator shares that cache; across the boundary it can't. False when no worker is running."""
    backend = _worker_backend
    if backend is None:
        return False
    client = backend._client
    session = client._session
    if session is None or not client.is_live(session.generation):
        return False
    try:
        client.call_from(_WORKER_FN + "empty_device_cache", only_generation = session.generation)
    except DiffusionWorkerError:
        return False
    return True


def generation_in_flight() -> bool:
    backend = _worker_backend
    return backend is not None and backend.generation_in_flight()


# Child side.


def child_backend() -> Any:
    from core.inference.diffusion import get_diffusion_backend
    return get_diffusion_backend()


def _load_target(spec: str) -> Any:
    module_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module_name), attr)()


def _encode_signature(fn: Any) -> Optional[list]:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    encoded = []
    for param in params:
        default = param.default
        try:
            pickle.dumps(default, protocol = _PICKLE_PROTOCOL)
        except Exception:  # noqa: BLE001 - the name and kind are what callers read
            default = None
        encoded.append((param.name, int(param.kind), param.default is param.empty, default))
    return encoded


def _rebuild_signature(encoded: Optional[list]) -> inspect.Signature:
    if encoded is None:
        return inspect.Signature(
            [
                inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
                inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
            ]
        )
    return inspect.Signature(
        [
            inspect.Parameter(
                name,
                inspect._ParameterKind(kind),
                default = inspect.Parameter.empty if no_default else default,
            )
            for name, kind, no_default, default in encoded
        ]
    )


_RECHECK = "_unsloth_worker_recheck"
_NO_IDENT = object()


def _ident(state: Any, generation: int) -> Any:
    if state is None:
        return None
    if not isinstance(state, _RemoteRef):
        return _NO_IDENT
    # A dead child's state is gone: None, so the child reads it as no longer resident.
    return state._ref_serial if state._ref_generation == generation else None


def _recheck_spec(only_if: Any, generation: int) -> Optional[tuple]:
    """The guard's inputs with child objects as serials, or None when it cannot be rerun in the child."""
    spec = getattr(only_if, "recheck", None)
    if spec is None:
        return None
    kind, *rest = spec
    ident = _ident(rest[-1](), generation)
    if ident is _NO_IDENT:
        return None
    return (kind, *rest[:-1], ident)


class _RefSerials:
    """Worker-side serials for live objects sent as refs. ``id()`` can be reused once an object dies;
    a serial is tied to the object itself, held weakly where it can be, so it is never reused."""

    def __init__(self) -> None:
        # Reentrant: a weakref callback can run _drop mid-GC on a thread already inside serial().
        self._lock = threading.RLock()
        self._next = itertools.count(1)
        self._by_id: dict[int, tuple[int, Callable[[], Any]]] = {}
        self._by_serial: dict[int, int] = {}
        # Unweakrefable objects (a lock) are held strongly, only the latest per attribute name.
        self._strong: dict[str, int] = {}
        # Set by serve: queues a frame, so it is safe from a weakref callback mid-GC.
        self.on_dead: Callable[[int], None] = lambda serial: None

    def serial(self, name: str, value: Any) -> int:
        key = id(value)
        with self._lock:
            entry = self._by_id.get(key)
            if entry is not None and entry[1]() is value:
                return entry[0]
            serial = next(self._next)
            try:
                ref = weakref.ref(value, lambda _, key = key, serial = serial: self._drop(key, serial))
            except TypeError:
                ref = lambda value = value: value  # noqa: E731 - held: this id cannot be reused meanwhile
                old = self._strong.get(name)
                if old is not None and old != key:
                    replaced = self._by_id.pop(old, None)
                    if replaced is not None:
                        self._by_serial.pop(replaced[0], None)
                        self.on_dead(replaced[0])
                self._strong[name] = key
            if entry is not None:
                self._by_serial.pop(entry[0], None)
            self._by_id[key] = (serial, ref)
            self._by_serial[serial] = key
            return serial

    def get(self, serial: int) -> Any:
        """The live object a serial names, or None once it is gone."""
        with self._lock:
            key = self._by_serial.get(serial)
            entry = self._by_id.get(key) if key is not None else None
            return entry[1]() if entry is not None and entry[0] == serial else None

    def matches(self, value: Any, serial: Optional[int]) -> bool:
        if value is None or serial is None:
            return False
        with self._lock:
            entry = self._by_id.get(id(value))
        return entry is not None and entry[0] == serial and entry[1]() is value

    def _drop(self, key: int, serial: int) -> None:
        with self._lock:
            entry = self._by_id.get(key)
            if entry is not None and entry[0] == serial:
                del self._by_id[key]
            self._by_serial.pop(serial, None)
        self.on_dead(serial)


_SERIALS = _RefSerials()


def _child_guard(engine: Any, spec: tuple) -> Callable[[], bool]:
    from core.inference.media_load_ids import named_guard, resident_guard

    kind, *rest = spec
    ident = rest[-1]

    def held() -> Any:
        # The child's state, while it is still the object the server saw; None once it is gone.
        state = getattr(engine, "_state", None)
        return state if _SERIALS.matches(state, ident) else None

    if kind == "named":
        return named_guard(engine, rest[0], held)
    return resident_guard(engine, held)


def _encode_attr(name: str, value: Any) -> Any:
    if isinstance(value, _LOCK_TYPE):
        return (_LOCK, name)
    if callable(value) and not isinstance(value, type):
        return (_CALLABLE, name, _encode_signature(value))
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    try:
        pickle.dumps(value, protocol = _PICKLE_PROTOCOL)
        return value
    except Exception:  # noqa: BLE001 - live objects (a pipeline, an Event) go back as a ref
        return (_RemoteRef.__name__, name, _SERIALS.serial(name, value))


def _encode_ref_attr(name: str, value: Any) -> Any:
    # Plain data crosses; anything live (a pipeline, a lock, a bound method) stays a ref to read further.
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if not isinstance(value, _LOCK_TYPE) and not callable(value):
        try:
            pickle.dumps(value, protocol = _PICKLE_PROTOCOL)
            return value
        except Exception:  # noqa: BLE001
            pass
    return (_RemoteRef.__name__, name, _SERIALS.serial(name, value))


def _error_frame(call_id: int, exc: BaseException) -> tuple:
    try:
        payload = pickle.dumps(exc, protocol = _PICKLE_PROTOCOL)
        pickle.loads(payload)
    except Exception:  # noqa: BLE001
        payload = None
    return ("error", call_id, payload, type(exc).__name__, str(exc), traceback.format_exc())


def _child_reclaimable_gpu_memory_gb(visible: list[int]) -> Optional[dict[int, float]]:
    import torch

    import utils.hardware as hardware

    device_type = hardware.get_device()
    if device_type == hardware.DeviceType.CUDA:
        device_module = torch.cuda
    elif device_type == hardware.DeviceType.XPU:
        device_module = torch.xpu
    else:
        return None
    memory_reserved = getattr(device_module, "memory_reserved", None)
    device_count = int(device_module.device_count())
    if not callable(memory_reserved) or device_count <= 0:
        return None
    physical_ids = hardware.get_parent_visible_gpu_ids()
    if not physical_ids:
        physical_ids = sorted(visible) if len(visible) == device_count else None
    if not physical_ids or len(physical_ids) < device_count:
        return None
    return {
        int(physical_ids[ordinal]): max(int(memory_reserved(ordinal)) / float(1024**3), 0.0)
        for ordinal in range(device_count)
    }


def _child_empty_device_cache() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        xpu.empty_cache()


_WORKER_FNS = {
    "reclaimable_gpu_memory_gb": _child_reclaimable_gpu_memory_gb,
    "empty_device_cache": _child_empty_device_cache,
}


@contextmanager
def _slot_context(context: Optional[tuple], incoming: Callable[[Any], Any]):
    if context is None:
        yield
        return
    from core.inference import diffusion

    turn, follow_up = context
    reserved = diffusion._RESERVED_SLOT_TURN.set(incoming(turn))
    flag = diffusion._SLOT_FOLLOW_UP.set(follow_up)
    try:
        yield
    finally:
        diffusion._SLOT_FOLLOW_UP.reset(flag)
        diffusion._RESERVED_SLOT_TURN.reset(reserved)


def serve(target: Any, stdin, stdout) -> None:
    from core.inference.diffusion_bg_compile import render_flags_applied
    from core.inference.generation_ticket import GenerationTicket, generation_ticket
    from utils.account_context import run_as

    send_lock = threading.Lock()
    tickets: dict[int, GenerationTicket] = {}
    tickets_lock = threading.Lock()
    waiter_cm: dict[int, Any] = {}
    handles: dict[int, Callable[..., Any]] = {}
    tokens: dict[int, object] = {}
    handle_ids = itertools.count(1)
    replies: dict[int, _Pending] = {}
    replies_lock = threading.Lock()
    # Written by a sender thread: a finalizer can run while this thread already holds send_lock.
    outbox: "queue.SimpleQueue[tuple]" = queue.SimpleQueue()

    def send_outbox() -> None:
        while True:
            _write_frame(stdout, send_lock, outbox.get())

    _SERIALS.on_dead = lambda serial: outbox.put(("ref_dead", serial))

    threading.Thread(target = send_outbox, daemon = True, name = "diffusion-worker-outbox").start()

    def callback_stub(callback_id: int) -> Callable[..., Any]:
        def stub(*args: Any, **kwargs: Any) -> Any:
            request_id = next(handle_ids)
            pending = _Pending()
            with replies_lock:
                replies[request_id] = pending
            body = pickle.dumps((args, kwargs), protocol = _PICKLE_PROTOCOL)
            _write_frame(stdout, send_lock, ("callback", callback_id, request_id, body))
            pending.event.wait()
            if pending.ok:
                return pending.value
            raise pending.value

        weakref.finalize(stub, outbox.put, ("forget_callback", callback_id))
        return stub

    def incoming(value: Any) -> Any:
        if isinstance(value, tuple) and len(value) == 2:
            if value[0] == _CALLBACK:
                return callback_stub(value[1])
            if value[0] == _TOKEN:
                # A token the server dropped is gone from every queue too: a fresh one reads as absent.
                return tokens.get(value[1]) or object()
        return value

    def outgoing(value: Any) -> Any:
        if type(value) is object:
            tokens[id(value)] = value
            return (_TOKEN, id(value))
        if callable(value) and not isinstance(value, type):
            handle = next(handle_ids)
            handles[handle] = value
            return (_HANDLE, handle)
        return value

    def run(
        op: str,
        call_id: int,
        body: bytes,
        ticket: GenerationTicket,
        waiter: Any = None,
    ) -> None:
        try:
            account, *payload = pickle.loads(body)
            if op == "waiter":
                if isinstance(waiter, BaseException):
                    raise waiter
                waited, ended = waiter
                try:
                    while not (waited.wait(0.05) or ended.is_set()):
                        pass
                finally:
                    waiter_cm.pop(call_id).__exit__(None, None, None)
                value = waited.is_set()
            elif op == "getattr":
                value = _encode_attr(payload[0], getattr(target, payload[0]))
            elif op == "refattr":
                serial, attr = payload
                held = _SERIALS.get(serial)
                if held is None:
                    raise AttributeError(attr)
                # Its own strong-hold slot, so it never evicts a top-level attribute of the same name.
                value = _encode_ref_attr(f"@ref.{attr}", getattr(held, attr))
            else:
                method, args, kwargs = payload
                if method == _HANDLE:
                    fn, args = handles[args[0]], args[1:]
                elif method.startswith(_WORKER_FN):
                    fn = _WORKER_FNS[method[len(_WORKER_FN) :]]
                else:
                    fn = target
                    for part in method.split("."):
                        fn = getattr(fn, part)
                args = tuple(incoming(a) for a in args)
                kwargs = {k: incoming(v) for k, v in kwargs.items()}
                recheck = kwargs.pop(_RECHECK, None)
                if recheck is not None:
                    kwargs["only_if"] = _child_guard(target, recheck)
                slot_context = kwargs.pop(_SLOT_CONTEXT, None)
                flags = kwargs.pop(_RENDER_FLAGS, None)

                def invoke() -> Any:
                    with generation_ticket(ticket), _slot_context(slot_context, incoming):
                        with render_flags_applied(flags):
                            return fn(*args, **kwargs)

                value = outgoing(run_as(account, invoke) if account is not None else invoke())
            frame = ("result", call_id, pickle.dumps(value, protocol = _PICKLE_PROTOCOL))
        except BaseException as exc:  # noqa: BLE001 - every failure goes back to the caller
            frame = _error_frame(call_id, exc)
        finally:
            with tickets_lock:
                tickets.pop(call_id, None)
        _write_frame(stdout, send_lock, frame)

    _write_frame(stdout, send_lock, ("ready", os.getpid()))
    while True:
        try:
            message = _read_frame(stdin)
        except EOFError:
            return
        op = message[0]
        if op == "shutdown":
            return
        if op == "forget":
            _, kind, ident = message
            (tokens if kind == _TOKEN else handles).pop(ident, None)
            continue
        if op == "callback_result":
            _, request_id, ok, payload = message
            with replies_lock:
                pending = replies.pop(request_id, None)
            if pending is not None:
                if ok:
                    pending.value, pending.ok = pickle.loads(payload), True
                else:
                    pending.value = DiffusionWorkerClient._rebuild_error(payload)
                pending.event.set()
            continue
        if op == "cancel":
            with tickets_lock:
                ticket = tickets.get(message[1])
            if ticket is not None:
                ticket.stop()
            continue
        # Registered before the thread starts, so a Stop sent right behind the call is not lost.
        ticket = GenerationTicket()
        with tickets_lock:
            tickets[message[1]] = ticket
        waiter = None
        if op == "waiter":
            # Entered here, in frame order, so a cancel_generate sent after it already sees this waiter.
            waited, ended = threading.Event(), threading.Event()
            ticket.bind(ended)
            try:
                account, method = pickle.loads(message[2])
                # The queued waiter is told when a Stop reaches it; a slot turn just holds its place.
                if method in ("generation_waiter", "generation_rider"):
                    manager = getattr(target, method)(waited)
                elif method == "jump_slot_queue":
                    manager = target.jump_slot_queue()
                else:
                    raise ValueError(f"Cannot hold {method!r} in the image worker.")
                # Under the caller's account, so an account-scoped Stop still selects this waiter.
                if account is not None:
                    run_as(account, manager.__enter__)
                else:
                    manager.__enter__()
            except Exception as exc:  # noqa: BLE001 - reported on the call, never kills the loop
                waiter = exc
            else:
                waiter_cm[message[1]] = manager
                waiter = (waited, ended)
        threading.Thread(
            target = run,
            args = (*message, ticket, waiter),
            daemon = True,
            name = f"diffusion-worker-{op}",
        ).start()


def main(argv: list[str]) -> None:
    if _BACKEND_PATH not in sys.path:
        sys.path.insert(0, _BACKEND_PATH)
    # The frames own fd 0 and 1; anything a library prints goes to stderr instead.
    stdin = os.fdopen(os.dup(0), "rb", buffering = 0)
    stdout = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    target = _load_target(argv[0] if argv else _DEFAULT_TARGET)
    try:
        serve(target, stdin, stdout)
    finally:
        # Exit without waiting on daemon threads still inside a render; the device is freed with the process.
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
