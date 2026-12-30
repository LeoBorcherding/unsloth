# SPDX-License-Identifier: AGPL-3.0-only
"""Start a command Studio admitted, inside the sandbox of the selected Linux checkout."""

import atexit
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

# Invoked as python -I with a user checkout as cwd. Import from the installed backend.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# The backend logs to sys.stdout, and a launch's stdout is the command's output.
sys.stdout = open(os.devnull, "w", encoding = "utf-8")

from core.coding_terminal import MODES, checkout
from core.coding_worktree import worktree_repository
from core.inference import os_sandbox


def launch_request(text: str) -> tuple[dict[str, str], tuple[str, ...]]:
    """The variables and writable paths Mimir sends a shell launcher on stdin."""
    request = json.loads(text)
    if not isinstance(request, dict) or set(request) != {"env", "writable"}:
        raise ValueError('Expected a launch request with "env" and "writable".')
    env, writable = request["env"], request["writable"]
    if not isinstance(env, dict) or not all(
        isinstance(name, str)
        and isinstance(value, str)
        and name
        and "=" not in name
        and "\x00" not in name + value
        for name, value in env.items()
    ):
        raise ValueError("Expected the launch's environment variables.")
    if not isinstance(writable, list) or not all(
        isinstance(path, str) and os.path.isabs(path) and "\x00" not in path for path in writable
    ):
        raise ValueError("Expected absolute writable paths.")
    return env, tuple(writable)


def _prepare(plan: os_sandbox.ToolLaunchPlan) -> os_sandbox.PreparedSandboxLaunch:
    """Prepare a launch, with the sandbox's self-test shared by the commands of a few minutes."""
    from core.inference import sandbox_probe, tools
    from utils.paths import studio_root

    saved = str(studio_root() / "coding" / ".sandbox-check.json")
    known = sandbox_probe.load_pass(saved)
    try:
        prepared = tools._prepare_tool_launch(plan)
    except os_sandbox.SandboxUnavailableError:
        Path(saved).unlink(missing_ok = True)
        raise
    if not known:
        sandbox_probe.save_pass(saved)
    return prepared


def launch(
    mode: str,
    session: str,
    root: str,
    env: dict[str, str],
    writable: tuple[str, ...],
    command: list[str],
) -> int:
    """Run the shell argv Mimir appended, confined to the checkout."""
    from core.inference import tools

    # The shell's exports reach this process too. Nothing started outside the sandbox may follow them.
    for name in env:
        os.environ.pop(name, None)
    root = checkout(mode, root)
    cwd = os.getcwd()
    safe_env = tools._build_safe_env(root, private_temp_dir = "/tmp")
    # HOME is the checkout here, so Git would not find who is committing.
    git_identity = tools._git_identity_env(command[-1], root)
    safe_env |= git_identity
    for path in git_identity.values():
        atexit.register(shutil.rmtree, os.path.dirname(path), ignore_errors = True)
    start = cwd if os.path.commonpath((cwd, root)) == root else root
    if start != cwd:
        print(
            f"Studio terminal: {cwd} is outside the sandbox, so this command starts in {root}.",
            file = sys.stderr,
            flush = True,
        )
    # A linked worktree's Git lives in its repository, which follows the checkout:
    # writable in Build, read-only in Plan.
    repository = worktree_repository(root)
    git_dirs = (repository,) if repository else ()
    # Mimir's timeout_seconds owns the launch's lifetime: a non-number leaves RLIMIT_CPU unset.
    os.environ["UNSLOTH_STUDIO_SANDBOX_CPU_S"] = "unlimited"
    tools._refresh_sandbox_memory_limit()
    prepared = _prepare(
        os_sandbox.ToolLaunchPlan(
            # env applies the listed variables after the sandbox sets HOME, PATH and TMPDIR.
            argv = (
                "env",
                "-C",
                start,
                *(f"{name}={value}" for name, value in env.items()),
                *command,
            ),
            workdir = root,
            env = safe_env,
            preexec_fn = tools._sandbox_preexec,
            requested_mode = "required",
            execution_kind = "terminal",
            share_model_storage = False,
            approved_write_paths = writable + (git_dirs if session == "build" else ()),
            approved_read_paths = git_dirs if session == "plan" else (),
        )
    )
    proc = None
    try:
        if session == "plan":
            # Plan reads the project: remount its checkout bind read-only before the command starts.
            separator = prepared.argv.index("--")
            prepared.argv = (
                *prepared.argv[:separator],
                "--remount-ro",
                root,
                *prepared.argv[separator:],
            )
        options = tools._apply_prepared_launch(prepared, {"stdin": subprocess.DEVNULL})
        proc = os_sandbox.spawn_prepared_launch(prepared, **options)
        signal.signal(signal.SIGTERM, lambda *_: tools._killpg_captured(proc.pid))
        status = proc.wait()
        return status if status >= 0 else 128 - status
    finally:
        if proc is not None:
            # Each launch owns its process group, which can outlive its shell.
            tools._killpg_captured(proc.pid)
            proc.wait()
        prepared.cleanup()


def main() -> int:
    try:
        if sys.platform != "linux":
            raise ValueError("The Studio coding sandbox requires Linux.")
        mode, session, root, *command = sys.argv[1:] if len(sys.argv) >= 5 else ("", "", "")
        if mode not in MODES or session not in {"build", "plan"}:
            raise ValueError(
                "Expected a permission mode, a session mode, a checkout and a command."
            )
        env, writable = launch_request(sys.stdin.read())
        return launch(mode, session, root, env, writable, command)
    except (OSError, ValueError, os_sandbox.SandboxUnavailableError) as exc:
        print(f"Studio terminal: {exc}", file = sys.stderr)
        return 125
    except Exception as exc:
        # Imported here: only a refusal needs FastAPI, and every command would wait for it.
        from fastapi import HTTPException

        if not isinstance(exc, HTTPException):
            raise
        print(f"Studio terminal: {exc.detail}", file = sys.stderr)
        return 125


if __name__ == "__main__":
    status = main()
    sys.stderr.flush()
    # os._exit skips these, and the Git name file is removed in one.
    atexit._run_exitfuncs()
    # Unloading the backend's modules only delays the command's result.
    os._exit(status)
