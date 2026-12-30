# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth` on its own: Unsloth's coding agent, in the current folder."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Optional
import urllib.error
import urllib.request

import typer

from unsloth_cli._inference import (
    _USER_AGENT,
    _studio_token,
    ensure_studio_backend_path,
    find_studio_server,
    is_loopback_url,
    urlopen_no_redirect,
    verify_studio_identity,
)

_START_TIMEOUT_S = 180


def installed():
    """The agent the desktop app installed, or None."""
    ensure_studio_backend_path(seed_cache_env = False)
    from core import coding_install

    return coding_install.locate()


def open_agent(agent, arguments: list) -> int:
    from core import coding_install

    base = find_studio_server()
    started = base is None
    if started:
        base = _start_studio()
    elif not (is_loopback_url(base) and verify_studio_identity(base)):
        _fail(
            f"The Unsloth at {base} belongs to another computer or user, so the agent can't use it."
        )
    with _attach(base) as studio:
        grant = json.loads(studio.readline())
        environment = {
            **os.environ,
            "MIMIR_CODING_AGENT_DIR": str(coding_install.profile_dir()),
            "MIMIR_HOST_CONFIG": grant["host_config"],
        }
        # Ctrl+C is the agent's. Ignoring it here instead would make the agent ignore it too.
        signal.signal(signal.SIGINT, lambda *_: None)
        with coding_install.lend_local_models(**grant["local_models"]) as (variables, options):
            process = subprocess.Popen(
                [agent.executable, *arguments], env = {**environment, **variables}, **options
            )
        code = process.wait()
    if started:
        typer.echo(f"Unsloth is still running at {base}.")
        typer.echo("Stop it with: unsloth studio stop")
    return code


def _fail(message: str):
    typer.echo(f"Error: {message}", err = True)
    raise typer.Exit(code = 1)


def _attach(base: str):
    """Studio lends its models and connections until this response is closed."""
    request = urllib.request.Request(
        f"{base}/api/coding/attach",
        data = b"",
        headers = {"Authorization": f"Bearer {_studio_token()}", "User-Agent": _USER_AGENT},
    )
    try:
        return urlopen_no_redirect(request, timeout = 60)
    except urllib.error.HTTPError as error:
        if error.code in (404, 405):
            _fail("The running Unsloth is an older version. Restart it, then try again.")
        try:
            detail = json.loads(error.read())["detail"]
        except (KeyError, TypeError, ValueError):
            detail = f"it answered with status {error.code}"
        _fail(f"Unsloth can't open the coding agent: {detail}")
    except OSError as error:
        _fail(f"Unsloth at {base} did not answer: {error}")


def _start_studio() -> str:
    from unsloth_cli.commands.studio import _managed_cli_argv

    if os.environ.get("UNSLOTH_STUDIO_URL"):
        _fail(f"No Unsloth is running at {os.environ['UNSLOTH_STUDIO_URL']}.")
    typer.echo("Starting Unsloth…")
    options: dict = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    with tempfile.NamedTemporaryFile(prefix = "unsloth-", suffix = ".log", delete = False) as log:
        server = subprocess.Popen(
            [*_managed_cli_argv(Path(sys.executable)), "studio", "--api-only", "--silent"],
            stdin = subprocess.DEVNULL,
            stdout = log,
            stderr = subprocess.STDOUT,
            **options,
        )
    deadline = time.monotonic() + _START_TIMEOUT_S
    while time.monotonic() < deadline and server.poll() is None:
        base: Optional[str] = find_studio_server(timeout = 1.0)
        if base is not None and verify_studio_identity(base):
            return base
        time.sleep(0.2)
    lines = Path(log.name).read_text(encoding = "utf-8", errors = "replace").split("\n")
    reason = next((line.strip() for line in reversed(lines) if line.strip()), "It gave no reason.")
    _fail(f"Unsloth didn't start: {reason}\nThe full log is {log.name}.")
