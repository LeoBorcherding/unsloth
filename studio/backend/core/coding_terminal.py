# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Decide whether a Code terminal command runs, and whether Studio's sandbox has to start it."""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import threading
import time

from auth.policy import installation_has_managed_accounts
from core import coding_command_policy as command_policy
from state import tool_policy

MODES = ("ask", "auto", "off", "full")
# Elsewhere an admitted command runs like one typed into the user's own terminal.
SANDBOXED = sys.platform == "linux"


def _authorize(mode: str, path: str) -> None:
    from core.inference import os_sandbox
    from utils.paths import studio_root

    if installation_has_managed_accounts():
        raise ValueError("The Studio coding terminal requires a single-owner Studio installation.")
    tool_policy.require_tool_access(mode)
    # A chat without a project has a folder of its own there.
    root, chats = os.path.realpath(path), os.path.realpath(studio_root() / "coding" / "chats")
    within = os_sandbox._is_within
    if (root == chats or not within(root, chats)) and any(
        within(root, state) for state in os_sandbox.studio_state_roots()
    ):
        raise ValueError("Commands can't run in Studio's own folder. Open a project folder.")


def _containable(path: str) -> str:
    """The folder a sandboxed command may change. A home or system folder holds too much for that."""
    from core.inference import os_sandbox
    from core.rag.folder_sync import validate_folder_path

    root = validate_folder_path(path)
    if any(os_sandbox._is_within(state, root) for state in os_sandbox.studio_state_roots()):
        raise ValueError("The sandbox can't open a folder that holds Studio's own.")
    return root


def checkout(mode: str, path: str) -> str:
    """The project folder of a command that Studio's sandbox starts."""
    _authorize(mode, path)
    return _containable(path)


# A failing check can take 30 seconds, so the commands of the next few get the same answer.
_RECHECK_SECONDS = 15.0
_refusal: tuple[float, str] | None = None
_checking = threading.Lock()


def require_sandbox() -> None:
    """Say how to get the sandbox when this computer cannot start one."""
    global _refusal
    from core.inference import os_sandbox

    # Commands asked about at once wait here for one answer.
    with _checking:
        if _refusal and time.monotonic() < _refusal[0]:
            raise ValueError(_refusal[1])
        capability = os_sandbox.capability_snapshot(execution_kind = "terminal")
        if not capability.available and capability.protection_state != "undecided":
            # This failure is remembered, and the person may have fixed it since. An undecided one is never kept.
            capability = os_sandbox.capability_snapshot(execution_kind = "terminal", force = True)
        if capability.available:
            _refusal = None
            return
        fix = capability.remediation.replace(os_sandbox._FALLBACK_NOTE, "").strip()
        reason = (
            "Commands run in Studio's sandbox, which this computer cannot start. "
            f"{fix} Until then, commands run only in Build mode with Full access, without a sandbox."
        )
        _refusal = (time.monotonic() + _RECHECK_SECONDS, reason)
        raise ValueError(reason)


def asks(
    mode: str,
    command: str,
    root: str,
    *,
    sandboxed: bool = SANDBOXED,
    powershell: bool = sys.platform == "win32",
) -> bool:
    """Whether the user confirms this command first."""
    # Without a sandbox to contain it, Run automatically still asks about a risky command, as in Chat.
    if mode == "full" or (mode == "off" and sandboxed):
        return False
    if mode == "ask":
        try:
            prefixes = command_policy.allowlists().get(root, [])
        except sqlite3.Error:
            prefixes = []
        # An always-allowed command still asks whenever Auto would ask.
        if not command_policy.allows(command, root, prefixes):
            return True
        mode = "auto"
    if command_policy.reads_only_inside(command, root):
        return False
    # The classifier knows Chat's working folder, not this checkout, so hand it relative paths.
    relative = re.sub(re.escape(root) + r"(?=$|[/\\\s'\";|&)])", ".", command)
    return tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = {"command": relative},
        sandbox_level = "high" if sandboxed else "low",
    ) or (powershell and command_policy.powershell_is_risky(relative))


def decide(mode: str, command: str, cwd: str) -> dict:
    from fastapi import HTTPException

    root, sandboxed = os.path.realpath(cwd), SANDBOXED
    try:
        _authorize(mode, cwd)
        if sandboxed:
            try:
                _containable(cwd)
            except ValueError:
                # As on macOS and Windows, a risky command then asks first.
                sandboxed = False
            if sandboxed and mode != "full":
                require_sandbox()
        decision, reason = (
            ("ask" if asks(mode, command, root, sandboxed = sandboxed) else "run"),
            None,
        )
    except HTTPException as exc:
        decision, reason = "refuse", str(exc.detail)
    except (OSError, ValueError) as exc:
        decision, reason = "refuse", str(exc)
    return {"decision": decision, "reason": reason, "sandbox": sandboxed}
