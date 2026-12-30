# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Decide whether a Code terminal command runs, and whether Studio's sandbox has to start it."""

from __future__ import annotations

import os
import re
import sqlite3
import sys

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


def contains(path: str) -> bool:
    """Whether Studio's sandbox holds the commands of this folder."""
    if not SANDBOXED:
        return False
    try:
        _containable(path)
    except (OSError, ValueError):
        return False
    return True


def checkout(mode: str, path: str) -> str:
    """The project folder of a command that Studio's sandbox starts."""
    _authorize(mode, path)
    return _containable(path)


def require_sandbox() -> None:
    """Say how to get the sandbox when this computer cannot start one."""
    from core.inference import os_sandbox

    capability = os_sandbox.capability_snapshot(execution_kind = "terminal")
    if not capability.available:
        # A failure is remembered, and the person may have fixed it since.
        capability = os_sandbox.capability_snapshot(execution_kind = "terminal", force = True)
    if not capability.available:
        fix = capability.remediation.replace(os_sandbox._FALLBACK_NOTE, "").strip()
        raise ValueError(
            "Commands run in Studio's sandbox, which this computer cannot start. "
            f"{fix} Until then, commands run only with Full access, without a sandbox."
        )


def asks(
    mode: str,
    command: str,
    root: str,
    *,
    sandboxed: bool = SANDBOXED,
    powershell: bool = sys.platform == "win32",
) -> bool:
    """Whether the user confirms this command first."""
    # Without a sandbox to contain it, Run automatically decides like Approve for me.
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
    if not powershell and command_policy.reads_only_inside(command, root):
        return False
    if not sandboxed:
        # Nothing would contain a mistake here, so a command Studio doesn't know asks.
        known = command_policy.known_inside(command, root, powershell)
        if known is None:
            return True
        command = known
    # The classifier knows Chat's working folder, not this checkout, so hand it relative paths.
    relative = re.sub(re.escape(root) + r"(?=$|[/\\\s'\";|&)])", ".", command)
    return tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = {"command": relative},
        sandbox_level = "high" if sandboxed else "low",
    )


def _asks_about_folder(command: str, root: str) -> bool:
    """Whether the user confirms because of the project: the sandbox may not hold the command in."""
    from core.inference import os_sandbox

    if command_policy.reads_only_inside(command, root):
        return False
    try:
        unfinished = os_sandbox.scan_workdir_for_host_channels(root)
    except os_sandbox.WorkdirUnsafeError:
        return True
    # In a project too large to check, Run automatically asks about risky commands, as in Chat.
    return bool(unfinished) and asks("auto", command, root)


# The sandbox shows these to every command, and approving a change to them opens nothing.
_SHOWN = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev", "/proc", "/sys")
_MAX_OUTSIDE = 32


def _outside(command: str, root: str, approvable: bool) -> list[str]:
    """What the launcher does with each path outside the project that the command names.

    An approval opens the paths the person read in the command, by Chat's rules for what may be
    opened. They are settled here, so a link changed after the approval opens nothing else.
    """
    from core.inference import os_sandbox, tools

    found = []
    for path, written in command_policy.outside_paths(command, root):
        if any(os_sandbox._is_within(path, shown) for shown in _SHOWN):
            continue
        opened = tools._vetted_host_grant(path, written) if approvable else None
        if opened is None:
            found.append(f"--hidden={path}")
        else:
            found.append(f"--{'write' if written else 'read'}={opened}")
    return list(dict.fromkeys(found))[:_MAX_OUTSIDE]


def decide(mode: str, command: str, cwd: str) -> dict:
    from fastapi import HTTPException

    root, sandboxed, outside = os.path.realpath(cwd), SANDBOXED, []
    try:
        _authorize(mode, cwd)
        if sandboxed and not contains(cwd):
            sandboxed = False
            # The sandbox was promised here, so nothing runs outside it unasked.
            mode = "full" if mode == "full" else "ask"
        if sandboxed and mode != "full":
            require_sandbox()
        ask = asks(mode, command, root, sandboxed = sandboxed) or (
            sandboxed and mode != "full" and _asks_about_folder(command, root)
        )
        decision, reason = ("ask" if ask else "run"), None
        if sandboxed:
            outside = _outside(command, root, approvable = decision == "ask")
    except HTTPException as exc:
        decision, reason = "refuse", str(exc.detail)
    except (OSError, ValueError) as exc:
        decision, reason = "refuse", str(exc)
    return {"decision": decision, "reason": reason, "sandbox": sandboxed, "outside": outside}
