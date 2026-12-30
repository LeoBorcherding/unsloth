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


def checkout(mode: str, path: str) -> str:
    if installation_has_managed_accounts():
        raise ValueError("The Studio coding terminal requires a single-owner Studio installation.")

    tool_policy.require_tool_access(mode)
    from core.inference import os_sandbox
    from core.rag.folder_sync import validate_folder_path

    root = validate_folder_path(path)
    within = os_sandbox._is_within
    if any(
        within(root, state) or within(state, root) for state in os_sandbox.studio_state_roots()
    ):
        raise ValueError("Select a project checkout outside Studio storage.")
    return root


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
    try:
        root = checkout(mode, cwd)
        decision, reason = ("ask" if asks(mode, command, root) else "run"), None
    except HTTPException as exc:
        decision, reason = "refuse", str(exc.detail)
    except (OSError, ValueError) as exc:
        decision, reason = "refuse", str(exc)
    return {"decision": decision, "reason": reason, "sandbox": SANDBOXED}
