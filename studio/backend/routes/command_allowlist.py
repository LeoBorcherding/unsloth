# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Settings > terminal commands: the user's allowlist of commands that never stop to ask."""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject
from auth.policy import OwnerOnly
from core.inference.command_allowlist import MAX_ENTRY_CHARS, AllowlistStoreError
from loggers import get_logger

logger = get_logger(__name__)

router = APIRouter()


class CommandAllowlistStatus(BaseModel):
    commands: list[str] = []


class ApprovalRef(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    session_id: str = Field(min_length = 1, max_length = 256)
    approval_id: str = Field(min_length = 1, max_length = 256)


class ApprovalCommandRequest(ApprovalRef):
    command: str = Field(min_length = 1, max_length = MAX_ENTRY_CHARS)


class SuggestionStatus(BaseModel):
    command: Optional[str] = None


def _suggestion(session_id: str, approval_id: str) -> Optional[str]:
    from core.inference.command_allowlist import suggest_entry
    from state.tool_approvals import pending_terminal_command
    return suggest_entry(pending_terminal_command(approval_id, session_id))


class CommandRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    command: str = Field(min_length = 1, max_length = MAX_ENTRY_CHARS)


def _status() -> CommandAllowlistStatus:
    from core.inference import command_allowlist
    return CommandAllowlistStatus(commands = command_allowlist.get_allowlist())


@router.get("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def get_command_allowlist(current_subject: str = Depends(get_current_subject)):
    """The owner manages this list in Settings; approval cards only add to it."""
    return await asyncio.to_thread(_status)


@router.post("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def allow_terminal_command(
    payload: CommandRequest, current_subject: str = Depends(get_current_subject)
):
    """Allow one command, exactly as written; allowing `git` trusts git entirely."""
    from core.inference import command_allowlist

    try:
        commands = await asyncio.to_thread(command_allowlist.add_command, payload.command)
    except AllowlistStoreError as exc:
        # A locked-database blip is the server's condition, not a bad entry: retryable 503.
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    logger.info(
        "settings.terminal_command_allowed subject=%s command=%s", current_subject, payload.command
    )
    return CommandAllowlistStatus(commands = commands)


@router.delete("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def remove_terminal_command(
    command: str = Query(min_length = 1, max_length = MAX_ENTRY_CHARS),
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import command_allowlist

    try:
        commands = await asyncio.to_thread(command_allowlist.remove_command, command)
    except AllowlistStoreError as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    logger.info("settings.terminal_command_removed subject=%s command=%s", current_subject, command)
    return CommandAllowlistStatus(commands = commands)


@router.get("/suggestion", response_model = SuggestionStatus, dependencies = [OwnerOnly])
async def suggest_from_approval(
    session_id: str = Query(min_length = 1, max_length = 256),
    approval_id: str = Query(min_length = 1, max_length = 256),
    current_subject: str = Depends(get_current_subject),
):
    """What a waiting terminal call's card may offer to always allow, built from the call the server holds."""
    return SuggestionStatus(command = await asyncio.to_thread(_suggestion, session_id, approval_id))


@router.post("/from-approval", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def allow_from_approval(
    payload: ApprovalCommandRequest, current_subject: str = Depends(get_current_subject)
):
    """Save the entry a card showed. Refused unless it is still what the waiting call suggests, so the label is what gets trusted."""
    from core.inference import command_allowlist

    suggested = await asyncio.to_thread(_suggestion, payload.session_id, payload.approval_id)
    if suggested is None:
        raise HTTPException(
            status_code = 404, detail = "This request is no longer waiting for an answer."
        )
    if suggested.casefold() != " ".join(payload.command.split()).casefold():
        raise HTTPException(
            status_code = 409, detail = "The command changed; review the request again."
        )
    try:
        commands = await asyncio.to_thread(command_allowlist.add_command, suggested)
    except AllowlistStoreError as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    logger.info(
        "settings.terminal_command_allowed_from_card subject=%s command=%s",
        current_subject,
        suggested,
    )
    return CommandAllowlistStatus(commands = commands)
