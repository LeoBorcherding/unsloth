# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The terminal approval card's "Always allow <command>": one owner allow rule for that exact command."""

import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from auth.authentication import get_current_subject
from loggers import get_logger
from routes.settings import ToolHooksResponse, _require_installation_owner, _require_ui_session
from utils.utils import log_and_http_error, safe_curated_detail

router = APIRouter(dependencies = [Depends(_require_installation_owner)])
logger = get_logger(__name__)

# The rule saved for one card: this command and nothing else. A prefix would also trust later
# words, and for most programs extra flags or operands change what runs.
MAX_COMMAND_CHARS = 240


class ToolHookSuggestion(BaseModel):
    command: Optional[str] = None


class ToolHookFromApproval(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    session_id: StrictStr = Field(min_length = 1, max_length = 256)
    approval_id: StrictStr = Field(min_length = 1, max_length = 256)
    command: StrictStr = Field(min_length = 1, max_length = MAX_COMMAND_CHARS)


def _exact_pattern(command: str) -> str:
    # Case-sensitive (rules compile with IGNORECASE) and anchored at the end; spacing may vary.
    return "(?-i:" + r"\s+".join(re.escape(word) for word in command.split()) + r")\Z"


def _suggestion(session_id: str, approval_id: str) -> Optional[str]:
    from state.tool_approvals import pending_terminal_command
    from state.tool_hooks import _allow_covers

    command = pending_terminal_command(approval_id, session_id)
    if not isinstance(command, str):
        return None
    shown = " ".join(command.split())
    if not shown or len(shown) > MAX_COMMAND_CHARS or not shown.isprintable():
        return None
    # The saved rule must let this very call through next time (no `;`, `|`, `$`, redirects...).
    if not _allow_covers(re.compile(_exact_pattern(shown), re.IGNORECASE), command):
        return None
    return shown


@router.get("/tool-hooks/suggestion", response_model = ToolHookSuggestion)
def suggest_tool_hook(
    session_id: str = Query(min_length = 1, max_length = 256),
    approval_id: str = Query(min_length = 1, max_length = 256),
    _ui_session: None = Depends(_require_ui_session),
) -> ToolHookSuggestion:
    """What a waiting terminal card may offer to always allow."""
    return ToolHookSuggestion(command = _suggestion(session_id, approval_id))


@router.post("/tool-hooks/from-approval", response_model = ToolHooksResponse)
def allow_from_approval(
    payload: ToolHookFromApproval,
    current_subject: str = Depends(get_current_subject),
    # Widens what runs unasked: the owner's console only, never an API key.
    _ui_session: None = Depends(_require_ui_session),
) -> ToolHooksResponse:
    """Saves the allow rule the card showed; refused unless it is still what the waiting call suggests."""
    from state.tool_hooks import add_rule

    suggested = _suggestion(payload.session_id, payload.approval_id)
    if suggested is None:
        raise HTTPException(
            status_code = 404, detail = "This request is no longer waiting for an answer."
        )
    if suggested != " ".join(payload.command.split()):
        raise HTTPException(
            status_code = 409, detail = "The command changed; review the request again."
        )
    try:
        rules = add_rule(
            {
                "name": f"Always allow {suggested}",
                "tool": "terminal",
                "field": "command",
                "pattern": _exact_pattern(suggested),
                "action": "allow",
            }
        )
    except ValueError as exc:
        raise log_and_http_error(
            exc,
            400,
            safe_curated_detail(exc, fallback = "Invalid tool rule."),
            event = "settings.tool_hook_from_approval_failed",
            log = logger,
        ) from exc
    except Exception as exc:
        raise log_and_http_error(
            exc,
            503,
            "Could not save the tool rule. Try again.",
            event = "settings.tool_hook_from_approval_failed",
            log = logger,
        ) from exc
    logger.info(
        "settings.tool_hook_allowed_from_card subject=%s command=%s", current_subject, suggested
    )
    return ToolHooksResponse(rules = rules)
