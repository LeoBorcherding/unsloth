# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Code starts no work while tools are paused or off, as chat runs none. The tunnel is faked."""

import httpx
import pytest

from state import tool_policy
from .test_coding import RuntimeDouble, coding_app  # Reuse the isolated authenticated app fixture.

CHAT = "/api/coding/conversations/c"
GOAL = {"revision": "r"}
PLAN = {"plan_id": "p", "revision": "r"}
COMMAND = {"operation_id": "op"}
STARTS_WORK = [
    ("/api/coding/conversations", {"cwd": "/"}),
    (f"{CHAT}/prompts", {"submission_key": "key", "text": "work"}),
    (f"{CHAT}/plan-actions", {**PLAN, "decision": "implement"}),
    (f"{CHAT}/plan-actions", {**PLAN, "decision": "implement_fresh"}),
    (f"{CHAT}/goal", {**GOAL, "action": "start", "objective": "work"}),
    (f"{CHAT}/goal", {**GOAL, "action": "edit", "objective": "work"}),
    (f"{CHAT}/goal", {**GOAL, "action": "resume"}),
    (f"{CHAT}/commands", {**COMMAND, "name": "goal", "tail": "work"}),
    (f"{CHAT}/children/child/attempts/1/messages", {"text": "work"}),
]
ANSWER = {
    "subscription": "view",
    "answers": [{"question_id": "q", "selected_options": ["Allow"], "freeform_text": None}],
}
STARTS_NOTHING = [
    (f"{CHAT}/open", None),
    (f"{CHAT}/requests/request/cancel", None),
    (f"{CHAT}/requests/request/withdraw", None),
    (f"{CHAT}/children/child/attempts/1/stop", None),
    (f"{CHAT}/user-requests/question/answers", ANSWER),
    (f"{CHAT}/plan-actions", {**PLAN, "decision": "save_and_stop"}),
    (f"{CHAT}/goal", {**GOAL, "action": "pause"}),
    (f"{CHAT}/goal", {**GOAL, "action": "clear"}),
    (f"{CHAT}/commands", {**COMMAND, "name": "dev.mimir.git-workspace:git-workspace"}),
    (f"{CHAT}/commands", {**COMMAND, "name": "studio.sandbox-terminal:permissions"}),
]


@pytest.fixture
def post(coding_app, monkeypatch):
    """post(path, body, local) -> (response, what reached the agent)"""
    app, headers = coding_app
    app.add_middleware(tool_policy.DirectLocalToolsMiddleware)
    monkeypatch.setattr("utils.host_policy.tunnel_connector_active", lambda: True)
    monkeypatch.setattr("utils.remote_access_settings.remote_access_allows_tools", lambda: False)
    tool_policy.reset_tool_policy()
    calls = []

    class Runtime(RuntimeDouble):
        async def command(
            self,
            method,
            params,
            *,
            expected_generation = None,
        ):
            calls.append(method)
            return {"info": {"id": "c", "cwd": "/"}}

    app.state.coding_runtime = Runtime()

    async def send(
        path,
        body,
        local = False,
    ):
        calls.clear()
        # The tunnel's connector is on this PC too, so only its headers tell a remote browser apart.
        remote = {} if local else {"CF-Connecting-IP": "203.0.113.7"}
        async with httpx.AsyncClient(
            transport = httpx.ASGITransport(app = app, client = ("127.0.0.1", 5000)),
            base_url = "http://127.0.0.1",
            headers = {**headers, **remote},
        ) as client:
            return await client.post(path, json = body), list(calls)

    yield send
    tool_policy.reset_tool_policy()


@pytest.mark.asyncio
@pytest.mark.parametrize("path,body", STARTS_WORK)
async def test_a_remote_browser_starts_no_work_while_tools_are_paused(post, path, body):
    response, calls = await post(path, body)
    assert response.status_code == 403
    assert response.json()["detail"] == tool_policy.TOOL_CALLS_PAUSED_MESSAGE
    # The page signs the owner out of Code on this header.
    assert "X-Mimir-Access-Revoked" not in response.headers
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path,body", STARTS_WORK)
async def test_work_starts_with_tools_allowed_and_at_the_pc_itself(post, monkeypatch, path, body):
    response, calls = await post(path, body, local = True)
    assert response.status_code != 403 and calls
    monkeypatch.setattr("utils.remote_access_settings.remote_access_allows_tools", lambda: True)
    response, calls = await post(path, body)
    assert response.status_code != 403 and calls


@pytest.mark.asyncio
@pytest.mark.parametrize("path,body", STARTS_WORK)
async def test_a_server_with_tools_off_starts_no_work_for_anyone(post, monkeypatch, path, body):
    monkeypatch.setattr("utils.host_policy.tunnel_connector_active", lambda: False)
    tool_policy.set_tool_policy(False)
    for local in (True, False):
        response, calls = await post(path, body, local)
        assert response.status_code == 403 and calls == []
        assert response.json()["detail"] == "Tools are disabled on this server"


@pytest.mark.asyncio
@pytest.mark.parametrize("path,body", STARTS_NOTHING)
async def test_running_work_can_be_answered_and_stopped_while_tools_are_paused(post, path, body):
    response, calls = await post(path, body)
    assert response.status_code != 403 and calls
