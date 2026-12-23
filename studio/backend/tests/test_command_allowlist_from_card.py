# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The approval card's "Always allow <command>": the server builds the entry from the waiting call."""

import pytest

from core.inference import command_allowlist
from core.inference.command_allowlist import suggest_entry
from state import tool_approvals, tool_policy


@pytest.fixture(autouse = True)
def stored_settings(monkeypatch):
    from storage import studio_db

    box: dict = {}
    monkeypatch.setattr(
        studio_db, "get_app_settings", lambda keys: {k: box[k] for k in keys if k in box}
    )
    monkeypatch.setattr(
        studio_db,
        "upsert_app_settings",
        lambda settings, *, read_back = True: box.update(settings) or settings,
    )
    command_allowlist.invalidate_allowlist_cache()
    yield box
    command_allowlist.invalidate_allowlist_cache()


@pytest.mark.parametrize(
    "command, entry",
    [
        ("git status", "git status"),
        ("git status -s", "git status"),
        ("  git   log  --oneline ", "git log"),
        ("ls", "ls"),
        (
            "python ~/.unsloth/skills/report/run.py --out x.md",
            "python ~/.unsloth/skills/report/run.py",
        ),
        ("npm test 2>&1", "npm test"),
        ("uv run pytest -q tests", "uv run pytest"),
        ("npm run build", "npm run build"),
        ("docker ps -a", "docker ps"),
        ("make lint", "make lint"),
    ],
)
def test_suggests_the_head_and_first_plain_argument(command, entry):
    assert suggest_entry(command) == entry
    assert command_allowlist.command_is_allowed(command, allowlist = [entry])


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",  # a flag is never part of a trusted prefix
        "rm -rf build",
        "git status && rm -rf ~",  # compound
        "git status; whoami",
        "echo hi | sh",
        "CI=1 npm test",  # env prefix
        "GIT_PAGER=sh git log",
        "sudo apt install x",  # the next word is another program
        "env rm x",
        "xargs rm",
        "eval ls",
        "timeout 10 rm -rf build",  # wrappers: the next word is the real command
        "nice -n 5 make",
        "nohup rm x",
        "time rm x",
        "ssh host rm -rf /",
        "find . -delete",
        "find src",
        "uv run",  # a runner with nothing after it would trust every script
        "npm exec -- rm x",
        "docker run --rm img",
        "docker exec web ls",  # the program sits past the container
        "podman run img sh",
        "kubectl exec pod -- ls",
        "uv tool run pytest",  # nested subcommand
        "uv tool install ruff",
        "$CMD status",
        'git commit -m "$(rm -rf /)"',
        "echo `whoami`",
        "(cd x && ls)",
        "cat > out.txt",
        'python "my dir/run.py"',  # a spaced value would read as two words in the entry
        "",
        "   ",
        "x" * 9000,
    ],
)
def test_offers_nothing_it_cannot_show_honestly(command):
    assert suggest_entry(command) is None


def test_non_string_offers_nothing():
    assert suggest_entry(None) is None
    assert suggest_entry(["git", "status"]) is None


def _waiting_terminal_call(command, session = "s1"):
    approval_id = tool_approvals.new_approval_id()
    slot = tool_approvals.begin_tool_decision(session, approval_id)
    tool_approvals.note_host_access(approval_id, "terminal", {"command": command})
    return approval_id, slot


def test_the_slot_answers_only_while_waiting_and_only_in_its_session():
    approval_id, slot = _waiting_terminal_call("git status")
    assert tool_approvals.pending_terminal_command(approval_id, "s1") == "git status"
    assert tool_approvals.pending_terminal_command(approval_id, "other") is None
    assert tool_approvals.resolve_tool_decision(approval_id, "allow", "s1")
    assert tool_approvals.pending_terminal_command(approval_id, "s1") is None
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_a_non_terminal_call_stores_no_command():
    approval_id = tool_approvals.new_approval_id()
    slot = tool_approvals.begin_tool_decision("s1", approval_id)
    tool_approvals.note_host_access(approval_id, "python", {"command": "git status"})
    assert tool_approvals.pending_terminal_command(approval_id, "s1") is None
    tool_approvals.abort_tool_decision(slot, approval_id)


@pytest.fixture
def client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes.command_allowlist import router

    app = FastAPI()
    app.include_router(router, prefix = "/api/command-allowlist")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    return TestClient(app)


def test_card_routes_save_the_shown_entry_and_the_next_call_skips_the_prompt(client):
    approval_id, slot = _waiting_terminal_call("git status --short")
    ref = {"session_id": "s1", "approval_id": approval_id}
    suggestion = client.get("/api/command-allowlist/suggestion", params = ref)
    assert suggestion.status_code == 200 and suggestion.json() == {"command": "git status"}

    saved = client.post(
        "/api/command-allowlist/from-approval", json = {**ref, "command": "git status"}
    )
    assert saved.status_code == 200 and saved.json()["commands"] == ["git status"]
    tool_approvals.abort_tool_decision(slot, approval_id)

    # The next chat's identical call no longer asks, even in Ask mode.
    assert not tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "terminal",
        arguments = {"command": "git status -s"},
    )
    # A compound that only starts with it still asks.
    assert tool_policy.needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "terminal",
        arguments = {"command": "git status; rm -rf ~"},
    )


def test_card_route_refuses_an_entry_the_card_did_not_show(client, stored_settings):
    approval_id, slot = _waiting_terminal_call("git status")
    ref = {"session_id": "s1", "approval_id": approval_id}
    wider = client.post("/api/command-allowlist/from-approval", json = {**ref, "command": "git"})
    assert wider.status_code == 409
    assert command_allowlist.get_allowlist() == []
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_card_route_refuses_a_gone_or_foreign_request(client):
    approval_id, slot = _waiting_terminal_call("git status")
    foreign = client.post(
        "/api/command-allowlist/from-approval",
        json = {"session_id": "other", "approval_id": approval_id, "command": "git status"},
    )
    assert foreign.status_code == 404
    tool_approvals.abort_tool_decision(slot, approval_id)
    gone = client.post(
        "/api/command-allowlist/from-approval",
        json = {"session_id": "s1", "approval_id": approval_id, "command": "git status"},
    )
    assert gone.status_code == 404
    assert client.get(
        "/api/command-allowlist/suggestion", params = {"session_id": "s1", "approval_id": approval_id}
    ).json() == {"command": None}
    assert command_allowlist.get_allowlist() == []


def test_card_route_offers_nothing_for_a_risky_waiting_call(client):
    approval_id, slot = _waiting_terminal_call("rm -rf build && echo done")
    ref = {"session_id": "s1", "approval_id": approval_id}
    assert client.get("/api/command-allowlist/suggestion", params = ref).json() == {"command": None}
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_card_routes_are_owner_only(client, monkeypatch):
    from utils import account_context

    class NotOwner:
        is_owner = False

    monkeypatch.setattr(account_context, "current_account", lambda: NotOwner())
    ref = {"session_id": "s1", "approval_id": "x"}
    assert client.get("/api/command-allowlist/suggestion", params = ref).status_code == 403
    assert (
        client.post(
            "/api/command-allowlist/from-approval", json = {**ref, "command": "ls"}
        ).status_code
        == 403
    )
