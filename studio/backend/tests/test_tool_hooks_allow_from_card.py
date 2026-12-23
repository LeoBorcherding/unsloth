# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The terminal approval card's "Always allow <command>": a server-built entry saved as one allow rule."""

import re

import pytest

import state.tool_hooks as hooks
from core.inference.command_allowlist import suggest_entry
from state import tool_approvals
from state.tool_policy import needs_tool_confirmation
from utils.account_context import OWNER, AccountContext, bind_account, reset_account


@pytest.fixture
def stored(monkeypatch):
    box = {"rules": []}
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: hooks.normalize_rules(box["rules"]))

    def _set(value):
        box["rules"] = hooks.normalize_rules(value)
        hooks.invalidate()
        return box["rules"]

    monkeypatch.setattr(hooks, "set_tool_hooks", _set)
    hooks.invalidate()
    yield box
    hooks.invalidate()


@pytest.fixture
def owner():
    token = bind_account(OWNER)
    yield
    reset_account(token)


def _asks(command, **kwargs):
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "terminal",
        arguments = {"command": command},
        is_high_risk = lambda *_: True,
        never_needs = lambda _name: False,
        **kwargs,
    )


@pytest.mark.parametrize(
    "command, entry",
    [
        ("git status", "git status"),
        ("git status -s", "git status"),
        ("  git   log  --oneline ", "git log"),
        ("ls", "ls"),
        ("ls -la src", "ls"),
        (
            "python ~/.unsloth/skills/report/run.py --out x.md",
            "python ~/.unsloth/skills/report/run.py",
        ),
        ("bash scripts/check.sh", "bash scripts/check.sh"),
        ("npm test", "npm test"),
        ("uv run pytest -q tests", "uv run pytest"),
        ("npm run build", "npm run build"),
        ("docker ps -a", "docker ps"),
        ("kubectl get pods", "kubectl get"),
        ("cargo test --release", "cargo test"),
    ],
)
def test_suggests_only_forms_extra_words_cannot_widen(command, entry):
    assert suggest_entry(command) == entry


@pytest.mark.parametrize(
    "command",
    [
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
        "rm harmless.txt",  # trailing words would widen it: `rm harmless.txt -rf build`
        "git fetch origin",  # `git fetch --prune` deletes refs
        "git pull origin main",
        "docker compose ps",  # `docker compose down -v` removes volumes
        "kubectl rollout history deployment/foo",  # `kubectl rollout undo`
        "make lint",  # `make clean`
        "python -c 'print(1)'",
        "python -m http.server",
        "node",
        "npm exec cowsay",
        "npx cowsay",
        "cat notes.txt",
        "pytest /tmp/x_test.py",  # runs whatever test file it is given
        "mv a b",
        "cp a b",
        "chmod 600 key",
        "kill 1234",
        "curl https://example.com",
        "sed -i s/a/b/ f",
        "pip install x",
        "git push origin main",
        "git reset --hard",
        "git checkout main",
        "git commit -m x",
        "npm install left-pad",
        "npm publish",
        "docker rm web",
        "kubectl delete pod x",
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


def test_the_slot_answers_only_while_waiting_and_only_in_its_session(owner):
    approval_id, slot = _waiting_terminal_call("git status")
    assert tool_approvals.pending_terminal_command(approval_id, "s1") == "git status"
    assert tool_approvals.pending_terminal_command(approval_id, "other") is None
    assert tool_approvals.resolve_tool_decision(approval_id, "allow", "s1")
    assert tool_approvals.pending_terminal_command(approval_id, "s1") is None
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_a_non_terminal_call_stores_no_command(owner):
    approval_id = tool_approvals.new_approval_id()
    slot = tool_approvals.begin_tool_decision("s1", approval_id)
    tool_approvals.note_host_access(approval_id, "python", {"command": "git status"})
    assert tool_approvals.pending_terminal_command(approval_id, "s1") is None
    tool_approvals.abort_tool_decision(slot, approval_id)


@pytest.fixture
def make_client(stored):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.settings as settings
    import routes.tool_hooks_card as card

    def make(account = OWNER, via_api_key = False):
        app = FastAPI()
        app.include_router(card.router)

        async def subject():
            token = bind_account(account)
            try:
                yield account.username
            finally:
                reset_account(token)

        app.dependency_overrides[card.get_current_subject] = subject
        app.dependency_overrides[settings.authenticated_via_api_key] = lambda: via_api_key
        return TestClient(app, raise_server_exceptions = False)

    return make


def test_card_saves_the_shown_entry_as_an_allow_rule(make_client, stored, owner):
    approval_id, slot = _waiting_terminal_call("git status --short")
    ref = {"session_id": "s1", "approval_id": approval_id}
    with make_client() as client:
        suggestion = client.get("/tool-hooks/suggestion", params = ref)
        assert suggestion.status_code == 200 and suggestion.json() == {"command": "git status"}
        saved = client.post("/tool-hooks/from-approval", json = {**ref, "command": "git status"})
    assert saved.status_code == 200, saved.text
    tool_approvals.abort_tool_decision(slot, approval_id)
    [rule] = stored["rules"]
    assert (rule["tool"], rule["field"], rule["pattern"], rule["action"], rule["scope"]) == (
        "terminal",
        "command",
        re.escape("git status"),
        "allow",
        "global",
    )
    assert not _asks("git status -s")
    assert _asks("git status; rm -rf ~")


def test_card_refuses_an_entry_it_did_not_show(make_client, stored, owner):
    approval_id, slot = _waiting_terminal_call("git status")
    ref = {"session_id": "s1", "approval_id": approval_id}
    with make_client() as client:
        wider = client.post("/tool-hooks/from-approval", json = {**ref, "command": "git"})
    assert wider.status_code == 409
    assert stored["rules"] == []
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_card_refuses_a_gone_or_foreign_request(make_client, stored, owner):
    approval_id, slot = _waiting_terminal_call("git status")
    with make_client() as client:
        foreign = client.post(
            "/tool-hooks/from-approval",
            json = {"session_id": "other", "approval_id": approval_id, "command": "git status"},
        )
        assert foreign.status_code == 404
        tool_approvals.abort_tool_decision(slot, approval_id)
        gone = client.post(
            "/tool-hooks/from-approval",
            json = {"session_id": "s1", "approval_id": approval_id, "command": "git status"},
        )
        assert gone.status_code == 404
        assert client.get(
            "/tool-hooks/suggestion", params = {"session_id": "s1", "approval_id": approval_id}
        ).json() == {"command": None}
    assert stored["rules"] == []


@pytest.mark.parametrize("command", ["npm test 2>&1", "git log > out.txt", "git status && whoami"])
def test_card_offers_nothing_the_saved_rule_would_not_cover(make_client, owner, command):
    approval_id, slot = _waiting_terminal_call(command)
    with make_client() as client:
        got = client.get(
            "/tool-hooks/suggestion", params = {"session_id": "s1", "approval_id": approval_id}
        )
    assert got.json() == {"command": None}
    tool_approvals.abort_tool_decision(slot, approval_id)


def test_a_dotted_entry_is_saved_literally(make_client, stored, owner):
    approval_id, slot = _waiting_terminal_call("python run.py --out x")
    ref = {"session_id": "s1", "approval_id": approval_id}
    with make_client() as client:
        saved = client.post("/tool-hooks/from-approval", json = {**ref, "command": "python run.py"})
    assert saved.status_code == 200, saved.text
    tool_approvals.abort_tool_decision(slot, approval_id)
    assert not _asks("python run.py")
    # The dot is not a wildcard in the saved rule.
    assert _asks("python runXpy")


def test_card_offers_nothing_for_a_risky_call(make_client, owner):
    approval_id, slot = _waiting_terminal_call("rm -rf build && echo done")
    with make_client() as client:
        got = client.get(
            "/tool-hooks/suggestion", params = {"session_id": "s1", "approval_id": approval_id}
        )
    assert got.json() == {"command": None}
    tool_approvals.abort_tool_decision(slot, approval_id)


@pytest.mark.parametrize(
    "account, via_api_key",
    [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
    ids = ["managed-account", "owner-api-key"],
)
def test_card_routes_are_for_the_owner_console_only(make_client, stored, account, via_api_key):
    ref = {"session_id": "s1", "approval_id": "x"}
    with make_client(account, via_api_key) as client:
        assert client.get("/tool-hooks/suggestion", params = ref).status_code == 403
        assert (
            client.post("/tool-hooks/from-approval", json = {**ref, "command": "ls"}).status_code
            == 403
        )
    assert stored["rules"] == []
