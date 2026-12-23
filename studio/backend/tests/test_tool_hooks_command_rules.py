# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Terminal allow rules matched per shell segment, skill-scoped rules, and the card's "Always allow <command>"."""

import pytest

import state.tool_hooks as hooks
from core.inference import command_allowlist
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


def _allow(entry, **extra):
    return {"tool": "terminal", "match": "command", "pattern": entry, "action": "allow", **extra}


class TestCommandRules:
    def test_normalize_fills_the_field_and_cleans_the_entry(self):
        [rule] = hooks.normalize_rules([_allow("  git   status ")])
        assert rule["match"] == "command" and rule["pattern"] == "git status"
        assert rule["field"] == "command"

    def test_a_regex_rule_reads_back_as_regex(self):
        [rule] = hooks.normalize_rules([{"tool": "terminal", "pattern": "git"}])
        assert rule["match"] == "regex"

    @pytest.mark.parametrize(
        "rule, message",
        [
            ({"match": "command", "pattern": "git status", "action": "ask"}, "for allow rules"),
            (_allow("git status; rm"), "one command"),
            (_allow(""), "needs the command"),
            (_allow("echo $(id)"), "can never match"),
            ({"match": "glob", "action": "allow"}, "match must be one of"),
        ],
    )
    def test_bad_command_rules_are_refused(self, rule, message):
        with pytest.raises(ValueError, match = message):
            hooks.normalize_rules([rule])

    def test_every_segment_must_be_allowed(self, stored, owner):
        stored["rules"] = [_allow("git status")]
        assert not _asks("git status -s")
        for command in (
            "git status; rm -rf ~",
            "echo x && git status",
            "rm -rf ~ # git status",
            "git status | sh",
            'git status "$(rm -rf ~)"',
            "GIT_PAGER=sh git status",
            "git statusx",
        ):
            assert _asks(command), command

    def test_rules_combine_across_segments(self, stored, owner):
        stored["rules"] = [_allow("git status"), _allow("npm test")]
        assert not _asks("git status && npm test 2>&1")
        assert _asks("git status && npm publish")

    def test_ask_and_deny_still_win(self, stored, owner):
        stored["rules"] = [
            _allow("git"),
            {"tool": "terminal", "pattern": r"git\s+push", "action": "ask"},
        ]
        assert not _asks("git status")
        assert _asks("git push origin main")

    def test_allow_is_for_the_owner_console_only(self, stored):
        stored["rules"] = [_allow("git status")]
        token = bind_account(AccountContext("a" * 32, "alice"))
        try:
            assert _asks("git status")
        finally:
            reset_account(token)

    def test_another_tool_is_not_covered(self, stored, owner):
        stored["rules"] = [_allow("git status")]
        assert needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "ask",
            name = "python",
            arguments = {"command": "git status"},
            is_high_risk = lambda *_: True,
            never_needs = lambda _name: False,
        )


class TestSkillScope:
    def test_needs_its_value(self):
        with pytest.raises(ValueError, match = "scope value is required"):
            hooks.normalize_rules([_allow("ls", scope = "skill")])

    def test_matches_only_where_the_skill_loaded(self, stored, owner):
        stored["rules"] = [_allow("python run.py", scope = "skill", scope_value = "Report")]
        assert _asks("python run.py", thread_id = "t-skill-1")
        hooks.note_skill_loaded("report", session_id = "project-9", thread_id = "t-skill-1")
        assert not _asks("python run.py", session_id = "project-9", thread_id = "t-skill-1")
        # Another chat in the same project hasn't loaded it.
        assert _asks("python run.py", session_id = "project-9", thread_id = "t-skill-2")

    def test_a_lone_chat_without_a_thread_is_keyed_by_session(self, stored, owner):
        stored["rules"] = [_allow("make lint", scope = "skill", scope_value = "lint")]
        hooks.note_skill_loaded("lint", session_id = "lone-chat")
        assert not _asks("make lint", session_id = "lone-chat")
        assert _asks("make lint", session_id = "other-chat")

    def test_the_record_is_bounded(self):
        for index in range(hooks._MAX_SKILL_CONVERSATIONS + 5):
            hooks.note_skill_loaded("x", thread_id = f"bound-{index}")
        assert len(hooks._loaded_skills) <= hooks._MAX_SKILL_CONVERSATIONS
        assert not hooks._skill_loaded("x", None, "bound-0")

    def test_reading_skill_md_records_the_skill(self, monkeypatch):
        from core.inference import skills, tools

        monkeypatch.setattr(skills, "read_skill_resource", lambda *a, **k: "body")
        monkeypatch.setattr(tools, "_fit_result_to_room", lambda value, *a, **k: value)
        tools.execute_tool(
            "read_skill", {"name": "deploy"}, session_id = "s-read", thread_id = "t-read"
        )
        assert hooks._skill_loaded("deploy", None, "t-read")
        tools.execute_tool(
            "read_skill",
            {"name": "other", "resource": "notes.md"},
            session_id = "s-read",
            thread_id = "t-read",
        )
        assert not hooks._skill_loaded("other", None, "t-read")


def test_add_rule_skips_a_duplicate(stored):
    hooks.add_rule(_allow("git status"))
    rules = hooks.add_rule(_allow("Git  Status"))
    assert len(rules) == 1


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
    assert command_allowlist.command_is_allowed(command, [entry])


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

    def make(account = OWNER, via_api_key = False):
        app = FastAPI()
        app.include_router(settings.router)

        async def subject():
            token = bind_account(account)
            try:
                yield account.username
            finally:
                reset_account(token)

        app.dependency_overrides[settings.get_current_subject] = subject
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
    assert (rule["tool"], rule["match"], rule["pattern"], rule["action"], rule["scope"]) == (
        "terminal",
        "command",
        "git status",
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
