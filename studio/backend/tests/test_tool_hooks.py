# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner tool rules: deny and ask hold under Full access, allow only lifts the prompt."""

import pytest

import core.inference.safetensors_agentic as agentic
import state.tool_hooks as hooks
from state.tool_policy import needs_tool_confirmation, tool_call_may_prompt
from utils.account_context import OWNER, AccountContext, as_api_caller, bind_account, reset_account

PUSH_UPSTREAM = {
    "name": "Ask before pushing upstream",
    "tool": "terminal",
    "field": "command",
    "pattern": r"git\s+push\b.*unslothai",
    "action": "ask",
}


@pytest.fixture
def rules(monkeypatch):
    """Rules as if saved; set them with ``rules(list)``."""
    stored = []
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: hooks.normalize_rules(stored))
    hooks.invalidate()

    def set_rules(value):
        stored[:] = value
        hooks.invalidate()

    yield set_rules
    hooks.invalidate()


@pytest.fixture
def owner():
    token = bind_account(OWNER)
    yield
    reset_account(token)


def _confirm(name, arguments, **kwargs):
    base = dict(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        is_high_risk = lambda *_: False,
        never_needs = lambda _name: False,
    )
    base.update(kwargs)
    return needs_tool_confirmation(name = name, arguments = arguments, **base)


class TestNormalize:
    def test_defaults_fill_in(self):
        [rule] = hooks.normalize_rules([{"tool": "terminal"}])
        assert rule["action"] == "ask"
        assert rule["event"] == "pre_tool_use"
        assert rule["scope"] == "global" and rule["scope_value"] == ""
        assert rule["enabled"] is True and rule["id"]

    def test_bad_regex_names_the_rule(self):
        with pytest.raises(ValueError, match = "Rule 2: pattern"):
            hooks.normalize_rules([{"tool": "*"}, {"tool": "*", "pattern": "("}])

    def test_a_scoped_rule_needs_its_value(self):
        with pytest.raises(ValueError, match = "scope value is required"):
            hooks.normalize_rules([{"scope": "model"}])

    def test_unknown_action_is_refused(self):
        with pytest.raises(ValueError, match = "action must be one of"):
            hooks.normalize_rules([{"action": "maybe"}])

    def test_duplicate_ids_are_split(self):
        rules = hooks.normalize_rules([{"id": "a"}, {"id": "a"}])
        assert rules[0]["id"] == "a" and rules[1]["id"] != "a"


class TestEvaluate:
    def test_deny_beats_ask_beats_allow(self, rules, owner):
        rules(
            [
                {"tool": "terminal", "action": "allow"},
                {"tool": "terminal", "pattern": "push", "action": "ask"},
                {"tool": "terminal", "pattern": "--force", "action": "deny", "name": "no force"},
            ]
        )
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "allow"
        assert hooks.evaluate("terminal", {"command": "git push"}).action == "ask"
        verdict = hooks.evaluate("terminal", {"command": "git push --force"})
        assert (verdict.action, verdict.rule_name) == ("deny", "no force")

    def test_tool_glob_alternation_and_case(self, rules, owner):
        rules([{"tool": "python|mcp__github__*", "action": "deny"}])
        assert hooks.evaluate("Python", {"code": "1"}).action == "deny"
        assert hooks.evaluate("mcp__github__create_pr", {}).action == "deny"
        assert hooks.evaluate("terminal", {"command": "1"}) is None

    def test_field_limits_the_match(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        assert hooks.evaluate("terminal", {"command": "git push upstream unslothai/main"})
        assert hooks.evaluate("terminal", {"command": "ls", "note": "git push unslothai"}) is None

    def test_pattern_searches_nested_strings(self, rules, owner):
        rules([{"tool": "*", "pattern": "secrets\\.env", "action": "deny"}])
        assert (
            hooks.evaluate("write_file", {"files": [{"path": "/x/SECRETS.env"}]}).action == "deny"
        )

    def test_disabled_rules_do_nothing(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "enabled": False}])
        assert hooks.evaluate("terminal", {"command": "ls"}) is None

    def test_model_scope(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "scope": "model", "scope_value": "*qwen4*"}])
        assert hooks.evaluate("terminal", {}, model = "unsloth/Qwen4-35B-A3B-GGUF").action == "deny"
        assert hooks.evaluate("terminal", {}, model = "gemma-4") is None
        assert hooks.evaluate("terminal", {}) is None

    def test_project_scope_matches_the_project_session(self, rules, owner):
        rules([{"tool": "*", "action": "deny", "scope": "project", "scope_value": "p1"}])
        assert hooks.evaluate("terminal", {}, session_id = "project-p1").action == "deny"
        assert hooks.evaluate("terminal", {}, session_id = "project-p2", thread_id = "t") is None

    @pytest.mark.parametrize(
        "account, api",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_allow_is_the_owners_console_only(self, rules, account, api):
        rules([{"tool": "*", "action": "allow"}, {"tool": "python", "action": "deny"}])
        token = bind_account(as_api_caller(account) if api else account)
        try:
            assert hooks.evaluate("terminal", {}) is None
            assert hooks.evaluate("python", {}).action == "deny"
        finally:
            reset_account(token)

    @pytest.mark.parametrize(
        "command",
        [
            "git status; rm -rf ~",
            "git status && rm -rf ~",
            "git status || rm -rf ~",
            "git status | sh",
            "echo x && git status",
            "rm -rf ~ # git status",
            "git status $(rm -rf ~)",
            "git status `rm -rf ~`",
            "git status > ~/.bashrc",
            "git status\nrm -rf ~",
            "git statusx",
        ],
    )
    def test_allow_never_carries_a_second_command(self, rules, owner, command):
        rules([{"tool": "terminal", "pattern": "git status", "action": "allow"}])
        assert hooks.evaluate("terminal", {"command": command}) is None

    def test_allow_covers_the_command_and_its_arguments(self, rules, owner):
        rules([{"tool": "terminal", "pattern": "git status", "action": "allow"}])
        for command in ("git status", "  git status  ", "git status -s --porcelain"):
            assert hooks.evaluate("terminal", {"command": command}).action == "allow"

    def test_allow_needs_every_argument_covered(self, rules, owner):
        rules([{"tool": "terminal", "pattern": "git status", "action": "allow"}])
        smuggled = {"command": "rm -rf ~", "note": "git status"}
        assert hooks.evaluate("terminal", smuggled) is None

    def test_allow_on_a_non_shell_tool_must_match_the_whole_payload(self, rules, owner):
        rules([{"tool": "python", "pattern": r"^print\b", "action": "allow"}])
        sneaky = {"code": "print (__import__('os').system('rm -rf ~'))"}
        assert hooks.evaluate("python", sneaky) is None
        rules([{"tool": "python", "pattern": r"print\(\d+\)", "action": "allow"}])
        assert hooks.evaluate("python", {"code": "print(42)"}).action == "allow"
        assert hooks.evaluate("python", {"code": "print(42); import os"}) is None

    def test_allow_never_covers_a_payload_past_the_match_limit(self, rules, owner):
        rules([{"tool": "python", "pattern": "x+", "action": "allow"}])
        assert hooks.evaluate("python", {"code": "x" * 10}).action == "allow"
        padded = {"code": "x" * hooks.MAX_SUBJECT_CHARS + "y"}
        assert hooks.evaluate("python", padded) is None

    def test_ask_and_deny_still_search_anywhere(self, rules, owner):
        rules([{"tool": "terminal", "pattern": "rm -rf", "action": "deny"}])
        assert hooks.evaluate("terminal", {"command": "git status; rm -rf ~"}).action == "deny"

    def test_ask_and_deny_hold_on_a_payload_too_big_or_deep_to_check(self, rules, owner):
        rules([{"tool": "python", "pattern": "os\\.remove", "action": "deny"}])
        hidden = {"code": "x" * hooks.MAX_SUBJECT_CHARS + "os.remove('a')"}
        assert hooks.evaluate("python", hidden).action == "deny"
        deep = "os.remove('a')"
        for _ in range(hooks._MAX_DEPTH + 2):
            deep = [deep]
        assert hooks.evaluate("python", {"code": deep}).action == "deny"

    def test_a_save_during_a_read_never_caches_the_old_rules(self, monkeypatch, owner):
        old = hooks.normalize_rules([{"tool": "terminal", "pattern": "a", "action": "deny"}])

        def read_then_save():
            hooks.invalidate()
            return old

        monkeypatch.setattr(hooks, "get_tool_hooks", read_then_save)
        hooks.invalidate()
        hooks.evaluate("terminal", {"command": "a"})
        monkeypatch.setattr(hooks, "get_tool_hooks", lambda: [])
        assert hooks.evaluate("terminal", {"command": "a"}) is None
        hooks.invalidate()

    def test_an_unreadable_store_adds_no_rule(self, monkeypatch, owner):
        def broken():
            raise OSError("database is locked")

        monkeypatch.setattr(hooks, "get_tool_hooks", broken)
        hooks.invalidate()
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        hooks.invalidate()


class TestConfirmation:
    def test_ask_holds_under_full_access(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        push = {"command": "git push origin unslothai-fix"}
        assert _confirm("terminal", push, bypass_permissions = True, permission_mode = "full")
        assert not _confirm("terminal", {"command": "git status"}, bypass_permissions = True)

    def test_deny_and_ask_hold_for_tools_that_never_ask(self, rules, owner):
        rules([{"tool": "update_todos", "action": "deny"}])
        assert _confirm("update_todos", {}, never_needs = lambda _name: True)

    def test_allow_lifts_the_ask_mode_prompt(self, rules, owner):
        assert _confirm("terminal", {"command": "ls"})
        rules([{"tool": "terminal", "pattern": "^ls\\b", "action": "allow"}])
        assert not _confirm("terminal", {"command": "ls -la"})
        assert _confirm("terminal", {"command": "rm -rf build"})

    def test_allow_does_not_lift_a_desktop_ask(self, rules, owner, monkeypatch):
        from core.inference.computer_use import policy as computer_policy

        monkeypatch.setattr(computer_policy, "needs_confirmation", lambda *_: True)
        rules([{"tool": "*", "action": "allow"}])
        assert _confirm("computer", {"action": "left_click"}, permission_mode = "auto")

    def test_no_rules_changes_nothing(self, rules, owner):
        rules([])
        assert not _confirm("terminal", {"command": "x"}, bypass_permissions = True)
        assert _confirm("terminal", {"command": "x"})

    def test_may_prompt_knows_the_rule_before_the_arguments(self, rules, owner):
        rules([dict(PUSH_UPSTREAM)])
        kwargs = dict(confirm_tool_calls = True, bypass_permissions = True, permission_mode = "full")
        assert tool_call_may_prompt(name = "terminal", **kwargs)
        assert not tool_call_may_prompt(name = "python", **kwargs)

    def test_denial_text(self, rules, owner):
        rules([dict(PUSH_UPSTREAM), {"tool": "python", "action": "deny", "name": "no python"}])
        push = {"command": "git push unslothai"}
        assert hooks.denial("terminal", push, confirm_tool_calls = True) is None
        assert "can't show an approval card" in hooks.denial(
            "terminal", push, confirm_tool_calls = False
        )
        assert '"no python"' in hooks.denial("python", {"code": "1"}, confirm_tool_calls = True)


def _tool_call(name, args_json):
    return f'<tool_call>{{"name": "{name}", "arguments": {args_json}}}</tool_call>'


def _turns(*turns):
    it = iter(turns)

    def _gen(_messages):
        try:
            yield next(it)
        except StopIteration:
            return

    return _gen


def _run_loop(
    monkeypatch,
    *,
    confirm,
    bypass,
    command = "git push upstream unslothai",
    verdict = "allow",
):
    ran = []
    waited = []

    def fake_exec(name, arguments, **_kwargs):
        ran.append((name, arguments))
        return "RAN"

    def fake_wait(
        slot,
        approval_id,
        cancel_event = None,
        timeout = None,
    ):
        waited.append(approval_id)
        return verdict

    monkeypatch.setattr(agentic, "wait_tool_decision", fake_wait)
    events = list(
        agentic.run_safetensors_tool_loop(
            single_turn = _turns(_tool_call("terminal", f'{{"command": "{command}"}}'), "done"),
            messages = [{"role": "user", "content": "push it"}],
            tools = [{"type": "function", "function": {"name": "terminal"}}],
            execute_tool = fake_exec,
            session_id = "s",
            confirm_tool_calls = confirm,
            bypass_permissions = bypass,
            model = "unsloth/Qwen4-35B-A3B-GGUF",
        )
    )
    return events, ran, waited


def test_a_stream_that_shows_cards_keeps_an_ask_rule_an_ask_under_full_access(rules, owner):
    import contextvars

    rules([dict(PUSH_UPSTREAM)])
    push = {"command": "git push unslothai"}

    def with_cards():
        hooks.set_card_channel(True)
        return hooks.denial("terminal", push, confirm_tool_calls = False)

    # Full access sends confirm_tool_calls=false; the UI stream can still answer the card.
    assert contextvars.copy_context().run(with_cards) is None
    assert hooks.denial("terminal", push, confirm_tool_calls = False) is not None


class TestToolLoop:
    def test_full_access_still_shows_the_card_for_an_ask_rule(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, waited = _run_loop(monkeypatch, confirm = True, bypass = True)
        [start] = [e for e in events if e["type"] == "tool_start"]
        assert start["awaiting_confirmation"] is True
        assert start["tool_rule"] == "Ask before pushing upstream"
        assert waited and ran == [("terminal", {"command": "git push upstream unslothai"})]

    def test_declining_the_card_stops_the_push(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True, verdict = "deny")
        assert ran == []
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "denied"

    def test_deny_never_shows_a_card_or_runs(self, rules, owner, monkeypatch):
        rules([{"tool": "terminal", "pattern": "unslothai", "action": "deny", "name": "never"}])
        events, ran, waited = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran == [] and waited == []
        [start] = [e for e in events if e["type"] == "tool_start"]
        assert start["awaiting_confirmation"] is False
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "blocked"
        assert '"never"' in end["result"]

    def test_an_ask_rule_with_no_card_to_show_is_refused(self, rules, owner, monkeypatch):
        rules([dict(PUSH_UPSTREAM)])
        events, ran, waited = _run_loop(monkeypatch, confirm = False, bypass = True)
        assert ran == [] and waited == []
        [end] = [e for e in events if e["type"] == "tool_end"]
        assert end["provenance"]["approval_outcome"] == "blocked"

    def test_a_model_scoped_rule_follows_the_loaded_model(self, rules, owner, monkeypatch):
        rules([{"tool": "terminal", "action": "deny", "scope": "model", "scope_value": "*gemma*"}])
        _, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran
        rules([{"tool": "terminal", "action": "deny", "scope": "model", "scope_value": "*qwen4*"}])
        _, ran, _ = _run_loop(monkeypatch, confirm = True, bypass = True)
        assert ran == []


def test_execute_tool_refuses_a_denied_call(rules, owner):
    from core.inference.tools import execute_tool

    rules([{"tool": "terminal", "action": "deny", "name": "no shell"}])
    result = execute_tool("terminal", {"command": "echo should-not-run"}, session_id = "s")
    assert result == hooks.DENIED_MESSAGE.format(name = "no shell")


class TestRoute:
    @pytest.fixture
    def build(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import routes.settings as settings

        state = {"rules": []}
        monkeypatch.setattr(settings, "get_tool_hooks", lambda: list(state["rules"]))

        def _set(value):
            state["rules"] = hooks.normalize_rules(value)
            return state["rules"]

        monkeypatch.setattr(settings, "set_tool_hooks", _set)

        def make(account, via_api_key = False):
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

        return make, state

    def test_owner_saves_and_reads(self, build):
        make, _ = build
        with make(OWNER) as client:
            put = client.put("/tool-hooks", json = {"rules": [PUSH_UPSTREAM]})
            assert put.status_code == 200, put.text
            [rule] = client.get("/tool-hooks").json()["rules"]
        assert rule["pattern"] == PUSH_UPSTREAM["pattern"] and rule["id"]

    def test_a_bad_pattern_is_a_400_with_the_reason(self, build):
        make, state = build
        with make(OWNER) as client:
            put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "pattern": "("}]})
        assert put.status_code == 400
        assert "Rule 1: pattern" in put.json()["detail"]
        assert state["rules"] == []

    @pytest.mark.parametrize(
        "account, via_api_key",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_only_the_owners_ui_session_may_read_or_write(self, build, account, via_api_key):
        make, state = build
        with make(account, via_api_key) as client:
            put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "action": "allow"}]})
            get = client.get("/tool-hooks")
        assert put.status_code == 403 and get.status_code == 403
        assert state["rules"] == []


class TestSkillScope:
    SKILL_ASK = {"tool": "terminal", "action": "ask", "scope": "skill", "scope_value": "Deploy"}

    def test_a_skill_rule_waits_for_the_skill_to_load(self, rules, owner):
        rules([dict(self.SKILL_ASK)])
        hooks.begin_request(False)
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        hooks.note_skill_loaded("deploy")
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "ask"

    def test_a_skill_read_in_an_earlier_turn_still_counts(self, rules, owner):
        rules([dict(self.SKILL_ASK)])
        history = [
            {"role": "user", "content": "ship it"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "read_skill", "arguments": '{"name": "deploy"}'}}
                ],
            },
        ]
        hooks.begin_request(False, history)
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "ask"
        hooks.begin_request(False, [])
        assert hooks.evaluate("terminal", {"command": "ls"}) is None

    def test_history_alone_never_turns_on_a_skill_allow(self, rules, owner):
        allow = dict(self.SKILL_ASK, action = "allow", pattern = "ls")
        rules([allow])
        history = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "read_skill", "arguments": '{"name": "deploy"}'}}
                ],
            },
            {"role": "tool", "content": "Error: approval was denied"},
        ]
        hooks.begin_request(False, history)
        assert hooks.evaluate("terminal", {"command": "ls"}) is None
        hooks.note_skill_loaded("deploy")
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "allow"

    def test_read_skill_marks_the_skill_loaded(self, rules, owner, monkeypatch):
        import core.inference.skills as skills
        from core.inference.tools import execute_tool

        monkeypatch.setattr(skills, "read_skill_resource", lambda *a, **k: "# Deploy\nsteps")
        rules([dict(self.SKILL_ASK)])
        hooks.begin_request(False)
        execute_tool("read_skill", {"name": "deploy"}, session_id = "s")
        assert hooks.evaluate("terminal", {"command": "ls"}).action == "ask"

    def test_a_skill_rule_needs_its_skill_name(self):
        with pytest.raises(ValueError, match = "scope value"):
            hooks.normalize_rules([{"tool": "*", "scope": "skill"}])


class TestAddRule:
    @pytest.fixture
    def store(self, monkeypatch):
        state = {"rules": []}
        monkeypatch.setattr(hooks, "get_tool_hooks", lambda: list(state["rules"]))

        def _set(value):
            state["rules"] = hooks.normalize_rules(value)
            return state["rules"]

        monkeypatch.setattr(hooks, "set_tool_hooks", _set)
        return state

    def test_adds_once(self, store):
        rule = {"tool": "terminal", "pattern": "git status", "action": "allow"}
        hooks.add_rule(rule)
        hooks.add_rule(dict(rule, name = "again"))
        assert len(store["rules"]) == 1

    def test_turns_a_disabled_copy_back_on(self, store):
        rule = {"tool": "terminal", "pattern": "git status", "action": "allow"}
        store["rules"] = hooks.normalize_rules([dict(rule, enabled = False)])
        hooks.add_rule(rule)
        assert [r["enabled"] for r in store["rules"]] == [True]

    def test_keeps_the_cap(self, store):
        store["rules"] = hooks.normalize_rules(
            [{"tool": f"t{i}", "action": "deny"} for i in range(hooks.MAX_RULES)]
        )
        with pytest.raises(ValueError, match = "At most"):
            hooks.add_rule({"tool": "terminal", "action": "allow"})


def test_no_tool_can_write_tool_rules():
    """Only the owner's settings route writes rules: nothing a model can call reaches the store."""
    import pathlib

    backend = pathlib.Path(hooks.__file__).resolve().parents[1]
    writers = {"set_tool_hooks", "add_rule", "TOOL_HOOKS_SETTING_KEY"}
    allowed = {
        backend / "state" / "tool_hooks.py",
        backend / "routes" / "settings.py",
        # The approval card's owner-console route: saves only the server-built rule for a waiting call.
        backend / "routes" / "tool_hooks_card.py",
    }
    offenders = []
    for path in backend.rglob("*.py"):
        if "tests" in path.parts or path in allowed or "node_modules" in path.parts:
            continue
        text = path.read_text(encoding = "utf-8", errors = "ignore")
        if "tool_hooks" in text and any(name in text for name in writers):
            offenders.append(str(path.relative_to(backend)))
    assert offenders == []


def test_the_rules_route_refuses_a_call_without_the_owners_session():
    """A fetch tool hitting the local server carries no session, so it can't read or change rules."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.settings as settings

    app = FastAPI()
    app.include_router(settings.router)
    with TestClient(app, raise_server_exceptions = False) as client:
        put = client.put("/tool-hooks", json = {"rules": [{"tool": "*", "action": "allow"}]})
        get = client.get("/tool-hooks")
    assert put.status_code in (401, 403) and get.status_code in (401, 403)


# The example rules run live against Qwen3-4B and gemma-4-E2B in Unsloth Studio for #25229.
EXAMPLE_RULES = [
    {"name": "Never rm -rf", "tool": "terminal", "pattern": r"rm\s+-rf", "action": "deny"},
    {"name": "Ask before git push", "tool": "terminal", "pattern": r"git\s+push", "action": "ask"},
    {
        "name": "Read-only git",
        "tool": "terminal",
        "pattern": r"^git (status|log|diff)\b",
        "action": "allow",
    },
    {
        "name": "No os.remove",
        "tool": "python",
        "field": "code",
        "pattern": r"os\.remove",
        "action": "deny",
    },
    {
        "name": "Blocked skill",
        "tool": "read_skill",
        "field": "name",
        "pattern": "^release-notes$",
        "action": "deny",
    },
    {
        "name": "ls on Qwen",
        "tool": "terminal",
        "pattern": r"^ls\b",
        "action": "ask",
        "scope": "model",
        "scope_value": "*qwen*",
    },
    {
        "name": "Disabled",
        "tool": "terminal",
        "pattern": r"^pwd\b",
        "action": "deny",
        "enabled": False,
    },
    {"name": "Allow date", "tool": "terminal", "pattern": r"^date\b", "action": "allow"},
    {"name": "Block date", "tool": "terminal", "pattern": r"\bdate\b", "action": "deny"},
]


@pytest.mark.parametrize(
    "tool, arguments, model, expected",
    [
        ("terminal", {"command": "rm -rf /tmp/x"}, None, "deny"),
        ("terminal", {"command": "git push origin main"}, None, "ask"),
        ("terminal", {"command": "git status"}, None, "allow"),
        ("terminal", {"command": "git status; rm x"}, None, None),
        ("python", {"code": "import os; os.remove('x')"}, None, "deny"),
        ("read_skill", {"name": "release-notes"}, None, "deny"),
        ("terminal", {"command": "ls"}, "unsloth/Qwen3-4B-Instruct-2507-GGUF", "ask"),
        ("terminal", {"command": "ls"}, "unsloth/gemma-4-E2B-it-GGUF", None),
        ("terminal", {"command": "pwd"}, None, None),
        ("terminal", {"command": "date"}, None, "deny"),
    ],
)
def test_the_example_rules(rules, owner, tool, arguments, model, expected):
    rules([dict(rule) for rule in EXAMPLE_RULES])
    verdict = hooks.evaluate(tool, arguments, model = model)
    assert (verdict.action if verdict else None) == expected


def test_the_anthropic_route_seeds_the_rules_request():
    import inspect

    from routes import inference
    assert "begin_tool_hook_request(" in inspect.getsource(inference.anthropic_messages)
