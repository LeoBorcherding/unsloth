# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Calls that once got past a tool rule, each tried through the three tool loops."""

import json
from functools import partial

import pytest

import core.inference.safetensors_agentic as agentic
import state.tool_hooks as hooks

from . import test_tool_hooks as base

rules, owner = base.rules, base.owner
MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
every_loop = pytest.mark.parametrize("loop", ["gguf", "safetensors", "provider"])


def _call_in(
    loop,
    monkeypatch,
    name,
    arguments,
    *,
    execute = None,
    on_card = None,
    model = MODEL,
):
    """One tool call through a real loop under Full access: what ran, and the tool's last event."""
    import core.inference.llama_cpp as llama_cpp
    import core.inference.studio_tool_loop as provider
    import core.inference.tools as tools

    ran = []
    real = execute or (lambda *_args, **_kwargs: "RAN")

    def run(tool, args, **kwargs):
        ran.append(args)
        return real(tool, args, **kwargs)

    def wait(*_args, **_kwargs):
        if on_card is not None:
            on_card()
        return "allow"

    for module in (llama_cpp, agentic, provider):
        monkeypatch.setattr(module, "wait_tool_decision", wait)
    monkeypatch.setattr(tools, "execute_tool", run)
    monkeypatch.setattr(provider, "execute_tool", run)
    messages = [{"role": "user", "content": "go"}]
    schema = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}]
    options = dict(
        max_tool_iterations = 1, session_id = "s", confirm_tool_calls = True, bypass_permissions = True
    )
    if loop == "gguf":
        from .test_llama_cpp_tool_loop import _done, _make_backend, _sse, _structured_tool_call

        backend = _make_backend(
            monkeypatch,
            [_structured_tool_call(name, arguments, "c1"), [_sse({"content": "ok"}), _done()]],
            [],
        )
        backend._model_identifier = model
        events = list(
            backend.generate_chat_completion_with_tools(messages = messages, tools = schema, **options)
        )
    elif loop == "safetensors":
        events = list(
            agentic.run_safetensors_tool_loop(
                single_turn = base._turns(base._tool_call(name, json.dumps(arguments)), "ok"),
                messages = messages,
                tools = schema,
                execute_tool = run,
                model = model,
                **options,
            )
        )
    else:
        from . import test_studio_tool_loop as studio

        call = {"index": 0, "id": "c1"}
        call["function"] = {"name": name, "arguments": json.dumps(arguments)}
        transport = studio.FakeTransport(
            [
                [studio._sse({"tool_calls": [call]}), studio._sse(finish = "tool_calls")],
                [studio._sse({"content": "ok"}), studio._sse(finish = "stop"), studio._DONE],
            ]
        )
        monkeypatch.setattr(studio, "ToolLoopRun", partial(studio.ToolLoopRun, model = model))
        lines = studio._run(transport, tools = schema, confirm_calls = True, bypass_permissions = True)
        events = studio._events(lines, "tool_end")
    [end] = [event for event in events if event["type"] == "tool_end"]
    return ran, end


@every_loop
def test_nothing_runs_while_the_rules_cannot_be_read(rules, owner, monkeypatch, loop):
    def broken():
        raise OSError("database is locked")

    rules([{"tool": "terminal", "pattern": "push", "action": "deny"}])
    monkeypatch.setattr(hooks, "get_tool_hooks", broken)
    ran, end = _call_in(loop, monkeypatch, "terminal", {"command": "git push"})
    assert ran == []
    assert "could not be read" in end["result"]


def test_rules_once_read_need_no_store(rules, owner, monkeypatch):
    rules([{"tool": "python", "action": "deny"}])
    assert hooks.evaluate("python", {"code": "1"}).action == "deny"
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: pytest.fail("read again"))
    assert hooks.evaluate("python", {"code": "1"}).action == "deny"
    assert hooks.evaluate("terminal", {"command": "ls"}) is None


class TestLastGuard:
    TODOS = {"todos": [{"step": "one", "status": "pending"}]}

    @every_loop
    def test_a_rule_for_this_model_saved_while_the_card_is_open_holds(
        self, rules, owner, monkeypatch, loop
    ):
        from core.inference.tools import execute_tool

        block = {"tool": "update_todos", "action": "deny", "name": "not with Qwen"}
        block.update(scope = "model", scope_value = "*qwen4*")
        rules([{"tool": "update_todos", "action": "ask"}])
        _, end = _call_in(
            loop,
            monkeypatch,
            "update_todos",
            self.TODOS,
            execute = execute_tool,
            on_card = lambda: rules([block]),
        )
        assert '"not with Qwen"' in end["result"]

    @every_loop
    def test_an_approved_ask_rule_runs(self, rules, owner, monkeypatch, loop):
        from core.inference.tools import execute_tool

        rules([{"tool": "update_todos", "action": "ask"}])
        _, end = _call_in(loop, monkeypatch, "update_todos", self.TODOS, execute = execute_tool)
        assert end["result"].startswith("Task list updated")

    def test_an_ask_rule_nobody_answered_is_refused(self, rules, owner):
        from core.inference.tools import execute_tool
        rules([{"tool": "update_todos", "action": "ask", "name": "ask me"}])
        assert '"ask me"' in execute_tool("update_todos", self.TODOS)


@pytest.mark.parametrize(
    "value, model",
    [
        (r"C:\Models\Qwen4-[35B].gguf", r"C:\Models\Qwen4-[35B].gguf"),
        ("*Qwen4-[35B]*", r"C:\Models\Qwen4-[35B].gguf"),
        ("C:/Models/Qwen4-35B.gguf", r"C:\Models\Qwen4-35B.gguf"),
        (r"C:\Models\*", "C:/Models/Qwen4-35B.gguf"),
        ("Qwen4-35B", r"C:\Models\Qwen4-35B.gguf"),
        ("Qwen4-35B.gguf", "/models/Qwen4-35B.gguf"),
        ("Qwen4-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B-GGUF"),
        ("unsloth/Qwen4-GGUF", "/hf/models--unsloth--Qwen4-GGUF/snapshots/1a2b/Qwen4-Q4.gguf"),
    ],
)
def test_a_model_rule_takes_every_name_the_model_has(rules, owner, value, model):
    rules([{"tool": "*", "action": "deny", "scope": "model", "scope_value": value}])
    assert hooks.evaluate("terminal", {}, model = model).action == "deny"
    # Read as a set, [35B] would be one of these letters.
    for other in ("unsloth/gemma-4-GGUF", "Qwen4-3", r"D:\Other\Qwen4-5.gguf"):
        assert hooks.evaluate("terminal", {}, model = other) is None


@every_loop
def test_a_rule_for_a_local_model_file_holds(rules, owner, monkeypatch, loop):
    block = {"tool": "terminal", "action": "deny", "scope": "model", "scope_value": "Qwen4-[35B]"}
    rules([block])
    command = {"command": "ls"}
    for model, runs in ((r"C:\Models\Qwen4-[35B].gguf", False), (r"C:\Models\Qwen4-3.gguf", True)):
        ran, _ = _call_in(loop, monkeypatch, "terminal", command, model = model)
        assert bool(ran) is runs


def test_a_yes_or_no_argument_reads_as_true_or_false(rules, owner):
    rules([{"tool": "mcp__*", "field": "live", "pattern": "^true$", "action": "deny"}])
    assert hooks.evaluate("mcp__s__order", {"live": True}).action == "deny"
    assert hooks.evaluate("mcp__s__order", {"live": "true"}).action == "deny"
    assert hooks.evaluate("mcp__s__order", {"live": False}) is None
    assert hooks.evaluate("mcp__s__order", {"live": 1}) is None


def test_a_yes_or_no_argument_does_not_trip_all_but_one_command(rules, owner):
    rules([{"tool": "terminal", "pattern": "^(?!git status)", "action": "deny"}])
    arguments = {"command": "git status", "background": False}
    assert hooks.evaluate("terminal", arguments) is None
    assert hooks.evaluate("terminal", {**arguments, "command": "git push"}).action == "deny"


@every_loop
def test_a_rule_on_a_yes_or_no_argument_holds(rules, owner, monkeypatch, loop):
    # use_host_gh_config hands the terminal the owner's own GitHub login.
    rules(
        [{"tool": "terminal", "field": "use_host_gh_config", "pattern": "true", "action": "deny"}]
    )
    for value in (True, False):
        arguments = {"command": "gh pr list", "use_host_gh_config": value}
        ran, _ = _call_in(loop, monkeypatch, "terminal", arguments)
        assert bool(ran) is not value


class TestReadings:
    @pytest.mark.parametrize(
        "pattern, text",
        [
            ("git push.*origin", "git push \\\n  --force \\\n  origin main"),
            ("git push.*origin", "git push \\\r\n  origin main"),
            (r"\bgit\b.*\bpush\b", "git \\\n  -C repo \\\n  push"),
            ("curl.*https://evil", "curl \\\n  https://evil.example"),
            ("secrets/prod", "secrets\\prod.env"),
            ("secrets/prod", "open('secrets\\\\prod.env')"),
            (r"secrets\\prod", "secrets/prod.env"),
        ],
    )
    def test_ask_and_block_see_through_line_breaks_and_slashes(self, rules, owner, pattern, text):
        for action in ("ask", "deny"):
            rules([{"tool": "*", "pattern": pattern, "action": action}])
            assert hooks.evaluate("terminal", {"command": text}).action == action

    @pytest.mark.parametrize(
        "pattern, inside, outside",
        [
            ("^(?!/home/me/project/)", "/home/me/project/a.py", "/home/me/.ssh/id"),
            (r"^(?!C:\\work\\)", r"C:\work\a.py", r"C:\Users\me\a.py"),
            ("^[^/]+$", "src/a.py", "setup.py"),
        ],
    )
    def test_all_but_one_folder_still_works(self, rules, owner, pattern, inside, outside):
        rules([{"tool": "edit_file", "field": "path", "pattern": pattern, "action": "deny"}])
        assert hooks.evaluate("edit_file", {"path": inside}) is None
        assert hooks.evaluate("edit_file", {"path": outside}).action == "deny"

    def test_allow_takes_the_text_as_it_is(self, rules, owner):
        rules([{"tool": "terminal", "pattern": "cat docs/.*", "action": "allow"}])
        assert hooks.evaluate("terminal", {"command": "cat docs/a.md"}).action == "allow"
        assert hooks.evaluate("terminal", {"command": "cat docs\\a.md"}) is None

    @every_loop
    def test_a_push_over_several_lines_is_blocked(self, rules, owner, monkeypatch, loop):
        rules([{"tool": "terminal", "pattern": "git push.*origin", "action": "deny"}])
        command = {"command": "git push \\\n  --force \\\n  origin main"}
        ran, _ = _call_in(loop, monkeypatch, "terminal", command)
        assert ran == []


class TestServerNames:
    # As Unsloth names it: a server gets a random id when it is added.
    TOOL = "mcp__95c5fa17ceb34015__create_pull_request"

    @pytest.fixture(autouse = True)
    def github(self, tmp_path, monkeypatch):
        from storage import mcp_servers_db

        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
        monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())
        mcp_servers_db.create_server(
            id = "95c5fa17ceb34015", display_name = "GitHub (work)", url = "https://example.com/mcp"
        )

    def test_a_rule_may_use_the_servers_own_name(self, rules, owner):
        for tool, action in (
            ("mcp__github_work__*", "deny"),
            ("python|MCP__GitHub_Work__create_*", "deny"),
            ("mcp__95c5fa17ceb34015__*", "deny"),
            ("mcp__github_work__delete_*", None),
            ("mcp__gitlab__*", None),
        ):
            rules([{"tool": tool, "action": "deny"}])
            assert getattr(hooks.evaluate(self.TOOL, {}), "action", None) == action

    def test_a_server_that_cannot_be_read_may_be_the_one_in_the_rule(
        self, rules, owner, monkeypatch
    ):
        from storage import mcp_servers_db

        def locked(_key):
            raise OSError("database is locked")

        monkeypatch.setattr(mcp_servers_db, "get_server_for_tool", locked)
        for action, holds in (("deny", True), ("ask", True), ("allow", False)):
            rules([{"tool": "mcp__github_work__*", "action": action}])
            verdict = hooks.evaluate(self.TOOL, {})
            assert verdict.action == action if holds else verdict is None

    def test_the_servers_name_is_read_once_per_check(self, rules, owner, monkeypatch):
        from storage import mcp_servers_db

        reads = []
        read = mcp_servers_db.get_server_for_tool
        monkeypatch.setattr(
            mcp_servers_db, "get_server_for_tool", lambda key: reads.append(key) or read(key)
        )
        rules([{"tool": f"mcp__server_{n}__*", "action": "deny"} for n in range(5)])
        assert hooks.evaluate(self.TOOL, {}) is None
        assert reads == ["95c5fa17ceb34015"]
        # Asked on every piece of a streamed call: it says such a rule could match and reads nothing.
        assert hooks.may_gate(self.TOOL)
        assert not hooks.may_gate("terminal")
        assert len(reads) == 1

    @every_loop
    def test_a_rule_on_a_connected_server_holds(self, rules, owner, monkeypatch, loop):
        rules([{"tool": "mcp__github_work__*", "action": "deny"}])
        ran, _ = _call_in(loop, monkeypatch, self.TOOL, {"title": "t"})
        assert ran == []


def test_a_path_used_as_a_key_is_checked(rules, owner):
    call = {"files": {"secrets/prod.env": "x"}}
    for field in ("", "files"):
        for action in ("ask", "deny"):
            rules([{"tool": "*", "field": field, "pattern": "secrets/prod", "action": action}])
            assert hooks.evaluate("mcp__s__write", call).action == action
        # Allow has to cover the key as well.
        rules([{"tool": "*", "field": field, "pattern": "x", "action": "allow"}])
        assert hooks.evaluate("mcp__s__write", call) is None
    # The name of an argument is no text of the call.
    rules([{"tool": "*", "pattern": "files", "action": "deny"}])
    assert hooks.evaluate("mcp__s__write", call) is None


@every_loop
def test_a_rule_on_a_path_used_as_a_key_holds(rules, owner, monkeypatch, loop):
    rules([{"tool": "mcp__*", "pattern": "secrets/prod", "action": "deny"}])
    for path, runs in (("secrets/prod.env", False), ("notes.txt", True)):
        ran, _ = _call_in(loop, monkeypatch, "mcp__s__write", {"files": {path: "x"}})
        assert bool(ran) is runs
