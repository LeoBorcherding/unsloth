# SPDX-License-Identifier: AGPL-3.0-only
"""Coding's tool calls follow the owner's tool rules: studio.tool-rules asks this checker per call."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from core.coding_runtime import CodingRuntime
import state.tool_hooks as hooks
from utils.account_context import AccountContext, OWNER, run_as

CHECKER = Path(__file__).parents[1] / "coding_tool_rules.py"

RULES = [
    {"name": "No recursive deletes", "tool": "terminal", "field": "command",
     "pattern": r"\brm\s+-rf\b", "action": "deny"},
    {"name": "Ask before shell startup files", "tool": "terminal", "field": "command",
     "pattern": r"\.bashrc\b", "action": "ask"},
    {"name": "Ask before editing notes", "tool": "write_file|edit_file", "field": "path",
     "pattern": r"notes\.txt$", "action": "ask"},
]


@pytest.fixture
def stored_rules():
    hooks.set_tool_hooks(RULES)
    yield
    hooks.set_tool_hooks([])


@pytest.fixture
def rules(monkeypatch):
    stored = []
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: hooks.normalize_rules(stored))
    hooks.invalidate()

    def set_rules(value):
        stored[:] = value
        hooks.invalidate()

    yield set_rules
    hooks.invalidate()


def run_checker(request: str) -> tuple[int, str]:
    done = subprocess.run(
        [sys.executable, "-I", str(CHECKER)], input = request, capture_output = True,
        text = True, timeout = 120,
    )
    return done.returncode, done.stderr.strip()


@pytest.mark.parametrize(("tool", "arguments", "code", "reason"), [
    ("shell", {"command": "rm -rf build"}, 20, 'blocked by the tool rule "No recursive deletes"'),
    ("shell", {"command": "echo $(rm -rf ~)"}, 20, "No recursive deletes"),
    ("shell", {"command": "git status; rm -rf ~"}, 20, "No recursive deletes"),
    ("shell", {"action": "run", "command": "rm -rf build"}, 20, "No recursive deletes"),
    ("shell", {"action": None, "command": "rm -rf build"}, 20, "No recursive deletes"),
    ("shell", {"command": "echo 'alias ls=rm' > ~/.bashrc"}, 10,
     'The tool rule "Ask before shell startup files" asks'),
    ("write_file", {"path": "docs/notes.txt", "content": "x"}, 10, "Ask before editing notes"),
    ("edit_file", {"path": "notes.txt", "old_string": "a", "new_string": "b"}, 10,
     "Ask before editing notes"),
    ("shell", {"command": "git status"}, 0, ""),
    ("shell", {"command": "ls -1"}, 0, ""),
    ("write_file", {"path": "main.py", "content": "x"}, 0, ""),
    # Inspecting or stopping a retained shell runs no command.
    ("shell", {"action": "inspect", "session_id": "rm -rf"}, 0, ""),
])
def test_the_checker_reads_the_stored_rules(stored_rules, tool, arguments, code, reason):
    status, stderr = run_checker(json.dumps({"tool": tool, "input": arguments}))
    assert status == code, stderr
    assert reason in stderr


@pytest.mark.parametrize("request_text", ["not json", "{}", '{"tool": "", "input": {}}',
                                          '{"tool": "shell", "input": {}, "extra": 1}'])
def test_a_request_the_checker_cannot_read_is_refused(request_text):
    status, stderr = run_checker(request_text)
    assert status == 125
    assert stderr == "Studio could not check this tool call against its tool rules, so it did not run."


def test_a_deny_rule_refuses_in_the_terminal_check_instead_of_asking(rules):
    from coding_sandbox_terminal import check

    rules([RULES[0]])
    for mode in ("ask", "auto"):
        with pytest.raises(ValueError, match = 'tool rule "No recursive deletes"'):
            check(mode, "rm -rf build", "/work/project")


def test_an_ask_rule_asks_before_the_read_only_shortcut(rules):
    from coding_sandbox_terminal import check

    rules([{"name": "Deploy config", "tool": "terminal", "pattern": r"deploy\.yaml", "action": "ask"}])
    assert check("auto", "cat config/deploy.yaml", "/work/project") == 10
    assert check("auto", "cat config/other.yaml", "/work/project") == 0


@pytest.mark.parametrize("account", [
    OWNER, replace(OWNER, via_api_key = True), AccountContext("someone", "someone"),
])
def test_every_coding_process_gets_the_rules_checker(monkeypatch, account):
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_PYTHON", "/inherited/python")
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_CHECK", "/inherited/check")
    env = run_as(account, CodingRuntime)._environment()
    assert env["UNSLOTH_CODING_TOOL_RULES_PYTHON"] == sys.executable
    assert Path(env["UNSLOTH_CODING_TOOL_RULES_CHECK"]).samefile(CHECKER)


def test_the_tool_rules_package_installs_after_the_frontend(monkeypatch, tmp_path):
    import asyncio
    from core import coding_runtime

    frontend, rules_package = tmp_path / "frontend", tmp_path / "rules"
    for path, plugin_id in [(frontend, "studio.frontend"), (rules_package, "studio.tool-rules")]:
        path.mkdir()
        (path / "mimir-plugin.toml").write_text(f'id = "{plugin_id}"\n')
    monkeypatch.setenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", str(frontend))
    monkeypatch.setenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", str(rules_package))
    installed = []

    class Installer:
        returncode = 0

        async def wait(self):
            return 0

    async def fake_exec(*argv, **_):
        installed.append(argv[3])
        return Installer()

    monkeypatch.setattr(coding_runtime.asyncio, "create_subprocess_exec", fake_exec)
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    asyncio.run(runtime._install({}))
    assert installed == [str(frontend), str(rules_package)]

    (rules_package / "mimir-plugin.toml").write_text('id = "someone.else"\n')
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime._install({}))


def test_coding_refuses_to_start_without_the_plugin_when_a_rule_is_set(monkeypatch, tmp_path, rules):
    import asyncio
    from core import coding_runtime

    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "mimir-plugin.toml").write_text('id = "studio.frontend"\n')
    monkeypatch.setenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", str(frontend))
    monkeypatch.delenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", raising = False)

    class Installer:
        returncode = 0

        async def wait(self):
            return 0

    async def fake_exec(*argv, **_):
        return Installer()

    monkeypatch.setattr(coding_runtime.asyncio, "create_subprocess_exec", fake_exec)
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    asyncio.run(runtime._install({}))

    # A rule limited to a chat project never reaches Coding, so it doesn't block the start.
    rules([dict(RULES[0], project_id = "p1")])
    asyncio.run(runtime._install({}))

    rules(RULES[:1])
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime._install({}))

    rules([dict(RULES[0], enabled = False)])
    asyncio.run(runtime._install({}))

    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: (_ for _ in ()).throw(OSError("locked")))
    hooks.invalidate()
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime._install({}))
