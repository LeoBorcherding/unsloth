# SPDX-License-Identifier: AGPL-3.0-only
"""Coding's tool calls follow the owner's tool rules: studio.tool-rules asks this checker per call."""

from dataclasses import replace
import asyncio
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


def test_an_approved_ask_rule_runs_in_the_terminal_check(rules, monkeypatch):
    """With studio.tool-rules live it asked before the call got here, so the check doesn't ask again."""
    from coding_sandbox_terminal import check

    rules([{"name": "Deploy", "tool": "terminal", "pattern": r"deploy", "action": "ask"}])
    monkeypatch.delenv("UNSLOTH_CODING_TOOL_RULES_LIVE", raising = False)
    for mode in ("ask", "auto"):
        # No plugin in this process (a session started before the rule): the check asks itself.
        assert check(mode, "cat config/deploy.yaml", "/work/project") == 10
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_LIVE", "1")
    for mode in ("ask", "auto"):
        assert check(mode, "cat config/deploy.yaml", "/work/project") == 0
        assert check(mode, "./deploy.sh --prod", "/work/project") == 0
    # Commands no rule names keep the mode's own policy.
    assert check("ask", "cat config/other.yaml", "/work/project") == 10
    assert check("auto", "cat config/other.yaml", "/work/project") == 0


@pytest.mark.parametrize("account", [
    OWNER, replace(OWNER, via_api_key = True), AccountContext("someone", "someone"),
])
def test_every_coding_process_gets_the_rules_checker(monkeypatch, account):
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_PYTHON", "/inherited/python")
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_CHECK", "/inherited/check")
    monkeypatch.setenv("UNSLOTH_CODING_TOOL_RULES_LIVE", "1")
    env = run_as(account, CodingRuntime)._environment()
    # Only a start that found the plugin says it is live.
    assert "UNSLOTH_CODING_TOOL_RULES_LIVE" not in env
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



def plugin_list(monkeypatch, output, returncode = 0):
    """Answers ``mimir plugin list --json`` with ``output``; returns the argv of every call."""
    from core import coding_runtime

    calls = []

    class Listing:
        def __init__(self):
            self.returncode = None

        async def communicate(self):
            self.returncode = returncode
            return json.dumps(output).encode() if not isinstance(output, bytes) else output, b""

        async def wait(self):
            self.returncode = 0
            return 0

    async def fake_exec(*argv, **_):
        calls.append(argv[1:])
        return Listing()

    monkeypatch.setattr(coding_runtime.asyncio, "create_subprocess_exec", fake_exec)
    return calls


def installed(plugin_id = "studio.tool-rules", compatible = True, frontends = ("tui", "headless"),
              lifetime = "session"):
    return {"packages": [{"id": plugin_id, "version": "0.1.0", "lifetime": lifetime,
                          "enabled_frontends": list(frontends), "compatible": compatible}], "diagnostics": []}


@pytest.fixture
def no_packages(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", raising = False)
    monkeypatch.delenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", raising = False)


@pytest.mark.parametrize(("stored", "listing", "starts"), [
    ([], {"packages": [], "diagnostics": []}, True),
    # A rule limited to a chat project never reaches Coding, and a disabled one applies nowhere.
    ([dict(RULES[0], project_id = "p1")], {"packages": [], "diagnostics": []}, True),
    ([dict(RULES[0], enabled = False)], {"packages": [], "diagnostics": []}, True),
    (RULES[:1], installed(), True),
    (RULES[:1], {"packages": [], "diagnostics": []}, False),
    (RULES[:1], installed("studio.frontend"), False),
    (RULES[:1], installed(compatible = False), False),
    (RULES[:1], installed(frontends = ("tui",)), False),
    # Runtime plugins get no per-session interception service.
    (RULES[:1], installed(lifetime = "runtime"), False),
    (RULES[:1], b"not json", False),
])
def test_a_rule_needs_the_plugin_installed(monkeypatch, rules, no_packages, stored, listing, starts):
    import asyncio
    from core import coding_runtime

    plugin_list(monkeypatch, listing)
    rules(stored)
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    if starts:
        asyncio.run(runtime._require_tool_rules({}))
    else:
        with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
            asyncio.run(runtime._require_tool_rules({}))


def test_a_failed_plugin_list_or_unreadable_store_refuses(monkeypatch, rules, no_packages):
    import asyncio
    from core import coding_runtime

    runtime = run_as(OWNER, CodingRuntime, "mimir")
    rules(RULES[:1])
    plugin_list(monkeypatch, installed(), returncode = 1)
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime._require_tool_rules({}))

    plugin_list(monkeypatch, {"packages": [], "diagnostics": []})
    monkeypatch.setattr(hooks, "get_tool_hooks", lambda: (_ for _ in ()).throw(OSError("locked")))
    hooks.invalidate()
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime._require_tool_rules({}))


def test_the_rules_package_setting_needs_no_listing(monkeypatch, rules, tmp_path):
    import asyncio

    monkeypatch.setenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", str(tmp_path))
    calls = plugin_list(monkeypatch, {"packages": [], "diagnostics": []})
    rules(RULES[:1])
    asyncio.run(run_as(OWNER, CodingRuntime, "mimir")._require_tool_rules({}))
    assert calls == []


@pytest.mark.parametrize("frontend_set", [True, False])
def test_every_start_checks_the_rules(monkeypatch, rules, tmp_path, frontend_set):
    """Also with the frontend installed by hand, when start never calls _install."""
    import asyncio
    from core import coding_runtime

    monkeypatch.delenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", raising = False)
    if frontend_set:
        frontend = tmp_path / "frontend"
        frontend.mkdir()
        (frontend / "mimir-plugin.toml").write_text('id = "studio.frontend"\n')
        monkeypatch.setenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", str(frontend))
    else:
        monkeypatch.delenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", raising = False)
    plugin_list(monkeypatch, {"packages": [], "diagnostics": []})
    rules(RULES[:1])
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
        asyncio.run(runtime.start())
    assert runtime.process is None


def test_the_rules_package_installs_with_a_hand_installed_frontend(monkeypatch, rules, tmp_path):
    import asyncio

    package = tmp_path / "rules"
    package.mkdir()
    (package / "mimir-plugin.toml").write_text('id = "studio.tool-rules"\n')
    monkeypatch.delenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", raising = False)
    monkeypatch.setenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", str(package))
    calls = plugin_list(monkeypatch, {"packages": [], "diagnostics": []})
    asyncio.run(run_as(OWNER, CodingRuntime, "mimir")._install({}))
    assert calls == [("plugin", "install", str(package))]


@pytest.mark.parametrize(("lifetime", "installs"), [(None, True), ("session", True), ("runtime", False)])
def test_the_rules_package_must_be_a_session_plugin(monkeypatch, tmp_path, lifetime, installs):
    import asyncio
    from core import coding_runtime

    package = tmp_path / "rules"
    package.mkdir()
    line = f'lifetime = "{lifetime}"\n' if lifetime else ""
    (package / "mimir-plugin.toml").write_text('id = "studio.tool-rules"\n' + line)
    monkeypatch.delenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", raising = False)
    monkeypatch.setenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", str(package))
    calls = plugin_list(monkeypatch, {"packages": [], "diagnostics": []})
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    if installs:
        asyncio.run(runtime._install({}))
        assert calls == [("plugin", "install", str(package))]
    else:
        with pytest.raises(coding_runtime.CodingRuntimeError, match = "studio.tool-rules"):
            asyncio.run(runtime._install({}))
        assert calls == []


def summary(conversation_id = "c", running = False, waiting = ()):
    return {"type": "summary", "summary": {"conversation_id": conversation_id, "running": running,
                                           "waiting": list(waiting), "children": []}}


def rules_runtime(monkeypatch, *, rules_live = False, live = True, busy_drains = 0, fails = False):
    """A CodingRuntime whose process, requests and restart are stand-ins."""
    from core.coding_runtime import CodingRuntimeError

    runtime = run_as(OWNER, CodingRuntime, "mimir")
    runtime.process = object() if live else None
    runtime._rules_live = rules_live
    runtime.restarts = 0
    runtime.sent = []
    drains = {"busy": busy_drains}

    async def start(**_):
        pass

    async def request(method, params = None, **_):
        runtime.sent.append(method)
        return {}

    async def restart():
        runtime.restarts += 1
        if drains["busy"]:
            drains["busy"] -= 1
            raise CodingRuntimeError("busy", "Whole-runtime restart refused: a hosted conversation has active work.")
        if fails:
            raise CodingRuntimeError("unavailable", "no plugin")
        runtime.process = object()
        runtime._rules_live = True

    monkeypatch.setattr(runtime, "start", start)
    monkeypatch.setattr(runtime, "_request", request)
    monkeypatch.setattr(runtime, "restart", restart)
    return runtime


def app_with(*runtimes):
    from types import SimpleNamespace

    primary, *others = runtimes
    return SimpleNamespace(state = SimpleNamespace(
        coding_runtime = primary,
        coding_account_runtimes = {(str(n), False): runtime for n, runtime in enumerate(others)}))


async def settle(*runtimes):
    for runtime in runtimes:
        task = getattr(runtime, "_rules_restart_task", None)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), 5)


def test_a_saved_rule_restarts_idle_coding_running_without_the_plugin(monkeypatch, rules):
    from core.coding_runtime import apply_tool_rules

    bare = rules_runtime(monkeypatch)
    enforced = rules_runtime(monkeypatch, rules_live = True)
    stopped = rules_runtime(monkeypatch, live = False)
    refusing = rules_runtime(monkeypatch, fails = True)
    every = (bare, enforced, stopped, refusing)
    app = app_with(*every)

    async def scenario():
        await apply_tool_rules(app)
        await settle(*every)
        assert [r.restarts for r in every] == [0, 0, 0, 0]
        rules([dict(RULES[0], project_id = "p1")])
        await apply_tool_rules(app)
        await settle(*every)
        assert bare.restarts == 0
        rules(RULES[:1])
        await apply_tool_rules(app)
        await settle(*every)

    asyncio.run(scenario())
    # The refusing runtime's restart error is its next start's message, not the save's.
    assert [r.restarts for r in every] == [1, 0, 0, 1]
    assert not any(getattr(r, "_rules_restart_pending", False) for r in every)


def test_a_session_busy_mid_turn_restarts_at_its_turn_boundary(monkeypatch, rules):
    from core import coding_runtime

    monkeypatch.setattr(coding_runtime, "RULES_RESTART_RETRY", 0.05, raising = False)
    runtime = rules_runtime(monkeypatch, busy_drains = 1)
    runtime.summaries.apply(summary(running = True))
    runtime.summaries.apply(summary("d", waiting = [{"kind": "approval", "source": {"kind": "main"}, "request_id": "r1"}]))

    async def scenario():
        rules(RULES[:1])
        await coding_runtime.apply_tool_rules(app_with(runtime))
        await asyncio.sleep(0.2)
        # Busy: no restart is tried, so nothing running is cut off.
        assert runtime.restarts == 0 and getattr(runtime, "_rules_restart_pending", False)
        for method in ("prompt", "message_child", "decide_plan", "change_goal", "answer"):
            with pytest.raises(coding_runtime.CodingRuntimeError, match = "tool rules changed"):
                await runtime.command(method, {"conversation_id": "c"})
        # Reading and stopping still work, so the person can end the turn.
        for method in ("state", "cancel", "view"):
            await runtime.command(method, {"conversation_id": "c"})
        assert runtime.sent == ["state", "cancel", "view"]

        runtime.summaries.apply(summary(running = False))
        await asyncio.sleep(0.2)
        assert runtime.restarts == 0  # the approval still waits
        runtime.summaries.apply(summary("d"))
        await settle(runtime)

    asyncio.run(scenario())
    # The first drain was refused as busy (work started between the summary and the drain); the retry restarted.
    assert runtime.restarts == 2 and runtime._rules_live
    assert not getattr(runtime, "_rules_restart_pending", False)


def test_the_save_holds_new_work_before_it_returns(monkeypatch, rules):
    from core.coding_runtime import CodingRuntimeError, hold_new_work_for_rules

    bare = rules_runtime(monkeypatch)
    enforced = rules_runtime(monkeypatch, rules_live = True)
    stopped = rules_runtime(monkeypatch, live = False)
    app = app_with(bare, enforced, stopped)
    hold_new_work_for_rules(app)
    assert not bare._rules_restart_pending  # no rule yet
    rules(RULES[:1])
    hold_new_work_for_rules(app)
    assert [r._rules_restart_pending for r in (bare, enforced, stopped)] == [True, False, False]
    with pytest.raises(CodingRuntimeError, match = "tool rules changed"):
        asyncio.run(bare.command("prompt", {"conversation_id": "c"}))


def test_removing_the_rule_while_waiting_stops_the_restart(monkeypatch, rules):
    from core import coding_runtime

    monkeypatch.setattr(coding_runtime, "RULES_RESTART_RETRY", 0.05, raising = False)
    runtime = rules_runtime(monkeypatch)
    runtime.summaries.apply(summary(running = True))

    async def scenario():
        rules(RULES[:1])
        await coding_runtime.apply_tool_rules(app_with(runtime))
        await asyncio.sleep(0.1)
        rules([])
        await settle(runtime)

    asyncio.run(scenario())
    assert runtime.restarts == 0 and not getattr(runtime, "_rules_restart_pending", False)


@pytest.mark.parametrize(("package", "stored", "listing", "live"), [
    (True, [], None, True),
    (False, [], None, False),
    (False, RULES[:1], "listed", True),
])
def test_the_runtime_records_whether_the_rules_plugin_is_live(monkeypatch, rules, tmp_path,
                                                             package, stored, listing, live):
    import asyncio

    if package:
        monkeypatch.setenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", str(tmp_path))
    else:
        monkeypatch.delenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", raising = False)
    plugin_list(monkeypatch, installed() if listing else {"packages": [], "diagnostics": []})
    rules(stored)
    runtime = run_as(OWNER, CodingRuntime, "mimir")
    asyncio.run(runtime._require_tool_rules({}))
    assert runtime._rules_live is live


@pytest.mark.parametrize("live", [True, False])
def test_start_tells_the_terminal_check_when_the_rules_plugin_is_live(monkeypatch, live):
    import asyncio
    from core import coding_runtime

    monkeypatch.delenv("UNSLOTH_MIMIR_PLUGIN_PACKAGE", raising = False)
    monkeypatch.delenv("UNSLOTH_MIMIR_TOOL_RULES_PACKAGE", raising = False)
    runtime = run_as(OWNER, CodingRuntime, "mimir")

    async def require(environment):
        runtime._rules_live = live

    spawned = []

    async def fake_exec(*argv, **kwargs):
        spawned.append(kwargs.get("env") or {})
        raise OSError("stop before Mimir runs")

    monkeypatch.setattr(runtime, "_require_tool_rules", require)
    monkeypatch.setattr(coding_runtime.asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(coding_runtime.CodingRuntimeError):
        asyncio.run(runtime.start())
    assert spawned and (spawned[0].get("UNSLOTH_CODING_TOOL_RULES_LIVE") == "1") is live
