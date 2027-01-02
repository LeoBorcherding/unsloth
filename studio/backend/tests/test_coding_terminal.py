# SPDX-License-Identifier: AGPL-3.0-only
"""Studio's answer to the terminal plugin, and where Studio finds the agent."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
import sys
import time
from types import SimpleNamespace

import httpx
import pytest

from core import coding_install, coding_terminal
from utils.account_context import AccountContext, OWNER, run_as
from .test_coding import coding_app  # Reuse the isolated authenticated app fixture.


@pytest.fixture
def owner_only(monkeypatch):
    monkeypatch.setattr(coding_terminal, "installation_has_managed_accounts", lambda: False)


@pytest.mark.parametrize(
    ("mode", "command", "sandboxed", "asks"),
    [
        ("ask", "ls -1", True, True),
        ("auto", "ls -1", True, False),
        ("auto", "rm -rf testing-only", True, True),
        ("off", "rm -rf testing-only", True, False),
        ("full", "rm -rf testing-only", True, False),
        # As in Chat, Run automatically still asks about a risky command that no sandbox contains.
        ("off", "ls -1", False, False),
        ("off", "rm -rf testing-only", False, True),
        ("full", "rm -rf testing-only", False, False),
    ],
)
def test_decisions_use_studio_terminal_policy(mode, command, sandboxed, asks):
    decision = coding_terminal.asks(
        mode, command, "/work/project", sandboxed = sandboxed, powershell = False
    )
    assert decision is asks


def test_powershell_commands_are_judged_as_powershell():
    for powershell in (True, False):
        assert (
            coding_terminal.asks(
                "auto",
                "Remove-Item -Recurse old",
                "/work/project",
                sandboxed = not powershell,
                powershell = powershell,
            )
            is powershell
        )


def test_absolute_paths_are_judged_against_the_checkout(owner_only, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for path, expected in ((checkout / "file", "run"), (tmp_path / "outside", "ask")):
        answer = run_as(OWNER, coding_terminal.decide, "auto", f'cat "{path}"', str(checkout))
        assert answer == {
            "decision": expected,
            "reason": None,
            "sandbox": coding_terminal.SANDBOXED,
            "outside": [f"--hidden={path}"]
            if coding_terminal.SANDBOXED and expected == "ask"
            else [],
        }


@pytest.mark.skipif(sys.platform == "win32", reason = "the sandbox is Linux's")
def test_an_approval_opens_the_outside_paths_the_command_names(monkeypatch, owner_only, tmp_path):
    from core.inference import tools

    monkeypatch.setattr(coding_terminal, "SANDBOXED", True)
    monkeypatch.setattr(coding_terminal, "_containable", lambda path: path)
    monkeypatch.setattr("storage.studio_db.is_denied_system_path", lambda _: False)
    base = tmp_path.resolve()
    project, shared, keys = base / "project", base / "shared", base / "keys"
    for folder in (project, shared, keys / ".ssh"):
        folder.mkdir(parents = True)
    (shared / "a.csv").write_text("1")
    (project / "link").symlink_to(shared)

    def outside(command, mode = "ask"):
        found = run_as(OWNER, coding_terminal.decide, mode, command, str(project))["outside"]
        # These hold only for a shell that is still in the project folder.
        assert (f"--from={project}" in found) is (
            found != [] and ("../" in command or "link/" in command)
        )
        return [path for path in found if path != f"--from={project}"]

    assert outside("cat a.py") == []
    assert outside(f"cat a.py {shared / 'a.csv'}") == [f"--read={shared / 'a.csv'}"]
    assert outside("cat ../shared/a.csv") == [f"--read={shared / 'a.csv'}"]
    assert outside("ls ../shared") == [f"--read={shared}"]
    assert outside("cat link/a.csv") == [f"--read={shared / 'a.csv'}"]
    assert outside("rm ../shared/a.csv") == [f"--read={shared / 'a.csv'}"]
    assert outside("cat /etc/hosts") == []
    (project / ".venv" / "bin").mkdir(parents = True)
    (project / ".venv" / "bin" / "python").symlink_to(shared / "a.csv")
    assert outside(".venv/bin/python a.py") == [], "its link leads out, as in every environment"
    assert outside("cat ../missing") == [f"--hidden={base / 'missing'}"]
    assert outside("ls ../keys") == [f"--hidden={keys}"], "a folder that holds credentials"
    assert outside("ls /") == ["--hidden=/"]
    # Without a question nobody approved anything, except in Plan mode, where Mimir itself asks.
    assert outside("cat ../shared/a.csv", "off") == ["--unasked", f"--read={shared / 'a.csv'}"]
    assert outside("cat a.py", "off") == []
    many = [str(shared / f"{number}.csv") for number in range(33)]
    assert outside("cat " + " ".join(many[1:])) == [f"--hidden={path}" for path in many[1:]]
    assert outside("cat " + " ".join(many)) == [
        "--more",
        *(f"--hidden={path}" for path in many[:32]),
    ]
    written = outside("cp a.py ../shared/a.py")
    assert written == [f"--write={tools._vetted_host_grant(str(shared / 'a.py'), True)}"]
    # The command uses its own spelling, so the launcher has to know that one too.
    (base / "alias").symlink_to(shared)
    opened = [f"--read={shared / 'a.csv'}", f"--link={base / 'alias' / 'a.csv'}"]
    assert outside("cat ../alias/a.csv") == opened
    monkeypatch.setenv("HOME", str(base))
    assert outside("cat ~/shared/a.csv") == [f"--home={base}", f"--read={shared / 'a.csv'}"]
    assert outside("cat ~/missing") == [f"--hidden={base / 'missing'}"]
    # The person's own link may lead out of their home folder.
    person = base / "person"
    person.mkdir()
    (person / "data").symlink_to(shared)
    monkeypatch.setenv("HOME", str(person))
    linked = [f"--read={shared / 'a.csv'}", f"--link={person / 'data' / 'a.csv'}"]
    assert outside("cat ~/data/a.csv") == [f"--home={person}", *linked]


@pytest.mark.skipif(sys.platform == "win32", reason = "a path with a drive")
@pytest.mark.parametrize("sandboxed", [False, True], ids = ["macOS", "Linux"])
def test_a_program_installed_elsewhere_is_not_a_change_outside_the_project(
    monkeypatch, owner_only, tmp_path, sandboxed
):
    monkeypatch.setattr(coding_terminal, "SANDBOXED", sandboxed)
    monkeypatch.setattr(coding_terminal, "_containable", lambda path: path)
    monkeypatch.setattr("storage.studio_db.is_denied_system_path", lambda _: False)
    base = tmp_path.resolve()
    (base / "project").mkdir()
    tool = base / "brew" / "bin" / "python3"
    tool.parent.mkdir(parents = True)
    tool.write_text("")
    command, project = f"{tool} a.py", str(base / "project")
    assert coding_terminal.command_policy.classify(command, project)["outside_project"] is False
    decided = run_as(OWNER, coding_terminal.decide, "ask", command, project)
    assert decided["decision"] == "ask"
    assert decided["outside"] == ([f"--read={tool}"] if sandboxed else [])


def test_only_folders_the_sandbox_can_contain_use_it(monkeypatch, owner_only, tmp_path):
    from pathlib import Path

    from core.inference import os_sandbox
    from core.rag import folder_paths
    from utils import paths

    home = tmp_path / "home"
    studio, project = home / ".unsloth" / "studio", home / "project"
    chat = studio / "coding" / "chats" / "chat-1"
    for folder in (project, chat):
        folder.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(paths, "studio_root", lambda: studio)
    monkeypatch.setattr(os_sandbox, "studio_state_roots", lambda: (str(studio.resolve()),))
    monkeypatch.setattr("hub.storage.scan_folders.is_denied_system_path", lambda _: False)
    monkeypatch.setattr(folder_paths, "rag_uploads_root", lambda: studio / "uploads")
    monkeypatch.setattr(coding_terminal, "SANDBOXED", True)
    monkeypatch.setattr(coding_terminal, "require_sandbox", lambda: None)

    def decide(
        command,
        folder,
        mode = "off",
    ):
        answer = run_as(OWNER, coding_terminal.decide, mode, command, str(folder))
        return answer["decision"], answer["sandbox"]

    for folder in (project, chat):
        assert decide("rm -rf old", folder) == ("run", True)
    for command in ("ls", "pwd"):
        assert decide(command, home, "ask") == ("ask", False)
        for mode in ("auto", "off"):
            assert decide(command, home, mode) == ("run", False)
    for command in ("ls -l private", "pwd > log", "ls && pwd", "python3 t.py", "rm -rf old"):
        for mode in ("ask", "auto", "off"):
            assert decide(command, home, mode) == ("ask", False)
        assert decide(command, home, "full") == ("run", False)
    # Also a command always allowed there before, which could follow a link out of the folder.
    allowed = {str(folder.resolve()): ["cat"] for folder in (home, project)}
    monkeypatch.setattr(coding_terminal.command_policy, "allowlists", lambda: allowed)
    assert decide("cat notes.txt", project, "ask") == ("run", True)
    for mode in ("ask", "auto", "off"):
        assert decide("cat notes.txt", home, mode) == ("ask", False)
    assert coding_terminal.contains(str(project)) and not coding_terminal.contains(str(home))
    for folder in (studio, studio / "coding", chat.parent):
        assert decide("ls", folder)[0] == "refuse"


def test_a_computer_that_cannot_start_the_sandbox_says_how_to_fix_it(
    monkeypatch, owner_only, tmp_path
):
    from core.inference import os_sandbox

    monkeypatch.setattr(coding_terminal, "SANDBOXED", True)
    monkeypatch.setattr(coding_terminal, "_containable", lambda path: path)
    fix = f"Install bubblewrap. {os_sandbox._FALLBACK_NOTE}"
    broken = os_sandbox.SandboxCapability("none", False, "probe failed", remediation = fix)
    undecided = replace(broken, protection_state = "undecided")
    working = os_sandbox.SandboxCapability("bubblewrap", True, "ok")

    checks = []

    def decide(
        mode,
        then,
        first = broken,
    ):
        # The first answer is the remembered one, the second a fresh check.
        def snapshot(*, force = False, **_):
            checks.append(force)
            return then if force else first

        monkeypatch.setattr(os_sandbox, "capability_snapshot", snapshot)
        return run_as(OWNER, coding_terminal.decide, mode, "ls", str(tmp_path))

    for mode in ("ask", "auto", "off"):
        monkeypatch.setattr(coding_terminal, "_refusal", None)
        answer = decide(mode, broken)
        assert answer["decision"] == "refuse"
        assert answer["reason"] == (
            "Commands run in Studio's sandbox, which this computer cannot start. Install "
            "bubblewrap. Until then, commands run only in Build mode with Full access, without a sandbox."
        )
    # A failing check can be slow, so the next commands don't each repeat it.
    checks.clear()
    assert decide("off", working)["decision"] == "refuse" and not checks
    assert decide("full", broken)["decision"] == "run"
    monkeypatch.setattr(coding_terminal, "_RECHECK_SECONDS", 0.0)
    monkeypatch.setattr(coding_terminal, "_refusal", None)
    assert decide("off", working, undecided)["decision"] == "refuse"
    assert checks == [False], "an undecided check just ran, so it isn't repeated at once"
    assert decide("off", working)["decision"] == "run", "fixed since"


def test_commands_asked_about_at_once_share_one_sandbox_check(monkeypatch):
    from core.inference import os_sandbox

    checks = []

    def snapshot(**_):
        checks.append(None)
        time.sleep(0.2)
        return os_sandbox.SandboxCapability("none", False, "slow", protection_state = "undecided")

    def refused(_):
        with pytest.raises(ValueError, match = "cannot start"):
            coding_terminal.require_sandbox()

    monkeypatch.setattr(os_sandbox, "capability_snapshot", snapshot)
    monkeypatch.setattr(coding_terminal, "_refusal", None)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(refused, range(4)))
    assert len(checks) == 1


@pytest.fixture
def sandboxed_project(monkeypatch, owner_only, tmp_path):
    monkeypatch.setattr(coding_terminal, "SANDBOXED", True)
    monkeypatch.setattr(coding_terminal, "_containable", lambda path: path)
    monkeypatch.setattr(coding_terminal, "require_sandbox", lambda: None)
    project = tmp_path / "project"
    project.mkdir()
    return project


def _decision(mode, command, project):
    answer = run_as(OWNER, coding_terminal.decide, mode, command, str(project))
    assert answer["sandbox"] is True
    return answer["decision"]


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX links and pipes")
@pytest.mark.parametrize("hazard", ["hard link", "pipe"])
def test_a_project_with_a_way_out_of_the_sandbox_asks(sandboxed_project, tmp_path, hazard):
    if hazard == "hard link":
        (tmp_path / "outside").write_text("kept")
        os.link(tmp_path / "outside", sandboxed_project / "linked")
    else:
        os.mkfifo(sandboxed_project / "pipe")
    for mode in ("ask", "auto", "off"):
        assert _decision(mode, "npm test", sandboxed_project) == "ask"
    for mode in ("auto", "off"):
        assert (
            _decision(mode, "ls -1", sandboxed_project) == "run"
        ), "reading changes nothing outside"
    assert _decision("full", "npm test", sandboxed_project) == "run"


def test_a_project_too_large_to_check_asks_about_risky_commands(monkeypatch, sandboxed_project):
    from core.inference import os_sandbox

    for index in range(8):
        (sandboxed_project / f"f{index}").write_text("")
    assert _decision("off", "rm -rf old", sandboxed_project) == "run"
    monkeypatch.setattr(os_sandbox, "WORKDIR_SCAN_ENTRIES", 3)
    for mode in ("auto", "off"):
        assert _decision(mode, "npm test", sandboxed_project) == "run"
        assert _decision(mode, "rm -rf old", sandboxed_project) == "ask"


def test_full_access_rechecks_the_owner(monkeypatch, owner_only, tmp_path):
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS", raising = False)
    for account, reason in (
        (AccountContext("other", "other"), "installation owner"),
        (replace(OWNER, via_api_key = True), "API keys"),
    ):
        answer = run_as(account, coding_terminal.decide, "full", "ls", str(tmp_path))
        assert answer["decision"] == "refuse" and reason in answer["reason"]


def test_managed_accounts_stop_the_terminal(monkeypatch, tmp_path):
    monkeypatch.setattr(coding_terminal, "installation_has_managed_accounts", lambda: True)
    for mode in coding_terminal.MODES:
        answer = run_as(OWNER, coding_terminal.decide, mode, "ls", str(tmp_path))
        assert answer["decision"] == "refuse" and "single-owner" in answer["reason"]


@pytest.mark.asyncio
async def test_only_the_running_agents_key_reaches_the_check(coding_app, owner_only, tmp_path):
    app, headers = coding_app
    runtime = SimpleNamespace(terminal_key = "agent-key", _closing = False, _account = OWNER)
    command = {"mode": "auto", "command": "ls", "cwd": str(tmp_path)}
    key = {"Authorization": "Bearer agent-key"}
    async with httpx.AsyncClient(
        transport = httpx.ASGITransport(app = app), base_url = "http://test"
    ) as client:

        async def status(credential, body = command):
            url = "/api/coding/terminal/check"
            return (await client.post(url, headers = credential, json = body)).status_code

        assert await status(key) == 403, "nothing is running"
        app.state.coding_runtime = runtime
        assert await status(key) == 200
        assert await status(headers) == await status({}) == 403
        assert (await client.get("/api/coding/conversations", headers = key)).status_code == 401
        for change in ({"mode": "root"}, {"command": " "}, {"command": "a\0b"}, {"extra": 1}):
            assert await status(key, {**command, **change}) == 422
        runtime._closing = True
        assert await status(key) == 403


def test_the_agent_is_the_build_the_desktop_app_installed(monkeypatch, tmp_path):
    from utils import paths

    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    for name in ("UNSLOTH_MIMIR_EXECUTABLE", "UNSLOTH_MIMIR_PLUGINS", "MIMIR_CODING_AGENT_DIR"):
        monkeypatch.delenv(name, raising = False)
    assert coding_install.locate() is None
    assert coding_install.profile_dir() == tmp_path / "coding" / "agent"

    root = tmp_path / "mimir"
    (root / "2").mkdir(parents = True)
    for unusable in ("2", "../2", ""):
        (root / "current").write_text(unusable)
        assert coding_install.locate() is None
    (root / "current").write_text("2\n")
    (root / "2" / coding_install.AGENT).write_text("agent")
    assert coding_install.locate() == (
        str(root / "2" / coding_install.AGENT),
        str(root / "2" / "plugins"),
    )

    monkeypatch.setenv("UNSLOTH_MIMIR_EXECUTABLE", "/dev/mimir")
    assert coding_install.locate() == ("/dev/mimir", None)
