# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""`unsloth` on its own opens the coding agent, for a person at a terminal."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import sys
import threading
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import unsloth_cli
from unsloth_cli.commands import agent


@pytest.fixture
def terminal(monkeypatch):
    """CliRunner swaps the streams while a command runs, so the check itself is replaced."""
    streams = SimpleNamespace(isatty = lambda: True)
    monkeypatch.setattr(
        unsloth_cli, "_sys", SimpleNamespace(**{**vars(sys), "stdin": streams, "stdout": streams})
    )


@pytest.fixture
def opened(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "installed", lambda: "the agent")
    monkeypatch.setattr(agent, "open_agent", lambda found, arguments: calls.append(arguments) or 7)
    return calls


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], []),
        (["-c"], ["--continue"]),
        (["--continue"], ["--continue"]),
        (["-r"], ["--resume"]),
        (["-r", "chat-id"], ["--resume", "chat-id"]),
    ],
)
def test_opens_the_agent(terminal, opened, arguments, expected):
    result = CliRunner().invoke(unsloth_cli.app, arguments)
    assert opened == [expected]
    assert result.exit_code == 7


def test_a_script_still_gets_the_missing_command_error(opened):
    result = CliRunner().invoke(unsloth_cli.app, [])
    assert result.exit_code == 2 and "Missing command" in result.output
    assert not opened


def test_a_typo_is_not_an_agent(terminal, opened):
    result = CliRunner().invoke(unsloth_cli.app, ["trian"])
    assert result.exit_code == 2 and "No such command" in result.output
    assert not opened


def test_without_the_desktop_app_it_shows_help_and_where_to_get_the_agent(terminal, monkeypatch):
    monkeypatch.setattr(agent, "installed", lambda: None)
    result = CliRunner().invoke(unsloth_cli.app, [])
    assert result.exit_code == 2
    assert "Usage" in result.output and "Unsloth desktop app" in result.output


FAKE_AGENT = """#!{python}
import json, os, sys
with os.fdopen(int(os.environ["MIMIR_STUDIO_LOCAL_FD"])) as pipe:
    lent = json.load(pipe)
with open({report!r}, "w") as report:
    json.dump(dict(lent = lent, arguments = sys.argv[1:],
        config = os.environ["MIMIR_HOST_CONFIG"], profile = os.environ["MIMIR_CODING_AGENT_DIR"],
        leaked = [name for name, value in os.environ.items() if "studio-key" in value]), report)
sys.exit(3)
"""


@pytest.mark.skipif(sys.platform == "win32", reason = "the stand-in agent is a script")
def test_the_agent_gets_studios_models_until_it_exits(monkeypatch, tmp_path):
    ended = threading.Event()

    class Studio(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/api/coding/attach"
            assert self.headers["Authorization"] == "Bearer owner-token"
            grant = {
                "host_config": "/private/host.json",
                "local_models": {"origin": base, "key": "studio-key", "incarnation": "one"},
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(grant).encode() + b"\n")
            self.wfile.flush()
            assert self.rfile.read(1) == b"", "the terminal closes the request when the agent ends"
            ended.set()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Studio)
    base = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target = server.handle_request, daemon = True).start()
    monkeypatch.setattr(agent, "find_studio_server", lambda: base)
    monkeypatch.setattr(agent, "verify_studio_identity", lambda _: True)
    monkeypatch.setattr(agent, "_studio_token", lambda: "owner-token")
    monkeypatch.setenv("MIMIR_CODING_AGENT_DIR", str(tmp_path / "profile"))
    agent.ensure_studio_backend_path(seed_cache_env = False)

    report = tmp_path / "report.json"
    executable = tmp_path / "agent"
    executable.write_text(FAKE_AGENT.format(python = sys.executable, report = str(report)))
    executable.chmod(0o755)
    descriptors = len(os.listdir("/dev/fd"))
    code = agent.open_agent(SimpleNamespace(executable = str(executable)), ["--continue"])
    assert code == 3
    assert json.loads(report.read_text()) == {
        "lent": {"origin": base, "key": "studio-key", "incarnation": "one"},
        "arguments": ["--continue"],
        "config": "/private/host.json",
        "profile": str(tmp_path / "profile"),
        "leaked": [],
    }
    assert ended.wait(5)
    server.server_close()
    assert len(os.listdir("/dev/fd")) <= descriptors


def test_a_studio_that_does_not_start_says_why(monkeypatch, capsys):
    import typer

    from unsloth_cli.commands import studio

    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    monkeypatch.setattr(agent, "find_studio_server", lambda **_: None)
    failing = [sys.executable, "-c", "print('No space left on device')"]
    monkeypatch.setattr(studio, "_managed_cli_argv", lambda _: failing)
    with pytest.raises(typer.Exit):
        agent._start_studio()
    assert "didn't start: No space left on device" in capsys.readouterr().err


def test_anothers_studio_is_refused(monkeypatch, capsys):
    import typer

    monkeypatch.setattr(agent, "find_studio_server", lambda: "http://127.0.0.1:8888")
    monkeypatch.setattr(agent, "verify_studio_identity", lambda _: False)
    agent.ensure_studio_backend_path(seed_cache_env = False)
    with pytest.raises(typer.Exit):
        agent.open_agent(SimpleNamespace(executable = "never"), [])
    assert "another computer or user" in capsys.readouterr().err
