# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""install.sh must not move the venv aside while Unsloth Studio is running from it (install.ps1 refuses too)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = (REPO_ROOT / "install.sh").read_text(encoding = "utf-8")
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("sh") or not shutil.which("ps"),
    reason = "POSIX sh and ps are unavailable",
)


def _function(name: str) -> str:
    begin = INSTALL_SH.index(f"{name}() {{")
    return INSTALL_SH[begin : INSTALL_SH.index("\n}\n", begin)] + "\n}\n"


def _harness(studio_home: Path, stub_bin: Path, *, redirect: str = "default") -> str:
    return (
        "tauri_log() { :; }\n"
        "step() { printf 'step %s %s\\n' \"$1\" \"$2\"; }\n"
        "substep() { printf 'substep %s\\n' \"$1\"; }\n"
        f"STUDIO_HOME='{studio_home}'\n"
        f"VENV_DIR='{studio_home}/unsloth_studio'\n"
        f"_STUDIO_HOME_REDIRECT={redirect}\n"
        # Pinned: the host's own OS, launchd agent or systemd unit must not change the result.
        "OS=linux\n"
        f"PATH='{stub_bin}':/usr/bin:/bin\n"
        + _function("_studio_venv_processes")
        + _function("_refuse_if_studio_venv_in_use")
    )


@pytest.fixture
def studio(tmp_path: Path):
    home = tmp_path / "studio"
    (home / "unsloth_studio" / "bin").mkdir(parents = True)
    (home / ".venv" / "bin").mkdir(parents = True)
    (home / "bin").mkdir()
    stub_bin = tmp_path / "stub"
    stub_bin.mkdir()
    systemctl = stub_bin / "systemctl"
    systemctl.write_text("#!/bin/sh\nexit 1\n")
    systemctl.chmod(0o755)
    procs: list[subprocess.Popen] = []

    def start(argv: list[str]) -> subprocess.Popen:
        proc = subprocess.Popen(argv, start_new_session = True)
        procs.append(proc)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            out = subprocess.run(["ps", "-o", "args=", "-p", str(proc.pid)], capture_output = True, text = True).stdout
            if argv[0] in out:
                break
            time.sleep(0.05)
        return proc

    yield home, stub_bin, start
    for proc in procs:
        os.killpg(proc.pid, 9)
        proc.wait()


def _sleeper(path: Path) -> Path:
    path.write_text("#!/bin/sh\nsleep 300\n")
    path.chmod(0o755)
    return path


def _run_guard(home: Path, stub_bin: Path, *, redirect: str = "default") -> subprocess.CompletedProcess:
    script = _harness(home, stub_bin, redirect = redirect) + "_refuse_if_studio_venv_in_use\necho idle\n"
    return subprocess.run(["sh", "-c", script], capture_output = True, text = True, timeout = 60)


def test_guard_runs_before_the_venv_is_moved_aside():
    guard = INSTALL_SH.index("\n_refuse_if_studio_venv_in_use\n")
    assert guard < INSTALL_SH.index('_start_studio_venv_replacement "$VENV_DIR"; then')
    assert guard < INSTALL_SH.index('mv "$STUDIO_HOME/.venv" "$VENV_DIR"')


def test_idle_environment_is_not_refused(studio):
    home, stub_bin, _ = studio
    result = _run_guard(home, stub_bin)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("idle")


def test_server_launched_by_the_venv_interpreter_is_refused(studio):
    home, stub_bin, start = studio
    python = home / "unsloth_studio" / "bin" / "python"
    python.symlink_to(shutil.which("sleep"))
    proc = start([str(python), "300"])
    result = _run_guard(home, stub_bin)
    assert result.returncode == 1
    assert "Unsloth Studio is using the managed Python environment" in result.stdout
    assert f"PID {proc.pid} " in result.stdout
    assert "re-run install.sh" in result.stdout
    assert "idle" not in result.stdout


def test_entry_script_run_through_an_outside_interpreter_is_refused(studio):
    home, stub_bin, start = studio
    unsloth = _sleeper(home / "unsloth_studio" / "bin" / "unsloth")
    # The kernel runs a shebang script as `interpreter script`, so the venv path is argv[1].
    proc = start([str(unsloth)])
    result = _run_guard(home, stub_bin)
    assert result.returncode == 1, result.stdout
    assert f"PID {proc.pid} " in result.stdout


def test_launcher_is_covered(studio):
    home, stub_bin, start = studio
    start([str(_sleeper(home / "bin" / "unsloth"))])
    assert _run_guard(home, stub_bin).returncode == 1


def test_legacy_venv_is_ignored_when_studio_home_is_redirected(studio):
    home, stub_bin, start = studio
    python = home / ".venv" / "bin" / "python"
    python.symlink_to(shutil.which("sleep"))
    start([str(python), "300"])
    assert _run_guard(home, stub_bin).returncode == 1
    assert _run_guard(home, stub_bin, redirect = "env").returncode == 0


def test_an_unsloth_that_spawned_the_installer_is_not_in_the_way(studio):
    home, stub_bin, _ = studio
    caller = home / "unsloth_studio" / "bin" / "unsloth"
    caller.write_text("#!/bin/sh\nsh -c \"$1\"\n")
    caller.chmod(0o755)
    script = _harness(home, stub_bin) + "_refuse_if_studio_venv_in_use\necho idle\n"
    result = subprocess.run([str(caller), script], capture_output = True, text = True, timeout = 60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("idle")


def test_active_systemd_unit_gets_the_stop_command(studio):
    home, stub_bin, start = studio
    (stub_bin / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    python = home / "unsloth_studio" / "bin" / "python"
    python.symlink_to(shutil.which("sleep"))
    start([str(python), "300"])
    result = _run_guard(home, stub_bin)
    assert result.returncode == 1
    assert "systemctl --user stop unsloth-studio.service" in result.stdout


def test_long_venv_path_is_not_truncated(tmp_path: Path):
    # procps cuts `args` to 80 columns into a pipe unless -ww is given.
    home = tmp_path / ("d" * 60) / ("e" * 60) / ("f" * 60) / "studio"
    venv_bin = home / "unsloth_studio" / "bin"
    venv_bin.mkdir(parents = True)
    stub_bin = tmp_path / "stub"
    stub_bin.mkdir()
    (stub_bin / "systemctl").write_text("#!/bin/sh\nexit 1\n")
    (stub_bin / "systemctl").chmod(0o755)
    python = venv_bin / "python"
    python.symlink_to(shutil.which("sleep"))
    proc = subprocess.Popen([str(python), "300"], start_new_session = True)
    try:
        time.sleep(0.3)
        result = _run_guard(home, stub_bin)
        assert result.returncode == 1, result.stdout + result.stderr
        assert f"PID {proc.pid} " in result.stdout
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


def test_launcher_under_a_home_with_spaces_is_covered(tmp_path: Path):
    # ps joins argv with spaces, so a "/bin/sh <home with spaces>/bin/unsloth studio" line must still match.
    home = tmp_path / "my studio home"
    (home / "unsloth_studio" / "bin").mkdir(parents = True)
    (home / "bin").mkdir()
    stub_bin = tmp_path / "stub"
    stub_bin.mkdir()
    (stub_bin / "systemctl").write_text("#!/bin/sh\nexit 1\n")
    (stub_bin / "systemctl").chmod(0o755)
    launcher = _sleeper(home / "bin" / "unsloth")
    proc = subprocess.Popen(["/bin/sh", str(launcher), "studio"], start_new_session = True)
    try:
        time.sleep(0.3)
        result = _run_guard(home, stub_bin)
        assert result.returncode == 1, result.stdout + result.stderr
        assert f"PID {proc.pid} " in result.stdout
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()
