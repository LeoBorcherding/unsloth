# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A reinstall keeps the existing venv's Python minor, so cached cp3XX wheels (torch) stay usable."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = (REPO_ROOT / "install.sh").read_text(encoding = "utf-8")

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("sh"), reason = "POSIX sh is unavailable"
)


def _between(start: str, end: str) -> str:
    begin = INSTALL_SH.index(start)
    return INSTALL_SH[begin : INSTALL_SH.index(end, begin)]


# The default pick, then whatever runs between the uv cache setup and the venv step.
DEFAULT_PICK = _between('if [ -n "$_USER_PYTHON" ]; then\n    PYTHON_VERSION=', "\nif [ \"$MAC_INTEL\" = true ]; then\n    echo")
BEFORE_VENV = _between("\n_configure_uv_cache\n", "# ── Create venv").replace(
    "\n_configure_uv_cache\n", "\n", 1
)


def _pick(
    tmp_path: Path,
    *,
    venv_cfg: str | None = None,
    legacy_cfg: str | None = None,
    user_python: str = "",
    mac_intel: str = "false",
    redirect: str = "default",
    torch_upgrade: str = "",
) -> str:
    studio = tmp_path / "studio"
    venv = studio / "unsloth_studio"
    for path, cfg in ((venv, venv_cfg), (studio / ".venv", legacy_cfg)):
        if cfg is not None:
            path.mkdir(parents = True, exist_ok = True)
            (path / "pyvenv.cfg").write_text(cfg, encoding = "utf-8")
    script = f"""
set -e
STUDIO_HOME='{studio}'
VENV_DIR='{venv}'
_USER_PYTHON='{user_python}'
MAC_INTEL={mac_intel}
_STUDIO_HOME_REDIRECT={redirect}
UNSLOTH_TORCH_UPGRADE='{torch_upgrade}'
substep() {{ :; }}
{DEFAULT_PICK}
{BEFORE_VENV}
echo "PYTHON_VERSION=$PYTHON_VERSION"
"""
    out = subprocess.run(
        ["sh", "-c", script], capture_output = True, text = True, check = True
    ).stdout
    return out.strip().splitlines()[-1].split("=", 1)[1]


UV_312 = "home = /x/bin\nimplementation = CPython\nuv = 0.9.0\nversion_info = 3.12.11\n"


def test_existing_312_venv_keeps_312(tmp_path):
    assert _pick(tmp_path, venv_cfg = UV_312) == "3.12"


def test_stdlib_venv_version_key_is_read(tmp_path):
    assert _pick(tmp_path, venv_cfg = "home = /usr/bin\nversion = 3.11.9\n") == "3.11"


def test_explicit_python_wins(tmp_path):
    assert _pick(tmp_path, venv_cfg = UV_312, user_python = "3.13") == "3.13"


def test_torch_upgrade_moves_to_default(tmp_path):
    assert _pick(tmp_path, venv_cfg = UV_312, torch_upgrade = "1") == "3.13"


def test_no_venv_uses_default(tmp_path):
    assert _pick(tmp_path) == "3.13"


def test_legacy_venv_is_read(tmp_path):
    assert _pick(tmp_path, legacy_cfg = UV_312) == "3.12"


def test_legacy_venv_ignored_under_custom_home(tmp_path):
    assert _pick(tmp_path, legacy_cfg = UV_312, redirect = "env") == "3.13"


def test_intel_mac_stays_on_312(tmp_path):
    cfg = "version_info = 3.13.5\n"
    assert _pick(tmp_path, venv_cfg = cfg, mac_intel = "true") == "3.12"


@pytest.mark.parametrize("version", ["3.10.14", "3.14.0", "garbage"])
def test_unsupported_minor_uses_default(tmp_path, version):
    assert _pick(tmp_path, venv_cfg = f"version_info = {version}\n") == "3.13"
