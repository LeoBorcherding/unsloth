# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

from unsloth_pwsh_runner import PWSH, run_pwsh

ROOT = Path(__file__).resolve().parents[3]
INSTALL_PS1 = (ROOT / "install.ps1").read_text(encoding = "utf-8")
SETUP_PS1 = (ROOT / "studio" / "setup.ps1").read_text(encoding = "utf-8")

CU126 = "sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90"
CU128 = "sm_75 sm_80 sm_86 sm_90 sm_100 sm_120"

_TORCH = """
class version:
    cuda = {cuda!r}
    hip = None
__version__ = {ver!r}
class _C:
    @staticmethod
    def _cuda_getArchFlags():
        return {archs!r}
class cuda:
    @staticmethod
    def is_available():
        return True
    @staticmethod
    def device_count():
        return {n}
    @staticmethod
    def get_device_capability(i):
        return {caps!r}[i]
"""


def _shared_block(text: str, partner: str) -> str:
    begin = f"# -- BEGIN SHARED WITH {partner} (Test-TorchArchCoverage) --"
    end = f"# -- END SHARED WITH {partner} (Test-TorchArchCoverage) --"
    assert begin in text, "the Windows post-install arch check was not found"
    return text[text.index(begin) + len(begin) : text.index(end)]


def _install_function(name: str) -> str:
    m = re.search(rf"^    function {re.escape(name)} \{{.*?^    \}}\n", INSTALL_PS1, re.S | re.M)
    assert m, name
    return textwrap.dedent(m.group(0))


def _unindent_install_block(block: str) -> str:
    # The here-string body sits at column 0 in both files; only the PowerShell around it is indented.
    out, inside = [], False
    for line in block.splitlines():
        if inside:
            inside = line != "'@"
        else:
            inside = line.rstrip().endswith("@'")
            line = line[4:] if line.startswith("    ") else line
        out.append(line)
    return "\n".join(out) + "\n"


def test_setup_ps1_copy_matches_install_ps1():
    install = _unindent_install_block(_shared_block(INSTALL_PS1, "studio/setup.ps1"))
    setup = _shared_block(SETUP_PS1, "install.ps1")
    assert install.strip() == setup.strip()


def test_install_ps1_fails_through_the_rollback_path():
    flavor = INSTALL_PS1.index("PyTorch is CPU-only but a $expectedTorchTag GPU build was expected")
    call = INSTALL_PS1.index("Test-TorchArchCoverage -PythonExe $VenvPython -IndexPinned $TorchIndexPinned")
    xformers = INSTALL_PS1.index("# -- Pin xFormers to the wheel built for the torch installed")
    assert flavor < call < xformers
    assert "if ($_archFailure) { return (Exit-InstallFailure $_archFailure) }" in INSTALL_PS1[call : call + 300]


def test_setup_ps1_checks_torch_it_installed_itself():
    call = SETUP_PS1.index('Test-TorchArchCoverage -PythonExe "python" -IndexPinned $TorchIndexPinned')
    assert call < SETUP_PS1.index("# -- Publish the torch flavor this run settled on --")
    gate = SETUP_PS1[SETUP_PS1.rindex("\nif (", 0, call) : call]
    assert "Test-CudaFamilyLeaf $CuTag" in gate
    assert "-not $InstallerManagedSetup -or $script:PinChangedForceReinstall" in gate


def _run(tmp_path, *, cuda, archs, caps, pinned = False, env = None):
    stub = tmp_path / "stub"
    (stub / "torch").mkdir(parents = True)
    (stub / "torch" / "__init__.py").write_text(
        _TORCH.format(
            cuda = cuda,
            ver = f"2.11.0+cu{cuda.replace('.', '')}",
            archs = archs,
            n = len(caps),
            caps = caps,
        )
    )
    # Pinned: no nvml.dll or nvcuda.dll can load, so caps come from torch and the driver reads 0.
    nodriver = tmp_path / "nodriver"
    nodriver.mkdir()
    # -I would drop PYTHONPATH, so the stand-in interpreter swallows it.
    fake_py = tmp_path / "python"
    fake_py.write_text(f'#!/bin/sh\n[ "$1" = "-I" ] && shift\nexec "{sys.executable}" "$@"\n')
    fake_py.chmod(0o755)
    script = tmp_path / "check.ps1"
    script.write_text(
        "function Write-StudioLine { param([string]$Message, [string]$ForegroundColor) Write-Host $Message }\n"
        "function substep { param([string]$Message, [string]$Color) Write-Host $Message }\n"
        + _install_function("Invoke-BoundedPythonProbe")
        + _install_function("Test-CudaMaskHidesNvidia")
        + _unindent_install_block(_shared_block(INSTALL_PS1, "studio/setup.ps1"))
        + f"\n$r = Test-TorchArchCoverage -PythonExe '{fake_py}' -IndexPinned ${str(pinned).lower()}\n"
        + "Write-Output \"RESULT=$r\"\n",
        encoding = "utf-8",
    )
    run_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_VISIBLE_DEVICES", "UNSLOTH_PYTORCH_MIRROR")
    }
    run_env.update(PYTHONPATH = str(stub), SystemRoot = str(nodriver), ProgramFiles = str(nodriver))
    run_env.update(env or {})
    out = run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-File", str(script)],
        capture_output = True,
        text = True,
        timeout = 120,
        env = run_env,
    )
    assert out.returncode == 0, out.stderr
    result = [l for l in out.stdout.splitlines() if l.startswith("RESULT=")]
    assert result, out.stdout + out.stderr
    return result[-1][len("RESULT=") :], out.stdout


needs_pwsh = pytest.mark.skipif(
    PWSH is None or os.name == "nt", reason = "pwsh and a shebang stand-in interpreter are required"
)


@needs_pwsh
def test_rtx_50_on_cu126_fails_with_the_cu128_hint(tmp_path):
    result, out = _run(tmp_path, cuda = "12.6", archs = CU126, caps = [(12, 0)])
    assert result == "PyTorch 2.11.0+cu126 has no kernels for this GPU (compute capability 12.0)"
    assert '$env:UNSLOTH_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"' in out
    assert "no kernel image is available" in out


@needs_pwsh
def test_covered_gpu_says_nothing(tmp_path):
    result, out = _run(tmp_path, cuda = "12.8", archs = CU128, caps = [(12, 0), (8, 6)])
    assert result == ""
    assert "[WARN]" not in out and "[ERROR]" not in out


@needs_pwsh
def test_pinned_index_only_warns(tmp_path):
    result, out = _run(tmp_path, cuda = "12.6", archs = CU126, caps = [(12, 0)], pinned = True)
    assert result == ""
    assert "[WARN] PyTorch 2.11.0+cu126 has no kernels for the GPUs with compute capability 12.0." in out
    assert "[ERROR]" not in out


@needs_pwsh
def test_one_uncovered_gpu_of_two_only_warns(tmp_path):
    result, out = _run(tmp_path, cuda = "12.8", archs = CU128, caps = [(7, 0), (12, 0)])
    assert result == ""
    assert "compute capability 7.0" in out
    # cu126 would drop the RTX 50's sm_120, so no reinstall is offered.
    assert "cu126" not in out and "UNSLOTH_TORCH_INDEX" not in out
    assert "[ERROR]" not in out


@needs_pwsh
def test_hidden_gpus_skip_the_probe(tmp_path):
    result, out = _run(
        tmp_path, cuda = "12.6", archs = CU126, caps = [(12, 0)], env = {"CUDA_VISIBLE_DEVICES": "-1"}
    )
    assert result == ""
    assert out.strip() == "RESULT="


@needs_pwsh
def test_mirror_gets_a_family_pin(tmp_path):
    result, out = _run(
        tmp_path,
        cuda = "12.6",
        archs = CU126,
        caps = [(12, 0)],
        env = {"UNSLOTH_PYTORCH_MIRROR": "https://mirror.example/whl"},
    )
    assert result
    assert '$env:UNSLOTH_TORCH_INDEX_FAMILY = "cu128"' in out
