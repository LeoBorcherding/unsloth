# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A CPU source build is rebuilt once a usable CUDA or ROCm toolkit appears, not reused forever."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


SETUP_SH = Path(__file__).resolve().parents[3] / "studio" / "setup.sh"
SETUP_TEXT = SETUP_SH.read_text(encoding = "utf-8")

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason = "a working bash is required")

_FUNCTIONS = (
    "_nvcc_meets_llama_minimum() {",
    "_cuda_driver_max_version() {",
    "_cuda_version_gt() {",
    "_cuda_toolkit_major_gt_driver() {",
    "_cuda_find_compatible_nvcc_for_driver() {",
    "_source_build_is_cpu_with_gpu_toolkit() {",
)

_HARNESS = """
set -euo pipefail
. "$1"
step() { printf 'step: %s\\n' "$2"; }
substep() { printf 'substep: %s\\n' "$1"; }
_setup_run_smi() { "$@"; }
# Pinned to PATH so the host's /usr/local/cuda cannot answer for the test.
_cuda_nvcc_candidate_paths() { command -v nvcc || true; }
# --check-existing-install passes: the tree is healthy, only its backend is in question.
python() { return 0; }
_NEED_LLAMA_SOURCE_BUILD=true
. "$2"
if [ "$_NEED_LLAMA_SOURCE_BUILD" = true ]; then echo RESULT=REBUILD; else echo RESULT=REUSE; fi
"""


def _slice():
    body = ""
    for name in _FUNCTIONS:
        if name not in SETUP_TEXT:
            continue
        start = SETUP_TEXT.index(name)
        body += SETUP_TEXT[start : SETUP_TEXT.index("\n}\n", start) + 3]
    start = SETUP_TEXT.index("_LLAMA_REUSE_EXISTING=true\n")
    end = SETUP_TEXT.index(
        'step "llama.cpp" "existing source build found; skipping rebuild"', start
    )
    end = SETUP_TEXT.index("\nfi\n", end) + 4
    return body, SETUP_TEXT[start:end]


def _tool(bin_dir: Path, name: str, text: str) -> None:
    path = bin_dir / name
    path.write_text(f"#!/bin/sh\ncat <<'EOF'\n{text}\nEOF\n", encoding = "utf-8")
    path.chmod(0o755)


def _run(
    tmp_path,
    *,
    cache,
    nvcc = None,
    hipcc = False,
    driver = "12.8",
    system = "Linux",
    **flags,
):
    tree = tmp_path / "llama.cpp"
    bin_dir = tree / "build" / "bin"
    bin_dir.mkdir(parents = True)
    for name in ("llama-server", "llama-quantize"):
        (bin_dir / name).write_text("#!/bin/sh\n", encoding = "utf-8")
        (bin_dir / name).chmod(0o755)
    if cache is not None:
        (tree / "build" / "CMakeCache.txt").write_text(cache, encoding = "utf-8")

    tools = tmp_path / "tools"
    tools.mkdir()
    if nvcc:
        _tool(tools, "nvcc", f"Cuda compilation tools, release {nvcc}, V{nvcc}.1")
    if hipcc:
        _tool(tools, "hipcc", "HIP version: 6.4")
    if driver:
        _tool(
            tools,
            "nvidia-smi",
            f"| NVIDIA-SMI 570.00   Driver Version: 570.00   CUDA Version: {driver} |",
        )

    functions, block = _slice()
    (tmp_path / "fns.sh").write_text(functions, encoding = "utf-8")
    (tmp_path / "block.sh").write_text(block, encoding = "utf-8")
    env = {
        "PATH": f"{tools}{os.pathsep}/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LLAMA_CPP_DIR": str(tree),
        "SCRIPT_DIR": str(SETUP_SH.parent),
        "C_WARN": "",
        "_HOST_SYSTEM": system,
        "_LLAMA_FORCE_COMPILE": "0",
        "_LLAMA_PR": "",
        "_RUNTIME_ROOT_IS_CUSTOM": "false",
        "_setup_nvidia_usable": "false",
        "_setup_nvidia_physical": "false",
        "_setup_amd_detected": "false",
        **flags,
    }
    result = subprocess.run(
        [BASH, "-c", _HARNESS, "harness", str(tmp_path / "fns.sh"), str(tmp_path / "block.sh")],
        env = env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


CPU_CACHE = "GGML_CUDA:BOOL=OFF\nGGML_NATIVE:BOOL=ON\n"
NVIDIA = {"_setup_nvidia_usable": "true", "_setup_nvidia_physical": "true"}
# The test PATH keeps /usr/bin for coreutils, so a distro hipcc there would answer too.
_HOST_HAS_ROCM = (
    Path("/opt/rocm/bin/hipcc").exists()
    or any(Path("/opt").glob("rocm-*/bin/hipcc"))
    or shutil.which("hipcc", path = "/usr/bin:/bin") is not None
)


def test_a_cpu_tree_is_rebuilt_once_a_usable_nvcc_is_installed(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, nvcc = "12.8", **NVIDIA)
    assert "RESULT=REBUILD" in out, out
    assert "CPU-only but a GPU toolkit is available -- rebuilding" in out


def test_a_cpu_tree_is_rebuilt_once_hipcc_is_installed_on_an_amd_host(tmp_path):
    out = _run(tmp_path, cache = "", hipcc = True, driver = None, _setup_amd_detected = "true")
    assert "RESULT=REBUILD" in out, out


def test_a_cpu_tree_is_rebuilt_for_a_masked_nvidia_card(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, nvcc = "12.8", _setup_nvidia_physical = "true")
    assert "RESULT=REBUILD" in out, out


def test_a_cpu_tree_is_reused_while_no_toolkit_is_installed(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, **NVIDIA)
    assert "RESULT=REUSE" in out and "skipping rebuild" in out, out


@pytest.mark.skipif(_HOST_HAS_ROCM, reason = "this host has a real hipcc the test PATH can reach")
def test_a_cpu_tree_is_reused_on_an_amd_host_without_hipcc(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, driver = None, _setup_amd_detected = "true")
    assert "RESULT=REUSE" in out, out


@pytest.mark.parametrize(("nvcc", "driver"), [("12.2", "12.8"), ("13.0", "12.8")])
def test_a_cpu_tree_is_reused_when_the_build_would_fall_back_to_cpu_again(tmp_path, nvcc, driver):
    """Below the 12.4 floor, or a toolkit newer than the driver: a rebuild would be CPU again."""
    out = _run(tmp_path, cache = CPU_CACHE, nvcc = nvcc, driver = driver, **NVIDIA)
    assert "RESULT=REUSE" in out, out


@pytest.mark.parametrize("cache", ["GGML_CUDA:BOOL=ON\n", "GGML_HIP:BOOL=ON\n"])
def test_a_gpu_tree_is_reused(tmp_path, cache):
    out = _run(tmp_path, cache = cache, nvcc = "12.8", hipcc = True, **NVIDIA)
    assert "RESULT=REUSE" in out, out


def test_a_tree_without_a_cmake_cache_keeps_the_old_behaviour(tmp_path):
    out = _run(tmp_path, cache = None, nvcc = "12.8", **NVIDIA)
    assert "RESULT=REUSE" in out, out


def test_a_cpu_tree_is_reused_on_a_host_without_a_gpu(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, nvcc = "12.8")
    assert "RESULT=REUSE" in out, out


def test_macos_is_unchanged(tmp_path):
    out = _run(tmp_path, cache = CPU_CACHE, nvcc = "12.8", system = "Darwin", **NVIDIA)
    assert "RESULT=REUSE" in out, out
