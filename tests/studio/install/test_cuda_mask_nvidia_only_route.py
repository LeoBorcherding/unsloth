# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA_VISIBLE_DEVICES="" / -1 on an NVIDIA-only Linux host keeps CUDA torch; with an AMD GPU it still steers to AMD."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
INSTALL_SH = PACKAGE_ROOT / "install.sh"

_SH_FUNCS = (
    "_run_bounded _cvd_hides_nvidia _has_amd_rocm_gpu _has_usable_nvidia_gpu "
    "_rocm_torch_explicitly_requested _ensure_rocm_probe_env _probe_amd_gfx_arch "
    "_amd_gpu_present_via_pci _amd_hardware_corroborated _cvd_hides_lone_nvidia "
    "_infer_amd_gfx_arch_from_gpu_name _infer_linux_amd_gfx_arch "
    "_amd_arch_index_family_for_gfx _amd_probe_arches _amd_agreed_index_family "
    "_amd_sole_index_arch _hsa_override_gfx_arch _trim_index_path_slashes "
    "_nvidia_library_inventory _nvidia_driver_cuda_version _nvidia_cu126_verdict "
    "_cap_cuda_family_for_pre_turing _rocm_tag_from_amd_smi _rocm_tag_from_version_file "
    "_rocm_tag_from_hipconfig _rocm_tag_from_dpkg _rocm_tag_from_rpm _highest_rocm_tag "
    "_detect_rocm_version_tag _rocm_bnb_compatible_generic_tag get_torch_index_url"
).split()

_WARN = "no AMD GPU is here to use instead"


def _extract(src: str, name: str) -> str:
    start = src.find(f"\n{name}() {{")
    assert start >= 0, f"install.sh no longer defines {name}()"
    end = src.find("\n}\n", start)
    return src[start + 1 : end + 2]


def _host(
    tmp_path: Path,
    *,
    amd: bool,
    amd_class: str = "0x030000",
    gfx: str = "gfx1100",
) -> Path:
    root = tmp_path / "host"
    (root / "bin").mkdir(parents = True)
    (root / "rocm").mkdir()
    pci = root / "pci"
    nv = pci / "0000:01:00.0"
    nv.mkdir(parents = True)
    (nv / "vendor").write_text("0x10de\n")
    (nv / "class").write_text("0x030000\n")
    if amd:
        dev = pci / "0000:03:00.0"
        dev.mkdir()
        (dev / "vendor").write_text("0x1002\n")
        (dev / "class").write_text(f"{amd_class}\n")
        rocminfo = root / "bin" / "rocminfo"
        rocminfo.write_text(f"#!/bin/sh\necho '  Name:                    {gfx}'\n")
        rocminfo.chmod(0o755)
        (root / "rocm" / ".info").mkdir()
        (root / "rocm" / ".info" / "version").write_text("6.4.0\n")
    uname = root / "bin" / "uname"
    uname.write_text('#!/bin/sh\ncase "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac\n')
    uname.chmod(0o755)
    smi = root / "bin" / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  -L) echo "GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-fake)" ;;\n'
        "  --query-gpu=compute_cap) echo 8.9 ;;\n"
        '  *) echo "| NVIDIA-SMI 570.86  Driver Version: 570.86  CUDA Version: 12.8 |" ;;\n'
        "esac\n"
    )
    smi.chmod(0o755)
    return root


def _route(root: Path, cvd: "str | None"):
    src = INSTALL_SH.read_text(encoding = "utf-8")
    body = "\n".join(_extract(src, name) for name in _SH_FUNCS)
    for real, fake in (
        ("/sys/bus/pci/devices", root / "pci"),
        ("/usr/bin/nvidia-smi", root / "absent-nvidia-smi"),
        ("/opt/rocm", root / "rocm"),
        ("/proc/driver/nvidia/version", root / "absent-nvidia-version"),
        ("/proc/driver/nvidia/gpus", root / "absent-nvidia-gpus"),
        ("/proc/version", root / "absent-proc-version"),
        ("/dev/dxg", root / "absent-dxg"),
        ("/dev/kfd", root / "absent-kfd"),
        ("/etc/nv_tegra_release", root / "absent-tegra"),
        ("/proc/device-tree/compatible", root / "absent-dt"),
    ):
        body = body.replace(real, str(fake))
    script = root / "probe.sh"
    script.write_text(body + "\nget_torch_index_url\n")
    tools = root / "tools"
    tools.mkdir(exist_ok = True)
    for cmd in ("sh", "grep", "sed", "head", "cat", "awk", "printf", "tr", "ls", "timeout"):
        real = shutil.which(cmd)
        if real and not (tools / cmd).exists():
            (tools / cmd).symlink_to(real)
    env = {
        "PATH": f"{root / 'bin'}:{tools}",
        "HOME": str(root),
        "UNSLOTH_NVIDIA_LIBRARY_PROBE": "0",
        "UNSLOTH_DISABLE_XPU_AUTO": "1",
    }
    if cvd is not None:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    out = subprocess.run(
        [shutil.which("sh") or "sh", str(script)],
        capture_output = True,
        text = True,
        timeout = 60,
        env = env,
    )
    lines = out.stdout.strip().splitlines()
    return (lines[-1] if lines else ""), out.stderr


pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason = "needs a POSIX sh")


@pytest.mark.parametrize("cvd", ["", "-1", " -1 "])
def test_mask_on_nvidia_only_host_keeps_cuda_and_warns(tmp_path, cvd):
    url, err = _route(_host(tmp_path, amd = False), cvd)
    assert url.endswith("/cu128"), (url, err)
    assert _WARN in err


@pytest.mark.parametrize("cvd", [None, "0"])
def test_visible_nvidia_unchanged(tmp_path, cvd):
    url, err = _route(_host(tmp_path, amd = False), cvd)
    assert url.endswith("/cu128"), (url, err)
    assert _WARN not in err


@pytest.mark.parametrize("cvd", ["", "-1"])
def test_mask_on_mixed_host_still_routes_rocm(tmp_path, cvd):
    # #10450: the mask hides NVIDIA so ROCm torch is chosen for the AMD card.
    url, err = _route(_host(tmp_path, amd = True), cvd)
    assert "/rocm" in url, (url, err)
    assert _WARN not in err


@pytest.mark.parametrize("cvd", ["", "-1"])
def test_mask_with_an_amd_compute_accelerator_still_routes_rocm(tmp_path, cvd):
    # MI300-class parts report PCI class 0x12, which the display-class PCI probe misses.
    url, err = _route(_host(tmp_path, amd = True, amd_class = "0x120000", gfx = "gfx942"), cvd)
    assert "/rocm" in url, (url, err)
    assert _WARN not in err


def test_mixed_host_without_mask_keeps_cuda(tmp_path):
    url, err = _route(_host(tmp_path, amd = True), None)
    assert url.endswith("/cu128"), (url, err)
