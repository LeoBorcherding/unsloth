# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""gfx1033 (Van Gogh) gets CPU torch on Windows too, as on Linux (studio/ROCM_RDNA2_APU.md)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from woa_ps_harness import (  # noqa: E402
    INSTALL_SRC,
    SETUP_SRC,
    _ps_copies,
    _ps_kv,
    _script,
    functions,
    requires_pwsh,
    slice_between,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
_STACK_PY = PACKAGE_ROOT / "studio" / "install_python_stack.py"
_spec = importlib.util.spec_from_file_location("studio_stack_gfx1033_windows", _STACK_PY)
stack_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = stack_mod
_spec.loader.exec_module(stack_mod)

_FAMILY = "https://repo.amd.com/rocm/whl/gfx103X-all/"
_PIN = "https://repo.amd.com/rocm/whl/gfx103X-all"


@pytest.fixture
def windows(monkeypatch):
    for name in (
        "UNSLOTH_ROCM_WINDOWS_MIRROR",
        "UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR",
        "UNSLOTH_TORCH_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_FAMILY",
        "UNSLOTH_ROCM_GFX_ARCH",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(stack_mod, "_ROCM_WINDOWS_INDEX_BASE", "https://repo.amd.com/rocm/whl")
    monkeypatch.setattr(
        stack_mod, "_ROCM_WINDOWS_MULTIARCH_INDEX_BASE", "https://repo.amd.com/rocm/whl-multi-arch"
    )
    monkeypatch.setattr(stack_mod, "IS_WINDOWS", True)
    monkeypatch.setattr(stack_mod, "IS_MACOS", False)
    return monkeypatch


class TestPythonRoute:
    def test_van_gogh_has_no_windows_rocm_index(self, windows):
        assert stack_mod._windows_rocm_index_url("gfx1033") is None
        assert stack_mod._windows_rocm_index_url("GFX1033:xnack-") is None
        assert stack_mod._amd_arch_index_url("gfx1033") is None

    def test_other_rdna2_keeps_its_route(self, windows):
        assert stack_mod._windows_rocm_index_url("gfx1034") is not None
        windows.setenv("UNSLOTH_ROCM_WINDOWS_MIRROR", "https://repo.amd.com/rocm/whl")
        assert stack_mod._windows_rocm_index_url("gfx1030") == _FAMILY

    @pytest.mark.parametrize(
        "archs, expected",
        [
            (["gfx1033"], True),
            (["gfx1033", "gfx1033"], True),
            (["gfx1033", "gfx1201"], False),
            (["gfx1201"], False),
            ([], False),
        ],
    )
    def test_miscomputing_host_is_judged_on_windows(self, windows, archs, expected):
        with patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = archs):
            assert stack_mod._miscomputing_arch_host() is expected

    def test_declared_arch_answers_when_hipinfo_cannot(self, windows):
        windows.setenv("UNSLOTH_ROCM_GFX_ARCH", "gfx1033")
        with patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = []):
            assert stack_mod._miscomputing_arch_host() is True

    def test_physical_probe_ignores_the_visible_masks(self, windows):
        windows.setenv("HIP_VISIBLE_DEVICES", "0")
        probe = MagicMock(return_value = ["gfx1033", "gfx1201"])
        with patch.object(stack_mod, "_hipinfo_gfx_arches", probe):
            assert stack_mod._miscomputing_arch_host() is False
        probe.assert_called_once_with(ignore_visible_masks = True)

    def test_an_installed_rocm_build_is_demoted_on_update(self, windows):
        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = ["gfx1033"]),
            patch.object(
                stack_mod, "_installed_torch_label_on_disk", return_value = "2.11.0+rocm7.13.0"
            ),
        ):
            assert stack_mod._rocm_miscomputing_host() is True

    def test_a_mask_selecting_van_gogh_is_demoted_on_update(self, windows):
        windows.setenv("HIP_VISIBLE_DEVICES", "0")

        def probe(ignore_visible_masks = False):
            return ["gfx1033", "gfx1201"] if ignore_visible_masks else ["gfx1033"]

        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", side_effect = probe),
            patch.object(
                stack_mod, "_installed_torch_label_on_disk", return_value = "2.11.0+rocm7.13.0"
            ),
        ):
            assert stack_mod._rocm_miscomputing_host() is True

    def test_a_mixed_mask_led_by_van_gogh_is_demoted_on_update(self, windows):
        windows.setenv("HIP_VISIBLE_DEVICES", "0,1")
        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = ["gfx1033", "gfx1201"]),
            patch.object(
                stack_mod, "_installed_torch_label_on_disk", return_value = "2.11.0+rocm7.13.0"
            ),
        ):
            assert stack_mod._rocm_miscomputing_host() is True

    def test_a_mask_selecting_the_dgpu_keeps_rocm_on_update(self, windows):
        windows.setenv("HIP_VISIBLE_DEVICES", "1")

        def probe(ignore_visible_masks = False):
            return ["gfx1033", "gfx1201"] if ignore_visible_masks else ["gfx1201"]

        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", side_effect = probe),
            patch.object(
                stack_mod, "_installed_torch_label_on_disk", return_value = "2.11.0+rocm7.13.0"
            ),
        ):
            assert stack_mod._rocm_miscomputing_host() is False

    def test_a_rocm_pin_is_the_escape_hatch(self, windows):
        windows.setenv("UNSLOTH_TORCH_INDEX_URL", _PIN)
        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = ["gfx1033"]),
            patch.object(
                stack_mod, "_installed_torch_label_on_disk", return_value = "2.11.0+rocm7.13.0"
            ),
        ):
            assert stack_mod._rocm_miscomputing_host() is False

    def test_install_picks_the_healthy_discrete_card(self, windows):
        with (
            patch.object(stack_mod, "_hipinfo_gfx_arches", return_value = ["gfx1033", "gfx1201"]),
            patch.object(stack_mod, "_safe_print"),
        ):
            assert stack_mod._detect_windows_gfx_arch() == "gfx1201"

    def _ensure_rocm(
        self,
        gfx,
        pin = None,
    ):
        pip_try = MagicMock(return_value = True)
        with (
            patch.object(stack_mod, "_TORCH_BACKEND", ""),
            patch.object(stack_mod, "_explicit_unknown_family_torch_index_url", return_value = None),
            patch.object(stack_mod, "_explicit_torch_index_is_unusable", return_value = False),
            patch.object(stack_mod, "_explicit_rocm_torch_index_url", return_value = pin),
            patch.object(stack_mod, "_has_usable_nvidia_gpu", return_value = False),
            patch.object(stack_mod, "_detect_windows_gfx_arch", return_value = gfx),
            patch.object(
                stack_mod, "_probe_torch_runtime", return_value = (True, True, "2.11.0+cpu", "", "")
            ),
            patch.object(stack_mod, "_install_packs_of_other_windows_cards"),
            patch.object(stack_mod, "pip_install_try", pip_try),
            patch.object(stack_mod, "pip_install", MagicMock()),
            patch.object(stack_mod, "_safe_print"),
        ):
            stack_mod._ensure_rocm_torch()
        return pip_try

    def test_update_does_not_install_rocm_for_van_gogh(self, windows):
        assert self._ensure_rocm("gfx1033").call_count == 0

    def test_update_honours_a_pinned_rocm_index(self, windows):
        pip_try = self._ensure_rocm("gfx1033", pin = _PIN)
        assert pip_try.call_count >= 1
        assert _PIN in str(pip_try.call_args_list[0])

    def test_linux_gate_is_unchanged(self, monkeypatch):
        monkeypatch.setattr(stack_mod, "IS_WINDOWS", False)
        monkeypatch.setattr(stack_mod, "IS_MACOS", False)
        assert stack_mod._amd_arch_index_url("gfx1033") is None
        with patch.object(stack_mod, "_physical_amd_gfx_archs", return_value = ["gfx1033"]):
            assert stack_mod._miscomputing_arch_host() is True
        with patch.object(
            stack_mod, "_physical_amd_gfx_archs", return_value = ["gfx1033", "gfx1030"]
        ):
            assert stack_mod._miscomputing_arch_host() is False


COLLECT = _script(
    "$script:Said = @()",
    "function Write-StudioLine { param($m, $ForegroundColor) $script:Said += [string]$m }",
    "function substep { param($m, $c) $script:Said += [string]$m }",
)
_ENV = (
    "UNSLOTH_TORCH_INDEX_URL",
    "UNSLOTH_TORCH_INDEX_FAMILY",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "UNSLOTH_ROCM_WINDOWS_MIRROR",
    "UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR",
    "SKIP_STUDIO_BASE",
)


def _env(**values) -> str:
    lines = [f"Remove-Item Env:{n} -ErrorAction SilentlyContinue" for n in _ENV]
    lines += [f"$env:{k} = '{v}'" for k, v in values.items()]
    return _script(*lines)


INSTALL_PICK = slice_between(
    INSTALL_SRC, "    $archFamilyMap = @{", '    # "AMD gets GPU wheels here"'
)
INSTALL_INDEX = slice_between(
    INSTALL_SRC,
    "    # -- AMD Windows ROCm: arch-aware pip index",
    "    # A gfx*/rocm pin skips the reroute",
)


def _install(
    arch,
    hip_arches = (),
    **env,
):
    listed = ", ".join(repr(a) for a in hip_arches)
    return _ps_kv(
        _script(
            COLLECT,
            functions(INSTALL_SRC, "Resolve-RocmMiscomputingPick", "Write-RocmMiscomputingWarning"),
            _env(**env),
            f"$_hipAllArches = @({listed})",
            f"$ROCmGfxArch = {repr(arch)}; $ROCmGpuLabel = 'x'; $ROCmGpuName = 'x'",
            INSTALL_PICK,
            '$TorchIndexPinned = [bool]"$env:UNSLOTH_TORCH_INDEX_URL$env:UNSLOTH_TORCH_INDEX_FAMILY".Trim()',
            "$HasROCm = $true; $SkipTorch = $false; $ROCmUnsupportedGfxArch = $null",
            "$TorchIndexUrl = 'https://download.pytorch.org/whl/cpu'",
            INSTALL_INDEX,
            'Write-Output "ARCH=$ROCmGfxArch"',
            'Write-Output "INDEX=$ROCmIndexUrl"',
            "Write-Output (\"SAID=\" + ($script:Said -join ' | '))",
        )
    )


@requires_pwsh
class TestInstallPs1:
    def test_van_gogh_alone_gets_cpu_torch_and_the_warning(self):
        kv = _install("gfx1033", ("gfx1033",))
        assert kv["ARCH"] == "gfx1033" and kv["INDEX"] == ""
        assert "computes incorrect results under ROCm -- installing CPU-only PyTorch" in kv["SAID"]
        assert "Override with UNSLOTH_TORCH_INDEX_URL" in kv["SAID"]

    def test_declared_van_gogh_gets_cpu_torch(self):
        kv = _install("gfx1033")
        assert kv["INDEX"] == ""

    def test_a_healthy_discrete_card_keeps_its_rocm_route(self):
        kv = _install("gfx1033", ("gfx1033", "gfx1201"))
        assert kv["ARCH"] == "gfx1201" and "whl-multi-arch" in kv["INDEX"]
        assert "computes incorrectly" in kv["SAID"]

    def test_a_mask_on_van_gogh_keeps_cpu(self):
        kv = _install("gfx1033", ("gfx1033",), HIP_VISIBLE_DEVICES = "0")
        assert kv["ARCH"] == "gfx1033" and kv["INDEX"] == ""

    def test_a_pin_skips_the_gate(self):
        kv = _install("gfx1033", ("gfx1033",), UNSLOTH_TORCH_INDEX_URL = _PIN)
        assert "computes incorrect" not in kv["SAID"]

    def test_other_rdna2_is_unchanged(self):
        kv = _install("gfx1030", ("gfx1030",))
        assert "whl-multi-arch" in kv["INDEX"] and "incorrect" not in kv["SAID"]


SETUP_INDEX = slice_between(
    SETUP_SRC,
    "# Also on a name-inferred gfx: the wheels bundle the runtime",
    "# A pinned gfx*/rocm index skips the reroute",
)
SETUP_MAPS = slice_between(SETUP_SRC, "# gfx1033 trains wrong under ROCm", "$MultiArchIndexBase")


def _setup(arch, **env):
    return _ps_kv(
        _script(
            COLLECT,
            _env(**env),
            SETUP_MAPS,
            '$MultiArchIndexBase = "https://repo.amd.com/rocm/whl-multi-arch"',
            '$MultiArchTag = "rocm7.14.0"; $MultiArchTorchVersion = "2.11.0"',
            '$MultiArchTorchvisionVersion = "0.26.0"; $MultiArchTorchaudioVersion = "2.11.0"',
            f"$ROCmGfxArch = {repr(arch)}; $script:ROCmMultiArch = $false",
            "$TorchIndexPinned = $false; $HasROCm = $true; $CuTag = 'cpu'; $ROCmIndexUrl = $null",
            SETUP_INDEX,
            'Write-Output "INDEX=$ROCmIndexUrl"',
            "Write-Output (\"SAID=\" + ($script:Said -join ' | '))",
        )
    )


@requires_pwsh
class TestSetupPs1:
    def test_van_gogh_gets_cpu_torch_and_the_warning(self):
        kv = _setup("gfx1033")
        assert kv["INDEX"] == ""
        assert "computes incorrect results under ROCm" in kv["SAID"]

    def test_install_ps1_already_warned(self):
        kv = _setup("gfx1033", SKIP_STUDIO_BASE = "1")
        assert kv["INDEX"] == "" and "incorrect" not in kv["SAID"]

    def test_other_rdna2_is_unchanged(self):
        assert "whl-multi-arch" in _setup("gfx1030")["INDEX"]


def test_both_installers_warn_with_the_same_words():
    a, b = _ps_copies("Write-RocmMiscomputingWarning")
    assert a == b
