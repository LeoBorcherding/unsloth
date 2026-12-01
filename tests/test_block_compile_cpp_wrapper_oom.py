# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A block that runs out of memory in its C++ wrapper region goes back to the Python wrapper region and
training goes on, instead of the out of memory error ending the run (Colab L4, Gemma-2-2B QLoRA: the
auto switch at about step 490, then out of memory within 20 steps). CPU only: torch.compile is faked and
the module is loaded by file path."""

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")

# What the C++ wrapper raises when its allocation fails (it never becomes torch.OutOfMemoryError).
_AOTI_OOM = (
    "aoti_torch_empty_strided(2, int_array_48, int_array_23, cached_torch_dtype_bfloat16, "
    "cached_torch_device_type_cuda, 0, &buf48_handle) API call failed at main.cpp, line 2136"
)


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CPP_WRAPPER",
        "UNSLOTH_BLOCK_CPP_WRAPPER_AFTER",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS", "0")


def _load():
    spec = importlib.util.spec_from_file_location("_u_block_compile_cpp_oom", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod._install_cpp_wrapper_param_fix = lambda: True
    mod._cpp_wrapper_steps_left = lambda: 10**6
    mod._CPP_WRAPPER_REASON = None
    mod._CPP_WRAPPER_AFTER = 2
    return mod


def _fake_compile(calls, cpp_error, fail_on):
    """The C++ block region raises cpp_error on its fail_on-th call; every other region runs."""
    count = [0]

    def fake_compile(fn, **kwargs):
        cpp = bool((kwargs.get("options") or {}).get("cpp_wrapper"))
        probe = getattr(fn, "__name__", "") == "_cpp_wrapper_probe_fn"

        def compiled(*args, **kw):
            if cpp and not probe:
                count[0] += 1
                if count[0] == fail_on:
                    calls.append("cpp-oom")
                    raise cpp_error()
            calls.append("probe" if probe else "cpp" if cpp else "python")
            return fn(*args, **kw)

        return compiled

    return fake_compile


def _toy_layer(M):
    cls = type("ToyDecoderLayer", (torch.nn.Module,), {})

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.proj = torch.nn.Linear(8, 8)

    cls.__init__ = __init__
    cls.forward = lambda self, hidden_states, attention_mask = None: (
        self.proj(hidden_states) + hidden_states
    )
    M._wrap(cls, dict(M._COMPILE_OPTIONS))
    return cls, cls()


@pytest.mark.parametrize(
    "cpp_error",
    [lambda: RuntimeError(_AOTI_OOM), lambda: torch.OutOfMemoryError("CUDA out of memory")],
    ids = ["aoti_allocation", "torch_oom"],
)
@pytest.mark.parametrize("fail_on", [1, 3], ids = ["first_cpp_call", "later_cpp_call"])
def test_cpp_wrapper_oom_goes_back_to_the_python_wrapper(monkeypatch, capsys, cpp_error, fail_on):
    M = _load()
    calls = []
    monkeypatch.setattr(torch, "compile", _fake_compile(calls, cpp_error, fail_on))
    cls, layer = _toy_layer(M)
    for step in range(10):
        x = torch.randn(2, 4, 8, generator = torch.Generator().manual_seed(step), requires_grad = True)
        layer.zero_grad()
        out = layer(x)  # must not raise
        out.square().sum().backward()
        want = cls.forward._unsloth_block_original(layer, x.detach())
        torch.testing.assert_close(out.detach(), want.detach())
    assert calls.count("cpp-oom") == 1, calls
    after = calls[calls.index("cpp-oom") + 1 :]
    assert after and "cpp" not in after and set(after) <= {"python"}, calls
    # Back on the Python wrapper region, not demoted to the stock forward.
    assert layer.__dict__["_unsloth_block_mode"] != M._OFF
    assert "ran out of memory with Inductor's C++ wrapper" in capsys.readouterr().out


def test_python_wrapper_oom_still_raises(monkeypatch):
    """Only the C++ region falls back: an out of memory error on the Python wrapper is the caller's."""
    M = _load()
    M._CPP_WRAPPER_REASON = "off for this test"

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise torch.OutOfMemoryError("CUDA out of memory")

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    _, layer = _toy_layer(M)
    with pytest.raises(torch.OutOfMemoryError):
        layer(torch.randn(2, 4, 8))
