# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A respawn of a load rescued by the --fit on startup retry starts at that retry, not at the
--fit off launch that already crashed."""

from __future__ import annotations

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import GgufLoadIntent

from . import _sidecar_fit_helpers as h

ALLOC_FAIL = ("E ggml_vulkan: Device memory allocation of size 2147483648 failed.",)


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))


def _fit_off_crashes(i, cmd):
    return 1 if h.last(cmd, "--fit") == "off" else None


def _fit_on_serves(i, cmd):
    return h.last(cmd, "--fit") == "on"


def _full_offload_backend(tmp_path):
    backend, gguf = h.cuda_backend(tmp_path)
    backend._select_gpus = lambda *a, **k: ([0], False)  # planned full offload: --fit off
    return backend, gguf


def _without_port(cmd):
    i = cmd.index("--port")
    return cmd[:i] + cmd[i + 2 :]


def _dead(backend):
    """The served child died mid-session, as _respawn_if_dead finds it."""
    backend._process = None
    backend._healthy = False


def _load(
    backend,
    gguf,
    *,
    crash = _fit_off_crashes,
    recovery = False,
):
    _dead(backend)

    def run():
        return h.spawns(
            backend,
            gguf,
            healthy = _fit_on_serves if crash is _fit_off_crashes else (lambda i, cmd: True),
            crash = crash,
            stdout = lambda i, cmd: ALLOC_FAIL if crash(i, cmd) else (),
            n_ctx = 4096,
        )

    if not recovery:
        return run()
    with lc._automatic_recovery_load():
        return run()


def test_the_rescued_load_records_its_fit_on_retry(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    cmds = _load(backend, gguf)
    assert cmds.loaded
    assert [h.last(c, "--fit") for c in cmds] == ["off", "on"]
    assert backend._fit_on_retry_key is not None
    assert backend._replays_fit_on_retry(backend._last_load_intent) is False  # not a recovery


def test_a_respawn_starts_at_the_launch_that_held(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    first = _load(backend, gguf)
    respawn = _load(backend, gguf, recovery = True)
    assert respawn.loaded
    assert [h.last(c, "--fit") for c in respawn] == ["on"]
    # Same argv the first load's retry served with, so the drop of --load-mode none and the rest carry over.
    assert _without_port(respawn[0]) == _without_port(first[-1])
    assert backend._fit_on_retry_key is not None  # a second death replays it again


def test_a_user_reload_replans_from_scratch(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    _load(backend, gguf)
    again = _load(backend, gguf)
    assert [h.last(c, "--fit") for c in again] == ["off", "on"]


def test_a_load_that_held_at_fit_off_leaves_nothing_to_replay(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    _load(backend, gguf)
    clean = _load(backend, gguf, crash = lambda i, cmd: None)
    assert [h.last(c, "--fit") for c in clean] == ["off"]
    assert backend._fit_on_retry_key is None
    respawn = _load(backend, gguf, recovery = True, crash = lambda i, cmd: None)
    assert [h.last(c, "--fit") for c in respawn] == ["off"]


def test_another_load_does_not_inherit_the_replay(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    _load(backend, gguf)
    key = backend._fit_on_retry_key
    other = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
    with lc._automatic_recovery_load():
        assert backend._replays_fit_on_retry(other) is False
        assert backend._replays_fit_on_retry(key) is True


def test_unload_forgets_the_replay(tmp_path):
    backend, gguf = _full_offload_backend(tmp_path)
    _load(backend, gguf)
    backend.unload_model()
    assert backend._fit_on_retry_key is None
