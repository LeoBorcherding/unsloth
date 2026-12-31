# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The idle unload setting frees an NPU chat model, and the next message loads it back as it was."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import llama_keepwarm as kw
from core.inference import npu_backend as nb
from models.inference import LoadRequest, UnloadRequest
from routes import inference as routes
from utils import openai_auto_switch_settings as settings

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "shell-script lemond stand-in")

_FAKE = Path(__file__).parent / "fixtures" / "fake_lemond.py"
MODEL = "lemonade:qwen3-0.6b-FLM"


@pytest.fixture
def npu(tmp_path, monkeypatch):
    binary = tmp_path / "bin" / "lemond"
    binary.parent.mkdir()
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{_FAKE}" "$@"\n', encoding = "utf-8")
    binary.chmod(0o755)
    installer = SimpleNamespace(
        installed_lemond = lambda root: binary, install = lambda root, cancel = None: binary
    )
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    monkeypatch.setattr(
        nb, "detect_amd_npu", lambda: {"present": True, "supported": True, "family": "XDNA2"}
    )
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM", "gemma3-4b-FLM"]')
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    monkeypatch.setattr(nb, "_backend", backend)
    monkeypatch.setattr(kw, "_inflight", 0)
    monkeypatch.setattr(kw, "_pending", 0)
    _set(monkeypatch)
    backend.enable()
    yield backend
    backend.shutdown()


def _set(
    monkeypatch,
    *,
    ttl = 0.05,
    api_only = False,
    auto_switch = False,
    override = None,
):
    monkeypatch.setattr(settings, "get_auto_unload_idle_seconds", lambda: ttl)
    monkeypatch.setattr(settings, "idle_unload_is_configured", lambda: ttl > 0)
    monkeypatch.setattr(settings, "get_auto_unload_api_only", lambda: api_only)
    monkeypatch.setattr(settings, "get_openai_auto_switch_enabled", lambda: auto_switch)
    monkeypatch.setattr(settings, "get_model_override", lambda model: dict(override or {}))


def _request():
    from starlette.requests import Request
    path = "/v1/chat/completions"
    return Request({"type": "http", "method": "POST", "path": path, "headers": []})


def _load(user_initiated = False, **fields):
    request = LoadRequest(model_path = MODEL, **fields)
    asyncio.run(
        routes.load_model_gated(request, _request(), "tester", user_initiated = user_initiated)
    )


def _message(model = MODEL, **kwargs):
    kwargs = {"serves_npu": True, **kwargs}
    asyncio.run(routes._maybe_auto_switch_model(model, _request(), "tester", **kwargs))


def _idle(until = None, run_for = 0.4):
    async def _drive():
        task = asyncio.create_task(kw.idle_unload_loop(poll_seconds = 0.02))
        end = time.monotonic() + (10 if until else run_for)
        while time.monotonic() < end and not (until and until()):
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions = True)

    asyncio.run(_drive())


def _unload_when_idle(npu):
    _idle(until = lambda: kw.get_last_unloaded_model() is not None)
    assert not npu.is_loaded


def _sent(npu, path):
    log = npu.root / "cache" / "requests.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    return [row["body"] for row in rows if row["path"] == path]


@pytest.mark.parametrize("auto_switch", [False, True])
@pytest.mark.parametrize("model", [MODEL, routes._RELOAD_ONLY_MODEL])
def test_an_idle_npu_model_unloads_and_the_next_message_loads_it_back(
    npu, monkeypatch, auto_switch, model
):
    _set(monkeypatch, auto_switch = auto_switch)
    _load(max_seq_length = 6144, npu_power_mode = "turbo", npu_prefill_chunk_len = 512)
    before = npu.resident()

    # Twice: the settings must survive a reload that no user asked for.
    for _ in range(2):
        _unload_when_idle(npu)
        _message(model)
        after = npu.resident()
        assert (after.model.model_path, after.context_length) == (MODEL, 6144)
        assert after.requested_context_length == 6144
        assert after.flm_args == before.flm_args == "--pmode turbo --prefill-chunk-len 512"
        assert kw.get_last_unloaded_model() is None
    assert _sent(npu, "/v1/unload") == [{"model_name": "qwen3-0.6b-FLM"}] * 2


def test_saved_settings_win_over_the_ones_the_model_had(npu, monkeypatch):
    _load(max_seq_length = 6144, npu_power_mode = "turbo")
    _unload_when_idle(npu)
    _set(monkeypatch, override = {"custom_context_length": 8192})
    _message()
    assert npu.resident().context_length == 8192
    assert npu.resident().flm_args == "--pmode turbo"


def test_a_saved_setting_reset_since_the_load_does_not_come_back(npu, monkeypatch):
    _set(monkeypatch, override = {"npu_power_mode": "turbo"})
    _load(max_seq_length = 6144, npu_power_mode = "turbo")
    _unload_when_idle(npu)
    _set(monkeypatch)
    _message()
    assert npu.resident().context_length == 6144
    assert npu.resident().flm_args is None


def test_a_running_reply_keeps_the_npu_model(npu, monkeypatch):
    _load()
    monkeypatch.setattr(kw, "_inflight", 1)
    _idle()
    assert npu.is_loaded and kw.get_last_unloaded_model() is None
    monkeypatch.setattr(kw, "_inflight", 0)
    _unload_when_idle(npu)


def test_api_only_spares_the_npu_model_a_user_loaded(npu, monkeypatch):
    _set(monkeypatch, api_only = True)
    _load(user_initiated = True)
    _idle()
    assert npu.is_loaded
    # The same model asked for by an API request is no longer the user's.
    _load(force_reload = True)
    _unload_when_idle(npu)


def test_idle_unload_off_keeps_the_npu_model(npu, monkeypatch):
    _set(monkeypatch, ttl = 0)
    _load()
    _idle()
    assert npu.is_loaded


def test_a_download_or_a_long_npu_operation_postpones_the_unload(npu):
    _load()
    npu._downloads = 1
    _idle()
    assert npu.is_loaded
    npu._downloads = 0

    held, release = threading.Event(), threading.Event()

    def _hold():
        with npu._lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target = _hold)
    thread.start()
    held.wait(30)
    try:
        _idle()
        assert npu.is_loaded and not kw._lifecycle_lock.locked()
    finally:
        release.set()
        thread.join()
    _unload_when_idle(npu)


def test_loading_restarts_the_idle_clock(npu, monkeypatch):
    _load()
    monkeypatch.setattr(kw, "_last_active", time.monotonic() - 3600)
    _load(force_reload = True)
    assert not kw._is_idle(60)


def test_a_failed_reload_can_be_tried_again(npu, monkeypatch):
    _load(max_seq_length = 6144)
    _unload_when_idle(npu)
    real = npu.load

    def _fail(*args, **kwargs):
        raise nb.NpuError("not enough memory")

    monkeypatch.setattr(npu, "load", _fail)
    with pytest.raises(HTTPException, match = "not enough memory"):
        _message()
    monkeypatch.setattr(npu, "load", real)
    _message()
    assert npu.resident().context_length == 6144


def test_a_cancelled_reload_is_not_undone_by_the_next_message(npu, monkeypatch):
    _load()
    _unload_when_idle(npu)
    monkeypatch.setattr(npu, "cancel_load", lambda model_id = None: True)
    asyncio.run(routes._unload_model_impl(UnloadRequest(model_path = MODEL), "tester"))
    assert kw.get_last_unloaded_model() is None


def test_a_manual_unload_is_not_undone_by_the_next_message(npu):
    _load()
    asyncio.run(routes._unload_model_impl(UnloadRequest(model_path = MODEL), "tester"))
    _idle(run_for = 0.1)
    with pytest.raises(HTTPException) as caught:
        _message()
    assert caught.value.status_code == 404 and not npu.is_loaded


def test_unloading_by_hand_after_an_idle_unload_is_not_undone(npu):
    _load()
    _unload_when_idle(npu)
    asyncio.run(routes._unload_model_impl(UnloadRequest(model_path = f"{MODEL}-other"), "tester"))
    assert kw.get_last_unloaded_model() is not None
    asyncio.run(routes._unload_model_impl(UnloadRequest(model_path = MODEL), "tester"))
    with pytest.raises(HTTPException) as caught:
        _message()
    assert caught.value.status_code == 404 and not npu.is_loaded


def test_a_request_the_npu_cannot_serve_does_not_load_it_back(npu):
    _load()
    _unload_when_idle(npu)
    _message(routes._RELOAD_ONLY_MODEL, serves_npu = False, gguf_only = True)
    with pytest.raises(HTTPException, match = "cannot read images"):
        _message(require_vision = True)
    assert not npu.is_loaded and kw.get_last_unloaded_model() is not None


def test_only_its_own_names_count_as_the_freed_npu_model():
    freed = (MODEL, None, MODEL)
    assert routes._names_freed_model(MODEL, freed)
    assert routes._names_freed_model("qwen3-0.6b-FLM", freed)
    assert not routes._names_freed_model("lemonade:gemma3-4b-FLM", freed)


def test_models_kept_beside_the_npu_model_are_freed_before_it(npu, monkeypatch):
    from core.inference import model_slots

    _load()
    order = []
    monkeypatch.setattr(
        model_slots, "unload_extra_models", lambda *a, **k: order.append(npu.is_loaded)
    )
    # Well past the limit, so both idle checks of one round agree.
    monkeypatch.setattr(kw, "_last_active", time.monotonic() - 3600)
    _unload_when_idle(npu)
    assert order[0] is True
