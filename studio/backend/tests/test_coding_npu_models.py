# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Code lists, loads, holds and releases AMD NPU models like any other local model, on a fake lemond."""

import asyncio
import json
import sys
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import coding_local_models as local
from core.inference import gpu_arbiter as arb
from core.inference import llama_keepwarm as kw
from core.inference import model_slots as slots
from core.inference import npu_backend as nb
from core.inference.lemonade_server import LemonadeUnavailable
from hub.services.models import account_access
from models.inference import UnloadRequest
from routes import inference as inf
from utils import multi_model_settings

from .test_coding_model_protection import (
    FakeLlama,
    FakeOrchestrator,
    admission,
    assert_protected,
    owners,
)
from .test_npu_backend import _returns_promptly, _wait_until, npu

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "shell-script lemond stand-in")

TOOLS, VISION = "lemonade:qwen3-it-4b-FLM", "lemonade:qwen3.8-mtp-27b-FLM"


@pytest.fixture
def ready(npu, monkeypatch):
    """An enabled NPU: two models that take tools and one that doesn't are downloaded."""
    downloaded = ["qwen3-it-4b-FLM", "qwen3.8-mtp-27b-FLM", "gemma3-4b-FLM"]
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", json.dumps(downloaded))
    monkeypatch.setattr(nb, "_backend", npu)
    monkeypatch.setattr(account_access, "managed_account", lambda: False)
    monkeypatch.setattr(account_access, "_resident_accounts", {})
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    monkeypatch.setattr(inf, "release_chat_gpu_claim", lambda: True)
    monkeypatch.setattr(nb, "_LIST_WAIT_S", 30.0, raising = False)
    monkeypatch.setattr(nb, "_FIRST_LIST_WAIT_S", 30.0, raising = False)
    npu.enable()
    return npu


@pytest.fixture
def studio_rows(monkeypatch):
    """Studio's own inventory, empty: only what the NPU adds is listed."""

    async def cached():
        return [], set()

    async def scanned():
        return SimpleNamespace(models = [])

    monkeypatch.setattr(local, "_cached_gguf_rows", cached)
    monkeypatch.setattr("hub.services.models.local_inventory.list_local_models_response", scanned)


def _choices():
    return [local.local_choice(row) for row in asyncio.run(local.downloaded_rows())]


def _load(npu, path):
    npu.load(path.removeprefix(nb.MODEL_PREFIX))


def test_code_lists_the_downloaded_npu_models_that_take_tools(ready, studio_rows, monkeypatch):
    repos = {"qwen3.8-mtp:27b": ("FastFlowLM/Qwen3.8-27B-MTP-NPU2", None)}
    monkeypatch.setattr(nb, "read_model_repo", lambda _, tag: repos.get(tag, (None, None)))
    choices = {choice["api_model"]: choice for choice in _choices()}
    assert set(choices) == {TOOLS, VISION}
    assert choices[VISION]["name"] == "Qwen3.8-27B-MTP-NPU2"
    assert choices[VISION]["supports_vision"] and not choices[TOOLS]["supports_vision"]
    assert choices[TOOLS]["name"] == "qwen3-it-4b-FLM"
    off = {"thinking": False, "toggle": False, "levels": [], "preserve": None}
    assert choices[TOOLS]["reasoning"] == off
    assert choices[VISION]["reasoning"] == {**off, "thinking": True, "toggle": True}
    row = next(r for r in asyncio.run(local.model_inventory()) if r["group"] == TOOLS)
    # The picker names an NPU row by its path alone, with no quant.
    assert row["quant"] is None and not row["is_gguf"] and not row["is_lora"]


@pytest.mark.parametrize("why", ["no NPU", "never enabled", "managed account"])
def test_listing_never_starts_the_runtime_where_the_npu_is_not_usable(
    npu, studio_rows, monkeypatch, why
):
    monkeypatch.setattr(nb, "_backend", npu)
    monkeypatch.setattr(account_access, "managed_account", lambda: why == "managed account")
    if why == "no NPU":
        monkeypatch.setattr(nb, "detect_amd_npu", lambda: {"present": False, "supported": False})
    if why == "managed account":
        npu.enable()
        npu.shutdown()
    assert _choices() == []
    assert npu._server is None


def test_a_running_load_neither_blocks_nor_empties_the_list(ready, studio_rows, monkeypatch):
    before = _choices()
    assert before
    release = threading.Event()
    monkeypatch.setattr(ready, "_model", lambda model_id: release.wait(30) and None)

    def load():
        with pytest.raises(Exception):
            ready.load("qwen3-it-4b-FLM")

    thread = threading.Thread(target = load, daemon = True)
    thread.start()
    try:
        _wait_until(lambda: ready.loading_model is not None)
        monkeypatch.setattr(nb, "_LIST_WAIT_S", 0.05, raising = False)
        started = time.monotonic()
        assert _choices() == before
        assert time.monotonic() - started < 10
    finally:
        release.set()
        thread.join(timeout = 10)


def test_a_slow_list_does_not_hold_up_an_unload(ready, monkeypatch):
    _load(ready, TOOLS)
    reading, release = threading.Event(), threading.Event()

    def slow():
        reading.set()
        release.wait(60)
        return []

    monkeypatch.setattr(ready, "_rows", slow)
    thread = threading.Thread(target = ready.ready_models, daemon = True)
    thread.start()
    try:
        assert reading.wait(30)
        _returns_promptly(ready.unload)
        assert ready.loaded_model is None
    finally:
        release.set()
        thread.join(timeout = 10)


def test_a_slow_list_does_not_hold_up_a_message(ready, studio_rows, monkeypatch):
    before, rows = _choices(), ready._rows
    reads, release = [], threading.Event()

    def slow():
        reads.append(1)
        release.wait(60)
        return [row for row in rows() if row["id"] == "qwen3-it-4b-FLM"]

    monkeypatch.setattr(ready, "_rows", slow)
    monkeypatch.setattr(nb, "_LIST_WAIT_S", 0.05)
    seen = []
    try:
        for _ in range(3):
            _returns_promptly(lambda: seen.append(_choices()))
        assert seen == [before] * 3 and reads == [1]
    finally:
        release.set()
    _wait_until(lambda: [choice["api_model"] for choice in _choices()] == [TOOLS])


@pytest.mark.parametrize("stage", ["_rows", "_ensure_running"])
def test_a_slow_first_list_is_cut_short_except_for_the_model_it_would_show(
    ready, studio_rows, monkeypatch, stage
):
    known = {choice["api_model"]: choice["id"] for choice in _choices()}
    ready._listed, stalled, release = None, getattr(ready, stage), threading.Event()

    def slow():
        with ready._lock if stage == "_ensure_running" else nullcontext():
            release.wait(60)
            return stalled()

    monkeypatch.setattr(ready, stage, slow)
    monkeypatch.setattr(nb, "_LIST_WAIT_S", 0.05)
    monkeypatch.setattr(nb, "_FIRST_LIST_WAIT_S", 0.05, raising = False)
    seen, found = [], []
    picked = threading.Thread(
        target = lambda: found.append(asyncio.run(local.resolve_local_choice(known[TOOLS]))),
        daemon = True,
    )
    try:
        for _ in range(3):
            _returns_promptly(lambda: seen.append(_choices()))
        assert seen == [[]] * 3
        picked.start()
        picked.join(timeout = 0.5)
        assert picked.is_alive()
    finally:
        release.set()
    picked.join(timeout = 30)
    assert [row.id for row in found] == [TOOLS]
    assert {choice["api_model"] for choice in _choices()} == set(known)


def test_a_failing_runtime_keeps_the_last_list_and_is_not_retried_at_once(
    ready, studio_rows, monkeypatch
):
    before, calls = _choices(), []

    def fail():
        calls.append(1)
        raise LemonadeUnavailable("lemond is gone")

    monkeypatch.setattr(ready, "catalog", fail)
    assert _choices() == before and _choices() == before
    assert calls == [1]


@pytest.mark.parametrize(
    "folder, label",
    [("run-7/npu-q4nx", "run-7"), ("my-model", "my-model"), ("npu-q4nx", "local-id")],
)
def test_a_converted_model_is_named_after_its_export_folder(folder, label):
    model = nb.NpuModel(
        id = "local-id",
        checkpoint = "local-x:q4nx",
        size_gb = None,
        downloaded = True,
        labels = ("chat",),
        max_context_length = None,
        local = {"folder": folder, "base": None, "problem": None},
    )
    assert model.label == label


def test_npu_run_settings_reach_the_load(ready, studio_rows, monkeypatch):
    from models.model_load_config import ModelLoadConfig
    from utils import openai_auto_switch_settings as settings

    saved = {"custom_context_length": 16384, "npu_power_mode": "turbo"}
    monkeypatch.setattr(
        settings, "get_model_override", lambda key: dict(saved) if key == TOOLS else {}
    )
    identifier = next(c["id"] for c in _choices() if c["api_model"] == TOOLS)
    request = asyncio.run(local.local_load_request(identifier))
    assert (request.model_path, request.gguf_variant) == (TOOLS, None)
    assert (request.max_seq_length, request.npu_power_mode) == (16384, "turbo")
    config = ModelLoadConfig(custom_context_length = 8192, npu_prefill_chunk_len = 512)
    request = asyncio.run(local.local_load_request(identifier, config = config))
    assert (request.max_seq_length, request.npu_prefill_chunk_len) == (8192, 512)


def test_a_loaded_npu_model_is_borrowed_held_and_released(ready, admission):
    primary, _, acquire = admission
    primary.is_loaded = primary.is_active = False
    _load(ready, TOOLS)
    hold = acquire(TOOLS)
    assert hold.backend is ready and hold.slot is None
    assert acquire(TOOLS, token = "second").backend is ready

    assert_protected(ready.unload)
    assert_protected(lambda: _load(ready, VISION))
    assert_protected(ready.enable)
    request = UnloadRequest(model_path = TOOLS, force_cancel_active = True)
    assert_protected(lambda: asyncio.run(inf.unload_model(request, "subject")))
    assert_protected(lambda: acquire(VISION, token = "other"))
    assert ready.loaded_model.model_path == TOOLS

    assert kw.release_coding_model("owner")
    assert_protected(ready.unload)
    assert kw.release_coding_model("second")
    assert ready.unload() == TOOLS and kw.coding_model_protection_count() == 0


def test_an_unloaded_npu_model_loads_and_is_held(ready, admission):
    primary, _, acquire = admission
    primary.is_loaded = primary.is_active = False
    assert acquire(TOOLS).backend is ready
    assert ready.loaded_model.model_path == TOOLS
    assert_protected(ready.unload)


@pytest.fixture
def switching(ready, admission, monkeypatch):
    """GGUF loads are faked; NPU loads run for real against the fake lemond."""
    primary, _, acquire = admission

    async def unload_llama(llama):
        if llama.is_loaded:
            llama.unload_model()

    real = inf._run_tracked_load_model_impl

    async def load(request, fastapi_request, subject, **kwargs):
        if nb.is_npu_model_path(request.model_path):
            return await real(request, fastapi_request, subject, **kwargs)
        kwargs["on_reload_confirmed"](cancel = True)
        await inf._unload_npu_before_local_load()
        primary.model_identifier, primary.hf_variant = request.model_path, request.gguf_variant
        primary.is_loaded = primary.is_active = True

    monkeypatch.setattr(inf, "_unload_llama_before_standard_load", unload_llama)
    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", load)
    return ready, primary, acquire


def test_code_switches_between_npu_and_gguf_models(switching):
    npu, primary, acquire = switching
    assert acquire(TOOLS, token = "1").backend is npu
    assert primary.calls == ["unload"] and not primary.is_loaded
    kw.release_coding_model("1")
    assert acquire(VISION, token = "2").backend is npu
    assert npu.loaded_model.model_path == VISION
    kw.release_coding_model("2")
    assert acquire("org/B:Q4_K_M", token = "3").backend is primary
    assert npu.loaded_model is None and primary.is_loaded


def test_keep_models_loaded_leaves_the_gguf_beside_the_npu_model(switching, monkeypatch):
    npu, primary, acquire = switching
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "always")
    monkeypatch.setattr(inf, "register_serving_backend", lambda _: None)
    monkeypatch.setattr(inf, "LlamaCppBackend", lambda: FakeLlama(None))
    monkeypatch.setattr(inf, "InferenceOrchestrator", FakeOrchestrator)
    assert acquire(TOOLS, token = "1").backend is npu
    assert primary.is_loaded and primary.calls == []
    assert [slot.llama for slot in slots.slots] == [primary]
    kw.release_coding_model("1")
    # The kept GGUF is on the GPU, so another NPU model may still replace this one.
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "off")
    assert acquire(VISION, token = "2").backend is npu
    assert primary.is_loaded
    # And Code can borrow the kept GGUF while the NPU model stays held.
    hold = acquire("org/A:Q4_K_M", token = "3")
    assert hold.backend is primary and hold.slot is slots.slots[0]


def test_an_image_model_on_the_gpu_does_not_block_an_npu_model(switching, monkeypatch):
    npu, primary, acquire = switching
    primary.is_loaded = primary.is_active = False
    monkeypatch.setattr(arb, "_owner", "diffusion")
    assert acquire(TOOLS).backend is npu


@pytest.mark.parametrize("requested", ["org/B:Q4_K_M", VISION])
def test_a_load_waits_for_an_npu_load_already_running(switching, monkeypatch, requested):
    npu, primary, acquire = switching
    primary.is_loaded = primary.is_active = False
    monkeypatch.setattr(npu, "_loading", "qwen3-it-4b-FLM")
    with pytest.raises(HTTPException) as error:
        acquire(requested)
    assert error.value.detail["error"] == "coding_model_busy"
    assert "loading another model" in error.value.detail["message"]


def test_always_says_which_model_stays_loaded(switching, monkeypatch):
    npu, primary, acquire = switching
    refusal = arb.refusal_for([{"kind": "chat", "model": "qwen3-it-4b-FLM"}])

    async def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(inf, "_run_tracked_load_model_impl", refuse)
    with pytest.raises(HTTPException) as error:
        acquire("org/B:Q4_K_M")
    assert error.value.status_code == 409 and "qwen3-it-4b-FLM" in error.value.detail


def test_state_and_commit_messages_see_the_loaded_npu_model(
    ready, admission, studio_rows, monkeypatch
):
    from core import coding_commit_message as commit

    monkeypatch.setattr(local, "_status_targets", type(local._status_targets)())
    identifier = next(c["id"] for c in _choices() if c["api_model"] == VISION)
    assert not asyncio.run(local.local_model_state(identifier, "subject"))["loaded"]
    assert asyncio.run(commit.loaded_model(identifier, "subject")) is None
    _load(ready, VISION)
    state = asyncio.run(local.local_model_state(identifier, "subject"))
    assert state["loaded"] and state["status"]["is_npu"]
    # What the picker matches a resident by.
    assert state["status"]["serving_checkpoints"] == [VISION]
    assert asyncio.run(commit.loaded_model(identifier, "subject")) == VISION
    entry = next(
        m for m in asyncio.run(local.local_catalog("subject"))["models"] if m["api_model"] == VISION
    )
    assert entry["context_length"] == ready.loaded_context_length
    assert entry["reasoning"]["toggle"] and entry["supports_vision"]
