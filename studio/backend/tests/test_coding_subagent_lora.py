# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A request's own LoRA set (Mimir subagents send one each) reaches llama-server as load-order ids."""
from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.llama_cpp import LlamaCppBackend
from core.inference.llama_lora_request import LoraRequestError, resolve_lora_request

_LOADED = [
    {"id": 0, "path": "/loras/code-lora-f16.gguf"},
    {"id": 1, "path": "/loras/math-lora-f16.gguf"},
    {"id": 2, "path": "C:\\loras\\blender-lora-q8_0.gguf"},
]
_TOOL = {
    "type": "function",
    "function": {"name": "read_file", "description": "Read a file.",
                 "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
}


def test_names_map_to_load_order_and_every_other_adapter_is_off():
    assert resolve_lora_request([{"name": "math-lora-f16", "scale": 0.5}], _LOADED) == [
        {"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.5}, {"id": 2, "scale": 0.0},
    ]
    # Full path, file name and a Windows path's stem all name the same adapter; ids pass through.
    assert resolve_lora_request(
        [{"name": "/loras/code-lora-f16.gguf"}, {"name": "blender-lora-q8_0"}, {"id": 1, "scale": -0.25}], _LOADED,
    ) == [{"id": 0, "scale": 1.0}, {"id": 1, "scale": -0.25}, {"id": 2, "scale": 1.0}]
    assert resolve_lora_request([{"name": "MATH-LORA-F16"}], _LOADED)[1] == {"id": 1, "scale": 1.0}


def test_an_empty_set_is_the_plain_base_model_not_the_launch_scales():
    # llama-server reads [] as "launch scales"; Studio turns it into every adapter at 0.
    assert resolve_lora_request([], _LOADED) == [{"id": i, "scale": 0.0} for i in range(3)]
    assert resolve_lora_request([], []) is None


@pytest.mark.parametrize("requested, message", [
    ([{"name": "physics"}], "not loaded with this model. Loaded adapters: code-lora-f16, math-lora-f16, blender-lora-q8_0"),
    ([{"id": 7}], "id 7 is not loaded"),
    ([{"name": "math-lora-f16"}, {"id": 1}], "listed twice"),
    ([{"name": "math-lora-f16", "scale": "high"}], "finite number"),
    ([{"name": "math-lora-f16", "scale": float("inf")}], "finite number"),
    ([{"name": "math", "id": 1}], "exactly one"),
    ({"name": "math"}, "must be a list"),
])
def test_sets_this_server_cannot_honor_are_refused(requested, message):
    with pytest.raises(LoraRequestError, match = message.replace("(", r"\(")):
        resolve_lora_request(requested, _LOADED)


def test_two_adapters_sharing_a_stem_need_a_full_path():
    loaded = [{"id": 0, "path": "/a/lora.gguf"}, {"id": 1, "path": "/b/lora.gguf"}]
    with pytest.raises(LoraRequestError, match = "more than one"):
        resolve_lora_request([{"name": "lora"}], loaded)
    assert resolve_lora_request([{"name": "/b/lora.gguf"}], loaded)[1] == {"id": 1, "scale": 1.0}


def test_a_model_loaded_without_adapters_says_how_to_add_them():
    with pytest.raises(LoraRequestError, match = "Run settings"):
        resolve_lora_request([{"name": "math"}], [])


class _LiveProcess:
    pid = None
    returncode = None

    def poll(self):
        return None


def _backend(monkeypatch, payloads: list[dict], reads: list[int]) -> LlamaCppBackend:
    backend = LlamaCppBackend()
    backend._process = _LiveProcess()
    backend._healthy = True
    backend._port = 48861
    backend._effective_context_length = 4096
    backend._supports_tools = True
    backend._model_identifier = "unsloth/Qwen3-0.6B-GGUF"

    @contextlib.contextmanager
    def fake_stream(_client, _url, payload, _cancel, headers = None, first_token_deadline = None):
        payloads.append(copy.deepcopy(payload))
        chunks = [
            "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "ok"}}]}) + "\n",
            "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n",
            "data: [DONE]\n",
        ]
        yield SimpleNamespace(status_code = 200, chunks = chunks)

    def fake_get(url, **_kwargs):
        assert url.endswith("/lora-adapters")
        reads.append(1)
        return SimpleNamespace(
            raise_for_status = lambda: None,
            json = lambda: [{**entry, "scale": 1.0} for entry in _LOADED],
        )

    import core.inference.llama_cpp as llama_cpp
    monkeypatch.setattr(llama_cpp.httpx, "get", fake_get)
    monkeypatch.setattr(backend, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(backend, "_iter_text_cancellable",
                        lambda response, _e, first_token_deadline = None: iter(response.chunks))
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: 64)
    return backend


def _client(monkeypatch, backend):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_route
    from auth.authentication import get_current_subject
    from utils.api_errors import install_api_error_handlers

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/v1")
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _payload(**extra):
    from models.inference import ChatCompletionRequest

    return ChatCompletionRequest(messages = [{"role": "user", "content": "integrate x^2"}], **extra)


def test_the_passthrough_body_carries_the_set_as_ids(monkeypatch):
    from routes.inference import _build_openai_passthrough_body

    reads: list[int] = []
    backend = _backend(monkeypatch, [], reads)
    payload = _payload(tools = [_TOOL], lora = [{"name": "math-lora-f16", "scale": 0.75}])
    for _ in range(2):
        body = _build_openai_passthrough_body(payload, llama_backend = backend)
        assert body["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.75}, {"id": 2, "scale": 0.0}]
    # One /lora-adapters read per server process, not per request.
    assert len(reads) == 1
    # A new server process (a reload) reads again: ids follow its launch order.
    backend._process = _LiveProcess()
    _build_openai_passthrough_body(payload, llama_backend = backend)
    assert len(reads) == 2


def test_the_adapter_lookup_runs_off_the_event_loop(monkeypatch):
    import asyncio
    import threading

    from routes.inference import _build_openai_passthrough_body_async

    backend = _backend(monkeypatch, [], [])
    loop_thread: list = []
    lookups: list = []
    real = backend.loaded_lora_adapters
    monkeypatch.setattr(backend, "loaded_lora_adapters", lambda: lookups.append(threading.get_ident()) or real())

    async def build():
        loop_thread.append(threading.get_ident())
        return await _build_openai_passthrough_body_async(
            _payload(tools = [_TOOL], lora = [{"name": "code-lora-f16"}]), llama_backend = backend,
        )

    body = asyncio.run(build())
    assert body["lora"][0] == {"id": 0, "scale": 1.0}
    assert lookups and lookups[0] != loop_thread[0]


def test_a_request_without_a_set_keeps_the_launch_scales(monkeypatch):
    from routes.inference import _build_openai_passthrough_body

    reads: list[int] = []
    body = _build_openai_passthrough_body(_payload(tools = [_TOOL]), llama_backend = _backend(monkeypatch, [], reads))
    assert "lora" not in body and reads == []


def test_a_set_without_tools_still_takes_the_passthrough(monkeypatch):
    from routes.inference import _takes_tool_passthrough

    backend = _backend(monkeypatch, [], [])
    assert _takes_tool_passthrough(_payload(lora = []), backend)
    assert not _takes_tool_passthrough(_payload(), backend)


def test_an_adapter_the_model_was_not_loaded_with_is_a_400(monkeypatch):
    payloads: list[dict] = []
    client = _client(monkeypatch, _backend(monkeypatch, payloads, []))
    resp = client.post("/v1/chat/completions", json = {
        "messages": [{"role": "user", "content": "hi"}], "tools": [_TOOL], "stream": True,
        "lora": [{"name": "physics-lora"}],
    })
    assert resp.status_code == 400
    assert "physics-lora" in resp.text and "math-lora-f16" in resp.text
    assert payloads == []


def test_subagent_profiles_write_only_their_key_of_mimirs_settings(tmp_path):
    from core.coding_subagent_profiles import SubagentProfiles, read_profiles, write_profiles

    path = tmp_path / "agent" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"defaultModel": "qwen3-4b", "subagents": {"enabled": True, "profiles": {
        "stale": {"adapters": ["old"]}, "bad": {"adapters": "nope"},
    }}}))
    assert set(read_profiles(path).profiles) == {"stale"}
    saved = write_profiles(SubagentProfiles.model_validate({"profiles": {
        "math": {"adapters": [{"name": "math-lora", "scale": 0.5}]},
        "explore": {"adapters": []},
        "blender": {"model": "qwen3-4b"},
    }}), path)
    on_disk = json.loads(path.read_text())
    assert on_disk["defaultModel"] == "qwen3-4b" and on_disk["subagents"]["enabled"] is True
    assert on_disk["subagents"]["profiles"] == {
        "blender": {"model": "qwen3-4b"},
        "explore": {"adapters": []},
        "math": {"adapters": [{"name": "math-lora", "scale": 0.5}]},
    }
    assert saved.profiles["math"].adapters[0].scale == 0.5


@pytest.mark.parametrize("profiles", [
    {"Math": {}},
    {"math": {"adapters": [{"name": "a"}, {"name": "a"}]}},
    {"math": {"adapters": [{"name": "a", "scale": 99}]}},
    {"math": {"adapter": []}},
])
def test_subagent_profiles_refuse_what_mimir_would_skip(profiles):
    from pydantic import ValidationError

    from core.coding_subagent_profiles import SubagentProfiles

    with pytest.raises(ValidationError):
        SubagentProfiles.model_validate({"profiles": profiles})
