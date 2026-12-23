# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto-compact on connections whose window is not in the model catalogue: a remote Unsloth Studio
saved as a Custom connection, and Ollama Cloud models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_auto_compaction import (  # noqa: E402
    _ServedWindowHandler,
    _fits,
    _long_chat,
    _proxy,
    _served,
    _truncations,
)


def _remote_studio(context_length: int = 8_192):
    # Unsloth Studio's /v1/models: the resident GGUF with the window it runs and its native one.
    return _served(
        models = [
            {
                "id": "unsloth/Qwen3-0.6B-GGUF",
                "object": "model",
                "owned_by": "unsloth-studio",
                "context_length": context_length,
                "max_context_length": 40_960,
                "native_context_length": 40_960,
                "loaded": True,
            }
        ]
    )


def test_a_custom_connection_to_a_remote_studio_compacts_to_the_window_it_runs():
    chunks, sent = _proxy(
        "custom",
        _long_chat(),
        handler = _remote_studio(),
        model = "unsloth/Qwen3-0.6B-GGUF",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) < len(_long_chat())
    assert sent["messages"][-1]["content"] == "latest question"
    assert _fits(sent, 8_192)
    [truncation] = _truncations(chunks)
    assert truncation["fits"] is True


def test_a_remote_studio_row_under_another_id_is_not_borrowed():
    chunks, sent = _proxy(
        "custom",
        _long_chat(),
        handler = _remote_studio(),
        model = "some-other-model",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


class _OllamaShowHandler(_ServedWindowHandler):
    show: dict = {}

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/show":
            return super().do_POST()
        length = int(self.headers.get("Content-Length") or 0)
        wanted = json.loads(self.rfile.read(length) or b"{}").get("model")
        body = self.show.get(wanted)
        status = 200 if body is not None else 404
        raw = json.dumps(body if body is not None else {"error": "not found"}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _ollama_with_show(show: dict, ps: list[dict] | None = None):
    handler = _served(ps = ps if ps is not None else [])
    return type("OllamaShow", (_OllamaShowHandler, handler), {"show": show})


def test_an_ollama_cloud_model_compacts_to_the_window_api_show_reports():
    # Ollama's daemon proxies a cloud model: /api/ps never lists it, /api/show names the remote.
    show = {
        "big:cloud": {
            "remote_model": "big",
            "remote_host": "https://ollama.com:443",
            "model_info": {"deepseek_v41.context_length": 8_192},
        }
    }
    chunks, sent = _proxy(
        "ollama",
        _long_chat(),
        handler = _ollama_with_show(show),
        model = "big:cloud",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) < len(_long_chat())
    assert _fits(sent, 8_192)
    assert len(_truncations(chunks)) == 1


def test_a_local_ollama_model_not_loaded_is_not_sized_from_its_native_window():
    # A local model's /api/show context_length is the trained maximum, not the num_ctx it loads with.
    show = {"qwen3:1.7b": {"model_info": {"qwen3.context_length": 8_192}}}
    chunks, sent = _proxy(
        "ollama",
        _long_chat(),
        handler = _ollama_with_show(show),
        model = "qwen3:1.7b",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


def test_an_unloaded_remote_studio_row_is_not_a_running_window():
    unloaded = _served(
        models = [
            {
                "id": "unsloth/Qwen3-0.6B-GGUF",
                "owned_by": "unsloth-studio",
                "loaded": False,
                "native_context_length": 8_192,
            }
        ]
    )
    chunks, sent = _proxy(
        "custom",
        _long_chat(),
        handler = unloaded,
        model = "unsloth/Qwen3-0.6B-GGUF",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) == len(_long_chat())
    assert _truncations(chunks) == []


def test_ollama_com_is_sized_from_api_show_without_asking_api_ps(monkeypatch):
    from core.inference import external_provider as ep

    # ollama.com answers /api/ps with 401 and lists no remote_host: the host itself says cloud.
    monkeypatch.setattr(ep, "_is_ollama_cloud", lambda base_url: True)
    show = {"deepseek-v4.1-flash": {"model_info": {"deepseek_v41.context_length": 8_192}}}
    handler = _ollama_with_show(show)
    chunks, sent = _proxy(
        "ollama",
        _long_chat(),
        handler = handler,
        model = "deepseek-v4.1-flash",
        context_overflow = "truncate_oldest",
        compaction_percent = 75,
    )
    assert len(sent["messages"]) < len(_long_chat())
    assert _fits(sent, 8_192)
    assert "/api/ps" not in handler.gets


def test_a_slow_listing_keeps_the_window_last_read(monkeypatch):
    import asyncio

    from core.inference import external_provider as ep

    monkeypatch.setattr(ep, "_SERVED_WINDOW_TTL_S", 0.0)
    ep._served_windows.clear()
    ep._last_served_windows.clear()
    client = ep.ExternalProviderClient(
        provider_type = "custom", base_url = "http://remote.invalid/v1", api_key = None
    )
    reads = iter([8_192, asyncio.TimeoutError()])

    async def read(model):
        value = next(reads)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(client, "_read_served_window", read)

    async def go():
        return [await client.served_context_window("m"), await client.served_context_window("m")]

    assert asyncio.run(go()) == [8_192, 8_192]
