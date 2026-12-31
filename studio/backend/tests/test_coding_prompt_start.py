# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import asyncio
import os
import stat
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
from starlette.requests import Request

from core import coding_prompt_start as prompt_start
from core.inference import chat_swap_kv, llama_cpp, llama_keepwarm
from models.inference import UnloadRequest
from routes import coding, inference
from utils import paths

TOOLS = [{"type": "function", "function": {"name": "shell", "parameters": {}}}]


def body(
    text = "hello",
    instructions = "Instructions",
    tools = TOOLS,
):
    return {
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": text},
        ],
        "tools": tools,
        "temperature": 0.7,
    }


@pytest.fixture
def backend(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(prompt_start, "_saved", {})
    monkeypatch.setattr(prompt_start, "_readings", {})
    monkeypatch.setattr(llama_keepwarm, "inference_in_flight", lambda: False)
    return SimpleNamespace(
        _gguf_path = "/models/a.gguf",
        is_loaded = True,
        _prompt_cache_off = lambda: False,
        _slot_tokens = lambda: {0: 0, 1: 0},
    )


@pytest.fixture
def server(monkeypatch):
    """Reads of the start, each held until `finish` is set."""
    held = SimpleNamespace(sent = [], started = asyncio.Event(), finish = asyncio.Event(), read = 0)

    async def post(backend, start):
        held.sent.append(start)
        held.started.set()
        await held.finish.wait()
        held.read += 1

    monkeypatch.setattr(prompt_start, "_post", post)
    return held


@pytest.mark.asyncio
async def test_a_loaded_model_reads_the_start_of_its_last_chat(
    monkeypatch, backend, server, tmp_path
):
    await prompt_start.read_ahead(backend)
    assert not server.sent, "no chat has used this model yet"
    await prompt_start.remember(backend, body())
    (saved,) = (tmp_path / "coding" / "prompt-starts").iterdir()
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(saved).st_mode) == 0o600
    assert "hello" not in saved.read_text()

    # As after a restart of the app.
    monkeypatch.setattr(prompt_start, "_saved", {})
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)
    assert server.sent == [{"messages": body()["messages"][:1], "tools": TOOLS}]
    server.finish.set()


@pytest.mark.asyncio
async def test_a_message_with_the_same_start_waits_for_all_of_it(backend, server):
    await prompt_start.remember(backend, body())
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)
    message = asyncio.create_task(prompt_start.settle(backend, body("another question")))
    await asyncio.sleep(0.05)
    assert not message.done()
    server.finish.set()
    await asyncio.wait_for(message, 5)
    assert server.read == 1 and not prompt_start.reading(backend)


@pytest.mark.asyncio
async def test_another_request_stops_the_read(monkeypatch, backend, server):
    await prompt_start.remember(backend, body())
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)
    await asyncio.wait_for(prompt_start.settle(backend, body(instructions = "Other")), 5)
    assert server.read == 0 and not prompt_start.reading(backend)

    # One that never asks, such as a message in Chat.
    monkeypatch.setattr(prompt_start, "_OTHER_REQUEST_GRACE_S", 0.1)
    monkeypatch.setattr(llama_keepwarm, "inference_in_flight", lambda: True)
    server.started.clear()
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)
    async with asyncio.timeout(5):
        while prompt_start.reading(backend):
            await asyncio.sleep(0.01)
    assert server.read == 0


@pytest.mark.asyncio
async def test_a_stopped_message_no_longer_keeps_the_read_going(monkeypatch, backend, server):
    monkeypatch.setattr(prompt_start, "_OTHER_REQUEST_GRACE_S", 0.1)
    monkeypatch.setattr(llama_keepwarm, "inference_in_flight", lambda: True)
    await prompt_start.remember(backend, body())
    await prompt_start.read_ahead(backend)
    messages = [asyncio.create_task(prompt_start.settle(backend, body())) for _ in range(2)]
    await asyncio.wait_for(server.started.wait(), 5)
    for message in messages:
        await asyncio.sleep(0.4)
        assert prompt_start.reading(backend), "a message still waits for it"
        message.cancel()
    async with asyncio.timeout(5):
        while prompt_start.reading(backend):
            await asyncio.sleep(0.01)
    assert server.read == 0


@pytest.mark.asyncio
async def test_a_model_that_goes_away_mid_read_leaves_nothing_behind(monkeypatch, backend, server):
    async def post(*_):
        server.started.set()
        await server.finish.wait()
        raise httpx.ReadError("llama-server was stopped")

    monkeypatch.setattr(prompt_start, "_post", post)
    await prompt_start.remember(backend, body())
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)
    message = asyncio.create_task(prompt_start.settle(backend, body()))
    await asyncio.sleep(0)
    server.finish.set()
    await asyncio.wait_for(message, 5)
    assert not prompt_start.reading(backend)
    # The next load reads again.
    server.started.clear()
    await prompt_start.read_ahead(backend)
    await asyncio.wait_for(server.started.wait(), 5)


@pytest.mark.asyncio
async def test_a_restored_conversation_is_not_replaced(backend, server):
    await prompt_start.remember(backend, body())
    backend._slot_tokens = lambda: {0: 9000}
    await prompt_start.read_ahead(backend)
    async with asyncio.timeout(5):
        while prompt_start.reading(backend):
            await asyncio.sleep(0.01)
    assert not server.sent


@pytest.fixture
def llama(monkeypatch, tmp_path, backend):
    """A loaded model that keeps its chat over an unload. `saves` lists what llama-server was asked."""
    from .test_active_generations import _stub_unload_backends
    from .test_llama_cpp_slot_resume import _Resp, _fake_disk, _resume_backend

    real = _resume_backend(tmp_path)
    real._model_identifier, real.saves = "org/a", []

    def save(url, **_):
        real.saves.append(url)
        return _Resp(200, {"n_saved": 0})

    _fake_disk(monkeypatch)
    monkeypatch.setattr(real, "_slot_tokens", backend._slot_tokens)
    monkeypatch.setattr(llama_cpp.httpx, "post", save)
    _stub_unload_backends(monkeypatch, llama = real, backend = None)
    monkeypatch.setattr(chat_swap_kv, "_keep_kv", lambda *_: True)
    monkeypatch.setattr(chat_swap_kv, "_unload_account", chat_swap_kv._account_id)
    monkeypatch.setattr(chat_swap_kv, "_switch_busy", lambda _: False)
    return real


async def eject(llama):
    await inference.unload_model(UnloadRequest(model_path = llama.model_identifier), "unsloth")
    assert not llama.is_loaded


async def switch(llama):
    """What every load does to the model it replaces."""
    await chat_swap_kv.save_chat_kv_before_unload(counted = True)
    await asyncio.to_thread(llama._kill_process)


@pytest.mark.asyncio
@pytest.mark.parametrize("unload", [eject, switch])
async def test_an_unload_does_not_wait_for_the_read(llama, server, unload):
    await prompt_start.remember(llama, body())
    await prompt_start.read_ahead(llama)
    await asyncio.wait_for(server.started.wait(), 5)
    await asyncio.wait_for(unload(llama), 10)
    assert not llama.saves, "llama-server answers a save once it has read everything"
    async with asyncio.timeout(5):
        while prompt_start.reading(llama):
            await asyncio.sleep(0.01)
    assert server.read == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("unload", [eject, switch])
async def test_an_unload_still_saves_a_restored_conversation(monkeypatch, llama, server, unload):
    checking, checked = threading.Event(), threading.Event()

    def slot_tokens():
        checking.set()
        checked.wait(5)
        return {0: 9000}

    monkeypatch.setattr(llama, "_slot_tokens", slot_tokens)
    await prompt_start.remember(llama, body())
    await prompt_start.read_ahead(llama)
    assert await asyncio.to_thread(checking.wait, 5)
    asyncio.get_running_loop().call_later(0.2, checked.set)
    await asyncio.wait_for(unload(llama), 10)
    assert len(llama.saves) == 1 and not server.sent


@pytest.mark.asyncio
async def test_models_side_by_side_each_read_their_own(backend, server):
    other = SimpleNamespace(**vars(backend))
    for model in (backend, other):
        await prompt_start.remember(model, body())
        await prompt_start.read_ahead(model)
    async with asyncio.timeout(5):
        while len(server.sent) < 2:
            await asyncio.sleep(0.01)
    prompt_start.stop(other)
    async with asyncio.timeout(5):
        while prompt_start.reading(other):
            await asyncio.sleep(0.01)
    assert prompt_start.reading(backend)
    server.finish.set()
    await asyncio.wait_for(prompt_start.settle(backend, body()), 5)
    assert server.read == 1


@pytest.mark.asyncio
async def test_only_a_chats_own_start_is_kept(backend, tmp_path):
    await prompt_start.remember(backend, body(tools = []))
    await prompt_start.remember(
        backend, body(instructions = "## ENVIRONMENT\n\n### YOUR ROLE\nReview the change")
    )
    assert not (tmp_path / "coding" / "prompt-starts").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", [False, True])
async def test_loading_from_the_code_page_reads_ahead_and_never_fails_the_load(monkeypatch, slow):
    read, ready = [], asyncio.Event()

    async def request_for(*_, **__):
        return SimpleNamespace(model_copy = lambda update: None)

    async def finish():
        await ready.wait()
        return "loaded"

    async def load(*_):
        if not slow:
            ready.set()
        return await inference._tunnel_safe_json(finish(), label = "Model load")

    async def read_ahead(backend):
        read.append(backend)
        raise OSError("llama-server went away")

    monkeypatch.setattr("core.coding_local_models.local_load_request", request_for)
    monkeypatch.setattr(inference, "load_model", load)
    monkeypatch.setattr(inference, "_model_key", lambda _: "org/a")
    monkeypatch.setattr(inference, "_TUNNEL_KEEPALIVE_AFTER_S", 0.05)
    monkeypatch.setattr(inference, "_loaded_satisfies", lambda _: ready.is_set())
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: "backend")
    monkeypatch.setattr(prompt_start, "read_ahead", read_ahead)
    result = await coding.browser_load_model(
        "local-a", coding.LocalModelLoad(load_request_id = "one"), Request({"type": "http"})
    )
    if slow:
        assert not read, "the answer comes before the model has loaded"
        ready.set()
        result = b"".join([chunk async for chunk in result.body_iterator]).decode()
    assert result.strip('"') == "loaded" and read == ["backend"]


@pytest.mark.asyncio
@pytest.mark.parametrize("from_code", [True, False])
async def test_a_message_through_the_route_waits_and_is_kept(
    monkeypatch, backend, server, from_code
):
    import json
    import threading

    from models.inference import ChatCompletionRequest, ChatMessage
    from .test_openai_tool_passthrough import _ConnectedRequest, _passthrough_backend

    llama, sent = _passthrough_backend(), []
    llama._gguf_path = backend._gguf_path

    async def send(_client, built_request, *_args, **_kwargs):
        sent.append(json.loads(built_request.content))
        return httpx.Response(200, content = b"")

    async def items(*_args, **_kwargs):
        yield "data: [DONE]"

    monkeypatch.setattr(inference, "_send_stream_with_preheader_cancel", send)
    monkeypatch.setattr(inference, "_aiter_llama_stream_items", items)
    monkeypatch.setattr(inference, "_sent_by_code", lambda _: from_code)

    async def ask():
        payload = ChatCompletionRequest(
            model = "default",
            messages = [
                ChatMessage(role = "system", content = "Instructions"),
                ChatMessage(role = "user", content = "hi"),
            ],
            stream = True,
            tools = TOOLS,
        )
        response = await inference._openai_passthrough_stream(
            _ConnectedRequest(), threading.Event(), llama, payload, "gguf", "chatcmpl-test"
        )
        return [chunk async for chunk in response.body_iterator]

    await asyncio.wait_for(ask(), 10)
    assert len(sent) == 1 and bool(prompt_start._saved) is from_code
    if not from_code:
        return
    llama.is_loaded, llama._prompt_cache_off, llama._slot_tokens = True, lambda: False, lambda: {}
    await prompt_start.read_ahead(llama)
    await asyncio.wait_for(server.started.wait(), 5)
    message = asyncio.create_task(ask())
    await asyncio.sleep(0.3)
    assert len(sent) == 1, "llama-server is still reading the start"
    server.finish.set()
    await asyncio.wait_for(message, 10)
    assert len(sent) == 2 and server.read == 1
