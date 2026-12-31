# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Documents read by a loaded NPU vision model, over the fake lemond from the NPU lifecycle tests."""

from __future__ import annotations

import base64
import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from core.inference import npu_backend as nb
from core.rag import captioner, embeddings, media, pdf_ocr

from .test_npu_backend import _requests, npu, pytestmark  # noqa: F401
from .test_rag_media_sources import _png
from .test_rag_ocr_fallback import _image_only_pdf, _ingest

_VISION, _TEXT = "gemma3-4b-FLM", "qwen3-it-4b-FLM"
_REPLY = f"Hello from {_VISION} on flm."


@pytest.fixture
def serve(npu, monkeypatch):  # noqa: F811
    from routes import inference

    monkeypatch.setenv(
        "FAKE_LEMOND_DOWNLOADED", json.dumps([_VISION, _TEXT, "Llama-3.2-1B-Instruct-NPU"])
    )
    monkeypatch.setenv("FAKE_LEMOND_ONNX", "1")
    monkeypatch.setattr(nb, "_backend", npu)
    monkeypatch.setattr(nb, "onnx_platform", lambda: True)
    monkeypatch.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(pdf_ocr, "local_ocr_configured", lambda: False)

    def load(model_id):
        npu.load(model_id)
        return npu

    return load


def _chats(npu) -> list[dict]:  # noqa: F811
    return [r["body"] for r in _requests(npu) if r["path"] == "/v1/chat/completions"]


def _text(conn, document) -> str:
    rows = conn.execute("SELECT text FROM chunks WHERE document_id=?", (document["id"],))
    return "\n".join(row["text"] for row in rows)


def test_scanned_pdf_is_read_one_page_at_a_time(serve, rag_conn, stub_embeddings, tmp_path):
    npu = serve(_VISION)  # noqa: F811
    _image_only_pdf(tmp_path / "scan.pdf", pages = 2)
    document = _ingest(rag_conn, "t1", "scan.pdf", tmp_path / "scan.pdf")

    assert (document["status"], document["error"]) == ("completed", None)
    assert _text(rag_conn, document).count(_REPLY) == 2
    assert captioner.vision_slots() == 1
    bodies = _chats(npu)
    assert len(bodies) == 2
    for body in bodies:
        assert (body["model"], body["stream"], body["think"]) == (_VISION, True, False)
        assert (body["max_tokens"], body["temperature"]) == (captioner.config.OCR_MAX_TOKENS, 0.0)
        prompt, image = body["messages"][0]["content"]
        assert prompt["text"] == captioner._OCR_PROMPT
        header, _, data = image["image_url"]["url"].partition(",")
        assert header == "data:image/png;base64"
        assert base64.b64decode(data).startswith(b"\x89PNG")


def test_uploaded_image_is_described(serve, rag_conn, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "media_embedding_possible", lambda *_a: False)
    serve(_VISION)
    _png(tmp_path / "photo.png")
    document = _ingest(rag_conn, "t1", "photo.png", tmp_path / "photo.png")
    assert (document["status"], document["error"]) == ("completed", None)
    assert _REPLY in _text(rag_conn, document)


@pytest.mark.parametrize("model_id", [_TEXT, "Llama-3.2-1B-Instruct-NPU"])
def test_npu_model_without_vision_is_not_asked(
    serve, rag_conn, stub_embeddings, monkeypatch, tmp_path, model_id
):
    monkeypatch.setattr(embeddings, "media_embedding_possible", lambda *_a: False)
    npu = serve(model_id)  # noqa: F811
    assert captioner.vision_endpoint() is None
    _image_only_pdf(tmp_path / "scan.pdf")
    _png(tmp_path / "photo.png")
    scan = _ingest(rag_conn, "t1", "scan.pdf", tmp_path / "scan.pdf")
    photo = _ingest(rag_conn, "t1", "photo.png", tmp_path / "photo.png")
    assert scan["status"] == photo["status"] == "failed"
    assert photo["error"] == media.NO_MEDIA_PATH_MESSAGE
    assert _chats(npu) == []


def test_onnx_model_labelled_vision_is_not_asked(serve, monkeypatch):
    npu = serve(_VISION)  # noqa: F811
    assert captioner.vision_endpoint() == (captioner._NPU, _VISION)
    monkeypatch.setattr(nb.NpuModel, "uses_flm", property(lambda self: False))
    assert npu.loaded_model.vision and captioner.vision_endpoint() is None


def test_a_switch_mid_document_does_not_reach_the_new_model(serve):
    npu = serve(_VISION)  # noqa: F811

    def switch(done, _total):
        if done == 1:
            npu.load(_TEXT)

    pages = captioner.ocr_pages({1: b"\x89PNG", 2: b"\x89PNG"}, on_progress = switch)
    assert pages == {1: _REPLY}
    assert [body["model"] for body in _chats(npu)] == [_VISION]


def test_a_switch_as_the_request_leaves_drops_the_new_models_answer(serve, monkeypatch):
    npu, real = serve(_VISION), httpx.stream  # noqa: F811

    def switched(method, url, *, json, headers, **kwargs):  # noqa: A002
        npu.load(_TEXT)
        # As flm_host does: the resident model answers, whatever the request named.
        now = npu.upstream()
        return real(
            method,
            f"{now.base_url}/chat/completions",
            json = {**json, "model": now.model},
            headers = {"Authorization": f"Bearer {now.api_key}"},
            **kwargs,
        )

    monkeypatch.setattr(httpx, "stream", switched)
    assert captioner.ocr_pages({1: b"\x89PNG"}) == {}
    assert [body["model"] for body in _chats(npu)] == [_TEXT]


def test_a_chat_waits_behind_one_image_only(serve, monkeypatch):
    """Two documents at once still leave one request in FastFlowLM's queue."""
    serve(_VISION)
    active, most, real = [], [], httpx.stream

    @contextmanager
    def counted(*args, **kwargs):
        active.append(1)
        most.append(len(active))
        try:
            with real(*args, **kwargs) as response:
                yield response
        finally:
            active.pop()

    monkeypatch.setattr(httpx, "stream", counted)
    pages = {number: b"\x89PNG" for number in range(1, 9)}
    threads = [threading.Thread(target = captioner.ocr_pages, args = (pages,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert (len(most), max(most)) == (32, 1)


@pytest.mark.parametrize(
    "reply, limit",
    [
        ('data: {"error": {"message": "image is corrupt"}}\n\n', 600.0),
        ('data: {"choices": [{"index": 0, "delta": {"content": "Tot"}}]}\n\n', 600.0),
        (": ping\n\n", -1.0),
    ],
)
def test_a_failed_read_fails_the_document_as_before(
    serve, rag_conn, stub_embeddings, monkeypatch, tmp_path, reply, limit
):
    serve(_VISION)
    asked = []

    @contextmanager
    def answer(method, url, **_kwargs):
        asked.append(url)
        yield httpx.Response(200, text = reply, request = httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", answer)
    monkeypatch.setattr(captioner, "_NPU_TIMEOUT_S", limit, raising = False)
    monkeypatch.setattr(captioner.config, "OCR_TIMEOUT_S", limit)
    _image_only_pdf(tmp_path / "scan.pdf")
    document = _ingest(rag_conn, "t1", "scan.pdf", tmp_path / "scan.pdf")
    assert (len(asked), document["status"]) == (1, "failed")
    assert document["error"] == str(pdf_ocr.unreadable_pages_error({1}, None))
