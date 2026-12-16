# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""whisper.cpp is retired: its engine aliases are served by another engine.

Old frontends, MCP and API callers keep sending ``engine="gguf"``. With PyTorch the
same Whisper key runs on Transformers; without it the request runs llama.cpp's
Qwen3-ASR, then audio.cpp's, and only then reaches Transformers' "needs PyTorch" 501.
whisper-server is installed and healthy in every test here, and every path into it
raises, so nothing can quietly land on it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import HTTPException

import routes.inference as ri
from core.inference import stt_audiocpp_sidecar as audiocpp_module
from core.inference import stt_capabilities
from core.inference import stt_ggml_sidecar as ggml_module
from core.inference import stt_mtmd_sidecar as mtmd_module
from core.inference import stt_sidecar as stt_module
from core.inference.audio_cpp_models import DEFAULT_AUDIO_CPP_STT_MODEL
from core.inference.stt_ggml_sidecar import GgmlSttSidecar
from core.inference.stt_mtmd_sidecar import DEFAULT_MTMD_STT_MODEL
from core.inference.stt_sidecar import SttUnavailableError
from models.inference import SttLoadRequest, TranscribeSourceRequest

ALIASES = ("gguf", "ggml", "whisper_cpp", "whisper.cpp")


class _Sidecar:
    loaded_model = None
    device = None

    def __init__(self, engine, transcribed):
        self.engine = engine
        self.transcribed = transcribed

    def transcribe(self, _raw, model, _language, _fast, **_kwargs):
        self.transcribed.append((model, self.engine))
        return {"text": "hello"}

    def cancel_transcription(self, _cancel_event):
        return True


class _Host:
    def __init__(self, monkeypatch):
        self.loads: list = []
        self.transcribed: list = []
        self.downloads: list = []
        self.cancels: list = []
        self.unloads: list = []
        # engine -> resident model id, read by the unload's ``released`` answer.
        self.resident: dict = {}
        self._monkeypatch = monkeypatch
        self.pin(torch = True, audiocpp = True, mtmd = True)

    def pin(self, *, torch, audiocpp, mtmd):
        # The route caches only a positive PyTorch probe; drop it so each pin is read fresh.
        self._monkeypatch.setattr(ri, "_TRANSFORMERS_STT_READY", False)
        self._monkeypatch.setattr(stt_module, "is_available", lambda: torch)
        self._monkeypatch.setattr(audiocpp_module, "is_available", lambda: audiocpp)
        self._monkeypatch.setattr(mtmd_module, "is_available", lambda: mtmd)


def _whisper_cpp_must_not_run(*_args, **_kwargs):
    raise AssertionError("whisper.cpp is retired and must never be reached")


@pytest.fixture
def host(monkeypatch):
    state = _Host(monkeypatch)

    monkeypatch.setattr(ggml_module, "is_available", lambda: True)
    monkeypatch.setattr(GgmlSttSidecar, "load", _whisper_cpp_must_not_run)
    monkeypatch.setattr(GgmlSttSidecar, "transcribe", _whisper_cpp_must_not_run)
    monkeypatch.setattr(ggml_module, "start_model_download", _whisper_cpp_must_not_run)
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: False)
    monkeypatch.setattr(ri, "_prepare_runtime_fallback_checkpoint", lambda *_a: False)

    def load(
        model,
        engine,
        _cancel_event = None,
        device = None,
        **_kwargs,
    ):
        if engine == "gguf":
            _whisper_cpp_must_not_run()
        if engine == "transformers" and not stt_module.is_available():
            raise SttUnavailableError(
                "Speech-to-text needs PyTorch, Transformers, and PyAV. "
                "Run `unsloth studio update` to install them."
            )
        state.loads.append((model, engine))
        state.resident[engine] = model

    def unload(
        engines,
        expected_model = None,
        wait = True,
    ):
        state.unloads.append((engines, expected_model))
        for name in engines or list(state.resident):
            # The registry frees only the model the caller names.
            if expected_model is None or state.resident.get(name) == expected_model:
                state.resident.pop(name, None)
        return []

    monkeypatch.setattr(ri, "_stt_lifecycle", lambda: (load, unload))
    monkeypatch.setattr(ri, "_stt_sidecar_for", lambda engine: _Sidecar(engine, state.transcribed))
    monkeypatch.setattr(ri, "_stt_resident_model", lambda engine: state.resident.get(engine))

    def start_download(
        module,
        engine,
        model,
        _hf_token,
        _revision = None,
    ):
        state.downloads.append((module.__name__.rsplit(".", 1)[-1], engine, model))
        return "download-1"

    def cancel_download(module, engine, model, _download_id):
        state.cancels.append((module.__name__.rsplit(".", 1)[-1], engine, model))
        return {"downloading": False, "cancelled": True}

    monkeypatch.setattr(ri, "_start_account_stt_download", start_download)
    monkeypatch.setattr(ri, "_cancel_account_stt_download", cancel_download)
    monkeypatch.setattr(
        stt_module, "validate_remote_model", lambda model, hf_token = None: {"model": model}
    )
    for module in (stt_module, audiocpp_module, mtmd_module):
        monkeypatch.setattr(module, "download_status", lambda: {"downloading": True})
    return state


def _load(model, engine):
    return asyncio.run(ri.stt_load(SttLoadRequest(model = model, engine = engine), None, "tester"))


@pytest.mark.parametrize("alias", ALIASES)
def test_an_alias_loads_the_same_key_on_transformers(host, alias):
    _load("small", alias)
    assert host.loads == [("small", "transformers")]


@pytest.mark.parametrize("alias", ALIASES)
def test_an_alias_downloads_through_transformers(host, alias):
    _download("small", alias)
    assert host.downloads == [("stt_sidecar", "transformers", "small")]


def test_an_alias_cancel_is_scoped_to_its_mapped_model(host):
    _download("small", "gguf")
    asyncio.run(ri.stt_download_cancel(SttLoadRequest(model = "small", engine = "gguf"), "tester"))
    assert host.cancels == [("stt_sidecar", "transformers", "small")]


def test_without_pytorch_an_alias_cancel_names_the_llama_cpp_download(host):
    host.pin(torch = False, audiocpp = True, mtmd = True)
    asyncio.run(ri.stt_download_cancel(SttLoadRequest(model = "small", engine = "gguf"), "tester"))
    assert host.cancels == [("stt_mtmd_sidecar", "mtmd", DEFAULT_MTMD_STT_MODEL)]


def _unload(engine, model):
    response = asyncio.run(ri.stt_unload(engine = engine, model = model, current_subject = "tester"))
    return json.loads(response.body)


def test_an_alias_unload_frees_the_model_it_loaded(host):
    _load("small", "gguf")
    assert _unload("gguf", "small")["released"] is True
    assert host.unloads == [(["transformers"], "small")]
    assert host.resident == {}


def test_an_alias_unload_after_another_model_took_the_engine_says_so(host):
    # A gguf client loads small, then the app loads another model on Transformers.
    _load("small", "gguf")
    _load("large-v3-turbo", "transformers")
    body = _unload("gguf", "small")
    assert host.unloads == [(["transformers"], "small")]
    assert host.resident == {"transformers": "large-v3-turbo"}
    assert body["released"] is False


def test_without_pytorch_an_alias_unload_names_llama_cpp_qwen3_asr(host):
    host.pin(torch = False, audiocpp = True, mtmd = True)
    _load("small", "gguf")
    assert _unload("gguf", "small")["released"] is True
    assert host.unloads == [(["mtmd"], DEFAULT_MTMD_STT_MODEL)]


def _capabilities(model, engine, monkeypatch):
    seen = []

    def capabilities_for(model, engine):
        seen.append((model, engine))
        return {}

    monkeypatch.setattr(stt_capabilities, "capabilities_for", capabilities_for)
    asyncio.run(ri.stt_model_capabilities(model = model, engine = engine, current_subject = "tester"))
    return seen


def test_alias_capabilities_describe_the_engine_that_would_serve_it(host, monkeypatch):
    assert _capabilities("small", "gguf", monkeypatch) == [("small", "transformers")]
    host.pin(torch = False, audiocpp = True, mtmd = True)
    assert _capabilities("small", "whisper.cpp", monkeypatch) == [(DEFAULT_MTMD_STT_MODEL, "mtmd")]


def test_an_alias_transcribes_on_transformers(host):
    response = asyncio.run(ri._transcribe_audio_bytes(b"RIFFfake", "small", None, False, "gguf"))
    assert json.loads(response.body)["text"] == "hello"
    assert host.loads == [("small", "transformers")]
    assert host.transcribed == [("small", "transformers")]


def test_a_source_transcription_asks_transformers_for_capabilities(host, monkeypatch):
    seen = _stop_after_capabilities(monkeypatch)
    _transcribe_source("small", "gguf")
    assert seen == [("small", "transformers")]


def _stop_after_capabilities(monkeypatch):
    from core.inference import audio_inputs

    seen = []

    def capabilities_for(model, engine):
        seen.append((model, engine))
        return {"family": None, "timestamps": "unsupported", "speakers": False}

    def resolve_source(_source):
        raise audio_inputs.AudioInputError(404, "stop here")

    monkeypatch.setattr(stt_capabilities, "capabilities_for", capabilities_for)
    monkeypatch.setattr(audio_inputs, "resolve_source", resolve_source)
    return seen


def _transcribe_source(model, engine):
    body = TranscribeSourceRequest(source = {"input_id": "clip-1"}, model = model, engine = engine)
    with pytest.raises(HTTPException):
        asyncio.run(ri.transcribe_audio_source(body, "tester"))


def _download(model, engine):
    asyncio.run(
        ri.stt_download(
            SttLoadRequest(model = model, engine = engine), current_subject = "tester", hf_token = None
        )
    )


def test_without_pytorch_an_alias_runs_llama_cpp_qwen3_asr(host, monkeypatch):
    host.pin(torch = False, audiocpp = True, mtmd = True)
    _load("small", "gguf")
    asyncio.run(ri._transcribe_audio_bytes(b"RIFFfake", "large-v3", None, False, "gguf"))
    _download("small", "gguf")
    seen = _stop_after_capabilities(monkeypatch)
    _transcribe_source("small", "gguf")

    assert host.loads == [(DEFAULT_MTMD_STT_MODEL, "mtmd"), (DEFAULT_MTMD_STT_MODEL, "mtmd")]
    assert host.transcribed == [(DEFAULT_MTMD_STT_MODEL, "mtmd")]
    assert host.downloads == [("stt_mtmd_sidecar", "mtmd", DEFAULT_MTMD_STT_MODEL)]
    assert seen == [(DEFAULT_MTMD_STT_MODEL, "mtmd")]


def test_without_pytorch_or_llama_cpp_an_alias_runs_audio_cpp_qwen3_asr(host):
    host.pin(torch = False, audiocpp = True, mtmd = False)
    _load("small", "gguf")
    asyncio.run(ri._transcribe_audio_bytes(b"RIFFfake", "small", None, False, "gguf"))

    assert host.loads == [
        (DEFAULT_AUDIO_CPP_STT_MODEL, "audiocpp"),
        (DEFAULT_AUDIO_CPP_STT_MODEL, "audiocpp"),
    ]
    assert host.transcribed == [(DEFAULT_AUDIO_CPP_STT_MODEL, "audiocpp")]


def test_a_managed_account_is_checked_against_the_repo_that_runs(host, monkeypatch):
    host.pin(torch = False, audiocpp = True, mtmd = True)
    checked = []
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(ri.account_access, "require_model_access", checked.append)
    monkeypatch.setattr(ri.account_access, "resident_hidden", lambda *_a: False)
    monkeypatch.setattr(ri.account_access, "note_resident_account", lambda *_a: None)
    _load("small", "gguf")
    assert checked == ["unslothai/Qwen3-ASR-0.6B-GGUF"]


def test_with_no_engine_at_all_an_alias_reports_the_pytorch_501(host):
    host.pin(torch = False, audiocpp = False, mtmd = False)
    with pytest.raises(HTTPException) as raised:
        _load("small", "gguf")
    assert raised.value.status_code == 501
    assert "needs PyTorch" in raised.value.detail
    assert host.loads == []


def test_other_engines_are_unchanged(host):
    host.pin(torch = False, audiocpp = True, mtmd = True)
    # Transformers without PyTorch still answers 501 rather than rerouting.
    with pytest.raises(HTTPException) as raised:
        _load("small", "transformers")
    assert raised.value.status_code == 501
    _load("qwen3-asr-1.7b", "mtmd")
    _load("audio-cpp/audio.cpp-gguf/Qwen3-ASR-1.7B-GGUF", "audiocpp")
    assert host.loads == [
        ("qwen3-asr-1.7b", "mtmd"),
        ("audio-cpp/audio.cpp-gguf/Qwen3-ASR-1.7B-GGUF", "audiocpp"),
    ]


def test_the_pytorch_probe_runs_off_the_event_loop(host, monkeypatch):
    # The first probe imports PyTorch (seconds); on the loop it froze chat streams (#16783).
    import threading

    probed_on = []

    def is_available():
        probed_on.append(threading.current_thread() is threading.main_thread())
        return True

    monkeypatch.setattr(stt_module, "is_available", is_available)
    _load("small", "gguf")
    asyncio.run(ri._transcribe_audio_bytes(b"RIFFfake", "small", None, False, "gguf"))
    _download("small", "gguf")
    _unload("gguf", "small")
    # The fake registry load probes too, also from a worker thread.
    assert probed_on and not any(probed_on), probed_on


def test_only_a_positive_pytorch_probe_is_cached(monkeypatch):
    answers = iter([False, True, False])
    calls = []

    def is_available():
        calls.append(True)
        return next(answers)

    monkeypatch.setattr(ri, "_TRANSFORMERS_STT_READY", False)
    monkeypatch.setattr(stt_module, "is_available", is_available)
    assert ri._transformers_stt_available() is False
    # PyTorch installed while Unsloth Studio runs is found on the next probe, then kept.
    assert ri._transformers_stt_available() is True
    assert ri._transformers_stt_available() is True
    assert len(calls) == 2


@pytest.mark.parametrize("had_whisper_cpp_file", [True, False])
def test_an_alias_load_starts_the_transformers_download_it_now_needs(
    monkeypatch, had_whisper_cpp_file
):
    from core.inference.stt_sidecar import SttModelNotDownloadedError

    started = []
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: False)
    monkeypatch.setattr(ri.account_access, "account_scope", lambda: None)
    monkeypatch.setattr(ri, "_TRANSFORMERS_STT_READY", True)
    monkeypatch.setattr(stt_module, "is_model_downloaded", lambda _model: False)
    monkeypatch.setattr(
        ggml_module,
        "_cached_model_path",
        lambda _model: Path("/cache/whisper-small.bin") if had_whisper_cpp_file else None,
    )
    monkeypatch.setattr(
        stt_module, "start_model_download", lambda model, _token: started.append(model)
    )

    def not_downloaded(*_args, **_kwargs):
        raise SttModelNotDownloadedError("Whisper Small is not downloaded.")

    monkeypatch.setattr(ri, "_stt_lifecycle", lambda: (not_downloaded, lambda *a, **k: []))
    monkeypatch.setattr(ri, "_stt_sidecar_for", lambda engine: _Sidecar(engine, []))
    with pytest.raises(HTTPException) as raised:
        _load("small", "gguf")

    assert raised.value.status_code == 409
    # Only a model the user already had on whisper.cpp is fetched again on its own.
    assert started == (["small"] if had_whisper_cpp_file else [])
    assert ("started downloading" in raised.value.detail) is had_whisper_cpp_file


def test_an_unknown_engine_no_longer_suggests_gguf():
    with pytest.raises(HTTPException) as raised:
        ri._resolve_stt_engine("no-such-engine")
    assert raised.value.status_code == 422
    assert "'gguf'" not in raised.value.detail


@pytest.mark.parametrize(
    "torch,mtmd,audiocpp,serves_as",
    [
        (True, True, True, "transformers"),
        (False, True, True, "mtmd"),
        (False, False, True, "audiocpp"),
        (False, False, False, None),
    ],
)
def test_status_never_offers_whisper_cpp(monkeypatch, torch, mtmd, audiocpp, serves_as):
    monkeypatch.setattr(ri, "_TRANSFORMERS_STT_READY", False)
    monkeypatch.setattr(stt_module, "is_available", lambda *_a: torch)
    monkeypatch.setattr(mtmd_module, "is_available", lambda: mtmd)
    monkeypatch.setattr(audiocpp_module, "is_available", lambda: audiocpp)
    monkeypatch.setattr(ggml_module, "is_available", lambda: True)
    monkeypatch.setattr(
        ggml_module,
        "_cached_model_path",
        lambda model: Path("/cache/ggml.bin") if model == "small" else None,
    )
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: False)
    # Even a whisper-server model somehow still resident is never advertised, so no client
    # picks the retired engine as the one to poll.
    monkeypatch.setattr(GgmlSttSidecar, "loaded_model", property(lambda _self: "small"))
    monkeypatch.setattr(GgmlSttSidecar, "is_loading", lambda _self: True)

    body = json.loads(asyncio.run(ri.stt_status(model = None, current_subject = "owner")).body)
    gguf = body["gguf"]

    assert gguf["available"] is False
    assert gguf["loaded_model"] is None
    assert gguf["loading"] is False
    assert gguf["device"] is None
    assert gguf["models"] == []
    assert gguf["default_model"] is None
    # Its leftover files stay listed so they can be found and deleted.
    assert gguf["downloaded_models"] == ["small"]
    assert gguf["serves_as"] == serves_as
    # Kept so old clients still parse the block.
    assert {"loaded_model", "loading", "device", "keep_alive_seconds", "download"} <= set(gguf)


def test_the_whisper_update_route_is_inert(monkeypatch):
    from routes import whisper as whisper_route
    from utils import whisper_cpp_update

    monkeypatch.setattr(whisper_cpp_update, "get_update_status", _whisper_cpp_must_not_run)
    monkeypatch.setattr(
        whisper_route, "get_update_status", _whisper_cpp_must_not_run, raising = False
    )

    status = asyncio.run(
        whisper_route.whisper_update_status(force_refresh = True, current_subject = "owner")
    )

    assert status.supported is False
    assert status.update_available is False
    assert status.job.state == "idle"
