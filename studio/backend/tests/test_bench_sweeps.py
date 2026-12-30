# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from types import SimpleNamespace

import pytest

from core.inference import bench_sweeps, engine_install, managed_engine
from core.inference.engine_specs import Launch, managed_engine_ids, managed_server_engines
from models.inference import LoadRequest


def _status(**fields):
    return SimpleNamespace(
        **{"active_model": "org/model", "is_gguf": False, "engine": "auto", **fields}
    )


def _fields(
    status,
    entry = None,
    **kw,
):
    offer = bench_sweeps.offered(status, entry or {}, **kw)
    return {sweep["field"]: sweep["values"] for sweep in offer["sweeps"]}


@pytest.fixture
def stack(monkeypatch):
    def use(
        precisions,
        version = None,
        quantized = False,
    ):
        monkeypatch.setattr(engine_install, "profile", lambda engine: {"precisions": precisions})
        monkeypatch.setattr(engine_install, "installed", lambda engine: {"version": version})
        monkeypatch.setattr(bench_sweeps, "stored_quantized", lambda model: quantized)

    return use


def test_every_managed_engine_answers_under_its_registry_name(stack):
    stack(("auto", "bf16"))
    for engine in managed_engine_ids():
        offer = bench_sweeps.offered(_status(engine = engine), {})
        assert (offer["engine"], offer["name"]) == (engine, engine_install.ENGINE_NAMES[engine])


def test_every_offered_value_is_one_the_load_route_takes():
    declared = [
        *bench_sweeps.STACK_BENCH_SWEEPS,
        *bench_sweeps.NPU_BENCH_SWEEPS,
        *bench_sweeps.MLX_BENCH_SWEEPS,
        *bench_sweeps.DEFAULT_BENCH_SWEEPS,
        *(s for server in managed_server_engines().values() for s in server.bench_sweeps),
    ]
    for field, values in declared:
        for value in values or (4096,):
            assert getattr(LoadRequest(model_path = "org/model", **{field: value}), field) == value


def test_llama_cpp_and_an_empty_server_offer_nothing():
    for status in (_status(is_gguf = True), _status(active_model = None)):
        assert bench_sweeps.offered(status, {}) == {"engine": None, "name": None, "sweeps": []}


def test_precision_follows_the_profile_the_checkpoint_and_the_installed_version(stack):
    every = ("auto", "bf16", "fp16", "int4", "int8", "fp8")
    stack(every)
    assert _fields(_status(engine = "vllm"))["engine_precision"] == [
        "auto",
        "bf16",
        "fp16",
        "fp8",
        "int8",
        "int4",
    ]
    stack(every, version = "0.5.20")
    assert _fields(_status(engine = "sglang"))["engine_precision"] == ["auto", "bf16", "fp16", "fp8"]
    stack(every, quantized = True)
    assert "engine_precision" not in _fields(_status(engine = "vllm"))


def test_strata_declares_only_what_its_command_line_takes():
    from core.inference.engine_specs import server_engine
    fields = dict(server_engine("strata").bench_sweeps)
    assert set(fields) == {"engine_mtp", "engine_parallel_requests", "max_seq_length"}


def test_exllama_sweeps_only_the_context_its_command_line_takes(tmp_path):
    from core.inference.engine_specs import server_engine

    server = server_engine("tabbyapi")
    assert server.bench_sweeps == (("max_seq_length", None),)

    def argv(context):
        work = tmp_path / str(context)
        work.mkdir()
        launch = Launch(tmp_path, str(tmp_path / "m"), "m", 1, "k", context, [0], work)
        return [str(arg) for arg in server.command(launch).argv]

    assert argv(4096) != argv(8192)


def test_npu_sweeps_need_fastflowlm():
    npu = _status(is_npu = True)
    assert list(_fields(npu, npu_flm = True)) == ["npu_power_mode", "max_seq_length"]
    assert _fields(npu) == {}


def test_mlx_leaves_out_what_this_model_cannot_do():
    mlx = _status(is_mlx = True)
    assert list(_fields(mlx)) == ["speculative_type", "mlx_kv_quant", "n_parallel"]
    assert list(_fields(mlx, {"base_model": "org/base", "can_batch": False})) == ["mlx_kv_quant"]


def test_the_default_loader_compares_4bit_only_where_the_request_decides_it(monkeypatch):
    from utils import hardware, transformers_version
    from utils.hardware import DeviceType

    monkeypatch.setattr(hardware, "get_device", lambda: DeviceType.CUDA)
    monkeypatch.setattr(transformers_version, "latest_tier_forces_16bit", lambda model: False)
    for quantized, entry, expected in (
        (False, {}, {"load_in_4bit": [True, False]}),
        (True, {}, {}),
        (None, {}, {}),
        (False, {"base_model": "org/base"}, {}),
    ):
        monkeypatch.setattr(bench_sweeps, "stored_quantized", lambda model, q = quantized: q)
        assert _fields(_status(), entry) == expected
    monkeypatch.setattr(bench_sweeps, "stored_quantized", lambda model: False)
    monkeypatch.setattr(hardware, "get_device", lambda: DeviceType.CPU)
    assert _fields(_status()) == {}


def test_a_model_that_needed_code_approval_is_not_reloaded(stack):
    stack(("auto", "bf16"))
    assert _fields(_status(engine = "vllm", requires_trust_remote_code = True)) == {}


def test_a_stored_quantization_is_read_from_the_checkpoint(tmp_path):
    config = tmp_path / "config.json"
    for body, expected in (
        ({}, False),
        ({"quantization_config": {"quant_method": "awq"}}, True),
        ({"text_config": {"quantization_config": {"bits": 4}}}, True),
    ):
        config.write_text(json.dumps(body))
        assert bench_sweeps.stored_quantized(str(tmp_path)) is expected
    config.write_text("not json")
    assert bench_sweeps.stored_quantized(str(tmp_path)) is None


def test_only_engines_that_can_load_here_get_a_tab(monkeypatch):
    from utils import hardware
    from utils.hardware import DeviceType

    rows = {
        "vllm": {"installed": True},
        "sglang": {"installed": False},
        "strata": {"installed": True, "unsupported_reason": "No build for this GPU."},
        "tabbyapi": {
            "installed": True,
            "unsupported_reason": "Checking for a supported NVIDIA GPU.",
        },
    }
    monkeypatch.setattr(
        engine_install,
        "status",
        lambda engine: {"name": engine, "formats": ["safetensors"], **rows.get(engine, {})},
    )

    def tabs(device, npu = False):
        monkeypatch.setattr(hardware, "get_device", lambda: device)
        found = bench_sweeps.available(npu)
        assert found["checking"] is True
        return [row["engine"] for row in found["engines"]]

    assert tabs(DeviceType.CUDA) == ["llama.cpp", "vllm", "transformers"]
    assert tabs(DeviceType.MLX) == ["llama.cpp", "vllm", "mlx"]
    assert tabs(DeviceType.CPU, npu = True) == ["llama.cpp", "vllm", "npu"]


def test_a_tab_offers_its_sweeps_before_its_engine_has_a_model(stack):
    stack(("auto", "bf16"))
    for engine in managed_engine_ids():
        there = bench_sweeps.offered_on(engine, "org/model")
        assert there == {**bench_sweeps.offered(_status(engine = engine), {}), "readable": True}
        assert bench_sweeps.offered_on(engine, None)["sweeps"] == there["sweeps"]
    assert bench_sweeps.offered_on("llama.cpp", "org/model")["engine"] is None
    assert bench_sweeps.offered_on("npu", None)["sweeps"] == []


def test_every_status_maps_to_the_tab_that_lists_its_engine():
    for fields, tab in (
        ({"is_gguf": True}, "llama.cpp"),
        ({"engine": "strata"}, "strata"),
        ({"is_mlx": True}, "mlx"),
        ({"is_npu": True}, "npu"),
        ({}, "transformers"),
        ({"active_model": None}, None),
    ):
        assert bench_sweeps.tab_of(_status(**fields)) == tab


def test_an_offer_carries_the_checkpoints_own_context_window(tmp_path):
    config = tmp_path / "config.json"
    model = str(tmp_path)
    for body, expected in (
        ({"max_position_embeddings": 8192}, 8192),
        ({"text_config": {"max_position_embeddings": 40960}}, 40960),
        ({}, None),
    ):
        config.write_text(json.dumps(body))
        assert bench_sweeps.offered_on("tabbyapi", model)["context"] == expected
        loaded = _status(engine = "tabbyapi", active_model = model)
        assert bench_sweeps.offered(loaded, {})["context"] == expected
    assert bench_sweeps.offered_on("tabbyapi", "org/not-on-disk")["context"] is None


def test_exl3_weights_are_offered_only_to_an_engine_that_reads_them(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"quantization_config": {"quant_method": "exl3", "bits": 4}}))
    model = str(tmp_path)
    assert bench_sweeps.offered_on("tabbyapi", model)["readable"] is True
    for engine in ("vllm", "sglang", "transformers", "mlx"):
        assert bench_sweeps.readable(engine, model) is False
    assert bench_sweeps.readable("vllm", "org/not-on-disk") is True
    assert bench_sweeps.readable("vllm", "org/not-on-disk-exl3") is False
    assert bench_sweeps.readable("tabbyapi", "org/not-on-disk-exl3") is True


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
@pytest.mark.parametrize("method", ["exl3", "gptq", "awq", "bitsandbytes", None])
def test_readable_agrees_with_what_the_load_refuses(tmp_path, monkeypatch, platform, method):
    quant = {"quantization_config": {"quant_method": method}} if method else {}
    (tmp_path / "config.json").write_text(json.dumps(quant))
    monkeypatch.setattr(managed_engine, "_model_chat_template", lambda config, token: None)
    monkeypatch.setattr(
        managed_engine,
        "profile",
        lambda engine: {"platform": platform, "bitsandbytes": platform == "cuda"},
    )
    config = SimpleNamespace(
        path = str(tmp_path), identifier = str(tmp_path), is_local = True, is_gguf = False
    )
    for engine in ("vllm", "sglang", "tabbyapi"):
        try:
            managed_engine.validate_model(config, engine = engine)
            loads = True
        except ValueError:
            loads = False
        assert bench_sweeps.readable(engine, str(tmp_path)) is loads, engine
