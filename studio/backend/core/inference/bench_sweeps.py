# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The engines a benchmark can run on here, and the load settings each one can sweep."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from . import engine_install
from .engine_install import ENGINE_NAMES
from .engine_specs import (
    STACK_BENCH_SWEEPS,
    STACK_ENGINES,
    managed_engine_ids,
    server_engine,
)
from .runtime_context import runtime_context_length

LLAMA_CPP = "llama.cpp"

NPU_BENCH_SWEEPS = (
    ("npu_power_mode", ("default", "powersaver", "balanced", "performance", "turbo")),
    ("max_seq_length", None),
)
MLX_BENCH_SWEEPS = (
    ("speculative_type", ("off", "auto", "ngram", "mtp", "dflash", "dspark")),
    ("mlx_kv_quant", ("auto", "8", "4", "tq-4")),
    ("n_parallel", (1, 2, 4)),
)
DEFAULT_BENCH_SWEEPS = (("load_in_4bit", (True, False)),)


def _checkpoint_config(model: str) -> Optional[dict]:
    """The checkpoint's config.json; None when it isn't on disk."""
    try:
        path: Any = Path(model) / "config.json"
        if not path.is_file():
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache(model, "config.json")
        if not isinstance(path, (str, Path)):
            return None
        config = json.loads(Path(path).read_text(encoding = "utf-8"))
        return config if isinstance(config, dict) else None
    except Exception:  # noqa: BLE001 -- unknown, never an error for the page
        return None


def _stored_quantization(model: str) -> Optional[dict]:
    """The checkpoint's own quantization settings, {} without any; None when its config isn't on disk."""
    config = _checkpoint_config(model)
    if config is None:
        return None
    try:
        text = config.get("text_config") or {}
        found = config.get("quantization_config") or text.get("quantization_config")
        return dict(found) if found else {}
    except Exception:  # noqa: BLE001 -- unknown, never an error for the page
        return None


def stored_quantized(model: str) -> Optional[bool]:
    found = _stored_quantization(model)
    return None if found is None else bool(found)


def readable(engine: str, model: Optional[str]) -> bool:
    """False when loading the model on `engine` would be refused for its stored quantization.
    A model not downloaded yet only has its name to go by."""
    found = _stored_quantization(model) if model else {}
    if found is None:
        if re.search(r"(?:^|[-_/.])exl3(?:[-_/.]|$)", model or "", re.I) is None:
            return True
        found = {"quant_method": "exl3"}
    if not found:
        return True
    method = str(found.get("quant_method") or "safetensors").strip().lower()
    server = server_engine(engine)
    if server is not None:
        return method in server.formats
    if method == "exl3":
        return False
    if engine not in STACK_ENGINES:
        return True
    from .managed_engine import stack_quantization_error

    return stack_quantization_error(engine, found) is None


def _stack_sweeps(engine: str, quantized: Optional[bool]) -> list[tuple]:
    from .engine_adapters import _release_at_least
    from .engine_install import installed, profile

    loadable = set(profile(engine)["precisions"])
    if engine == "sglang" and _release_at_least((installed(engine) or {}).get("version"), "0.5.18"):
        # validate_load refuses these two from that release on.
        loadable -= {"int8", "int4"}
    out = []
    for field, values in STACK_BENCH_SWEEPS:
        if field == "engine_precision":
            if quantized:
                continue
            values = tuple(v for v in values if v in loadable)
        out.append((field, values))
    return out


def _default_sweeps(status: Any, entry: dict, quantized: Optional[bool]) -> list[tuple]:
    from utils.hardware import DeviceType, get_device

    # An adapter's own config, a stored quantization or a full fine-tune decides the width instead.
    if quantized is not False or entry.get("base_model") or entry.get("is_lora"):
        return []
    if getattr(status, "is_audio", False) or get_device() != DeviceType.CUDA:
        return []
    from utils.models.checkpoints import is_full_finetune_output
    from utils.transformers_version import latest_tier_forces_16bit

    model = status.active_model
    if is_full_finetune_output(model) or latest_tier_forces_16bit(model):
        return []
    return list(DEFAULT_BENCH_SWEEPS)


def offered(
    status: Any,
    entry: dict,
    *,
    npu_flm: bool = False,
) -> dict[str, Any]:
    """`engine` is None on llama.cpp, whose sweeps the page builds itself."""
    if not getattr(status, "active_model", None) or getattr(status, "is_gguf", False):
        return {"engine": None, "name": None, "sweeps": []}
    engine = getattr(status, "engine", None) or "auto"
    if getattr(status, "is_npu", False):
        name, sweeps = "AMD NPU", list(NPU_BENCH_SWEEPS) if npu_flm else []
        engine = "npu"
    elif engine in STACK_ENGINES:
        name = ENGINE_NAMES[engine]
        sweeps = _stack_sweeps(engine, stored_quantized(status.active_model))
    elif engine != "auto":
        server = server_engine(engine)
        name = ENGINE_NAMES.get(engine, engine)
        sweeps = list(server.bench_sweeps) if server is not None else []
    elif getattr(status, "is_mlx", False):
        engine, name = "mlx", "MLX"
        sweeps = [
            (field, values)
            for field, values in MLX_BENCH_SWEEPS
            # MLX drafts for no adapter, and some models answer one reply at a time.
            if not (field == "speculative_type" and entry.get("base_model"))
            and not (field == "n_parallel" and entry.get("can_batch") is False)
        ]
    else:
        name = "Transformers"
        sweeps = _default_sweeps(status, entry, stored_quantized(status.active_model))
    # A reload would need the approval the user gave this exact code version, which status doesn't carry.
    if getattr(status, "requires_trust_remote_code", False):
        sweeps = []
    return {
        "engine": engine,
        "name": name,
        # Status only has the window of the current load.
        "context": runtime_context_length(_checkpoint_config(status.active_model)),
        "sweeps": [
            {"field": field, "values": None if values is None else list(values)}
            for field, values in sweeps
            if values is None or len(values) > 1
        ],
    }


def tab_of(status: Any) -> Optional[str]:
    """The id in `available` of the engine serving the loaded model."""
    if not getattr(status, "active_model", None):
        return None
    if getattr(status, "is_npu", False):
        return "npu"
    engine = getattr(status, "engine", None) or "auto"
    if engine != "auto":
        return engine
    if getattr(status, "is_gguf", False):
        return LLAMA_CPP
    return "mlx" if getattr(status, "is_mlx", False) else "transformers"


def available(npu_ready: bool = False) -> dict[str, Any]:
    """Every engine this machine can load a model on right now, llama.cpp first. `checking` while a
    GPU probe is still deciding on one."""
    from utils.hardware import DeviceType, get_device

    rows = [{"engine": LLAMA_CPP, "name": LLAMA_CPP, "formats": ["gguf"]}]
    checking = False
    for engine in managed_engine_ids():
        row = engine_install.status(engine)
        reason = row.get("unsupported_reason") or ""
        checking = checking or bool(row.get("installed") and reason.startswith("Checking"))
        if row.get("installed") and not reason:
            rows.append(
                {"engine": engine, "name": row["name"], "formats": list(row.get("formats") or [])}
            )
    device = get_device()
    if device == DeviceType.MLX:
        rows.append({"engine": "mlx", "name": "MLX", "formats": ["safetensors"]})
    elif device != DeviceType.CPU:
        rows.append({"engine": "transformers", "name": "Transformers", "formats": ["safetensors"]})
    if npu_ready:
        rows.append({"engine": "npu", "name": "AMD NPU", "formats": ["npu"]})
    return {"engines": rows, "checking": checking}


def offered_on(engine: str, model: Optional[str]) -> dict[str, Any]:
    """What `engine` takes for a model it hasn't loaded. The runner asks `offered` again once it has."""
    if engine == LLAMA_CPP:
        return {"engine": None, "name": None, "sweeps": []}
    own = engine in ("npu", "mlx", "transformers")
    offer = offered(
        SimpleNamespace(
            active_model = model or "-",
            is_gguf = False,
            engine = "auto" if own else engine,
            is_npu = engine == "npu",
            is_mlx = engine == "mlx",
        ),
        {},
    )
    return {**offer, "readable": readable(engine, model)}
