# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Per-request LoRA sets on one llama-server: names to load-order ids, every adapter explicit."""
from __future__ import annotations

import math
import ntpath
import posixpath

MAX_REQUEST_ADAPTERS = 64


class LoraRequestError(ValueError):
    """A request's LoRA set this server cannot honor; the message is for the caller."""


def _stem(path: str) -> str:
    name = ntpath.basename(posixpath.basename(path))
    return name[:-5] if name.lower().endswith(".gguf") else name


def _match(name: str, loaded: list[dict]) -> int:
    for exact in (True, False):
        found = {
            entry["id"] for entry in loaded
            if (name in (entry["path"], ntpath.basename(posixpath.basename(entry["path"])), _stem(entry["path"]))
                if exact else name.lower() == _stem(entry["path"]).lower())
        }
        if len(found) == 1:
            return found.pop()
        if len(found) > 1:
            raise LoraRequestError(f"LoRA adapter '{name}' matches more than one loaded adapter; use its full path.")
    names = ", ".join(_stem(entry["path"]) for entry in loaded) or "none"
    raise LoraRequestError(f"LoRA adapter '{name}' is not loaded with this model. Loaded adapters: {names}.")


def resolve_lora_request(requested, loaded: list[dict]) -> list[dict] | None:
    """llama-server's ``lora`` field for *requested* (``[{name|id, scale}]``) on *loaded* (``/lora-adapters``).

    Every loaded adapter is listed, unnamed ones at 0, because llama-server reads an empty list as
    "use the launch scales": here ``[]`` means the plain base model. None when nothing is loaded and
    nothing was asked for, so the field can be dropped."""
    if not isinstance(requested, list) or len(requested) > MAX_REQUEST_ADAPTERS:
        raise LoraRequestError(f"'lora' must be a list of at most {MAX_REQUEST_ADAPTERS} {{name or id, scale}} entries.")
    if not loaded:
        if requested:
            raise LoraRequestError("This model was loaded without LoRA adapters. Add them in Run settings, then reload.")
        return None
    ids = {entry["id"] for entry in loaded}
    scales: dict[int, float] = {}
    for entry in requested:
        if not isinstance(entry, dict):
            raise LoraRequestError("Each 'lora' entry must be an object with a name or id and a scale.")
        scale = entry.get("scale", 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
            raise LoraRequestError("Each 'lora' scale must be a finite number.")
        if "id" in entry and "name" not in entry:
            adapter = entry["id"]
            if isinstance(adapter, bool) or not isinstance(adapter, int) or adapter not in ids:
                raise LoraRequestError(f"LoRA adapter id {adapter!r} is not loaded with this model.")
        elif isinstance(entry.get("name"), str) and entry["name"].strip() and "id" not in entry:
            adapter = _match(entry["name"].strip(), loaded)
        else:
            raise LoraRequestError("Each 'lora' entry needs exactly one of a non-empty 'name' or an 'id'.")
        if adapter in scales:
            raise LoraRequestError("A LoRA adapter is listed twice in 'lora'.")
        scales[adapter] = float(scale)
    return [{"id": entry["id"], "scale": scales.get(entry["id"], 0.0)} for entry in sorted(loaded, key = lambda e: e["id"])]
