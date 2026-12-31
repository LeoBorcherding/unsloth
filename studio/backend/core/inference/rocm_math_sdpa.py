# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Row-chunked attention for ROCm cards with no fused SDPA kernel (RDNA2 and older).

torch's math path holds every score at once: 9 GiB per call for a 5 second 832x480 Cosmos3-Edge clip.
"""

from __future__ import annotations

import functools
import os
from typing import Any

MATH_CHUNK_ENV = "UNSLOTH_ROCM_MATH_SDPA_CHUNKED"
# fp32 score bytes: a call up to the budget stays whole, a larger one runs in chunks of CHUNK_BYTES.
SCORE_BUDGET_BYTES = 512 << 20
CHUNK_BYTES = 256 << 20
_ATTR = "_unsloth_rocm_math_chunked"
_CARDS: set[int] = set()


def chunking_disabled() -> bool:
    return os.environ.get(MATH_CHUNK_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _same_batch(q: Any, k: Any, v: Any, gqa: bool) -> bool:
    if not q.dim() == k.dim() == v.dim() >= 3 or k.shape[:-1] != v.shape[:-1]:
        return False
    keep = -3 if gqa else -2
    return q.shape[:keep] == k.shape[:keep]


def _on_math_only_card(q: Any) -> bool:
    return q.device.type == "cuda" and q.device.index in _CARDS


def _needs_chunks(
    q: Any, k: Any, v: Any, mask: Any, dropout_p: float, causal: bool, gqa: bool
) -> bool:
    import torch

    if torch.compiler.is_dynamo_compiling() or not _on_math_only_card(q):
        return False
    if q.is_nested or k.is_nested or v.is_nested:
        return False
    if dropout_p or (causal and mask is not None) or not _same_batch(q, k, v, gqa):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return False
    from .diffusion_vae_attn_chunked import _score_bytes

    return _score_bytes(q, k) > SCORE_BUDGET_BYTES


def wrap(stock: Any) -> Any:
    @functools.wraps(stock)
    def scaled_dot_product_attention(
        query: Any,
        key: Any,
        value: Any,
        attn_mask: Any = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        **kwargs: Any,
    ) -> Any:
        gqa = bool(kwargs.get("enable_gqa", False))
        if not _needs_chunks(query, key, value, attn_mask, dropout_p, is_causal, gqa):
            # By name, as callers do: the chunked VAE attention leaves a call with a positional dropout alone.
            kwargs.update(attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal)
            return stock(query, key, value, **kwargs)
        from .diffusion_vae_attn_chunked import chunked_sdpa

        return chunked_sdpa(
            stock,
            query,
            key,
            value,
            CHUNK_BYTES,
            attn_mask = attn_mask,
            is_causal = is_causal,
            **kwargs,
        )

    setattr(scaled_dot_product_attention, _ATTR, True)
    return scaled_dot_product_attention


def install(device: Any) -> bool:
    """Chunk long attention on ``device``, a ROCm card whose probe found the math backend alone."""
    if chunking_disabled():
        return False
    import torch
    import torch.nn.functional as F

    index = torch.device(device).index
    _CARDS.add(torch.cuda.current_device() if index is None else index)
    if not getattr(F.scaled_dot_product_attention, _ATTR, False):
        F.scaled_dot_product_attention = wrap(F.scaled_dot_product_attention)
    return True


def _compiled(module: Any) -> bool:
    return getattr(module, "_compiled_call_impl", None) is not None or hasattr(
        module.__dict__.get("forward"), "_torchdynamo_orig_callable"
    )


def chunks_every_call(device: Any, pipe: Any) -> bool:
    """Whether attention memory stays bounded: a compiled denoiser still builds the full score table."""
    import torch

    if torch.device(device).index not in _CARDS:
        return False
    denoisers = [getattr(pipe, name, None) for name in ("transformer", "transformer_2", "unet")]
    denoisers = [d for d in denoisers if isinstance(d, torch.nn.Module)]
    return bool(denoisers) and not any(_compiled(m) for d in denoisers for m in d.modules())
