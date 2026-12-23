# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A flex_attention model's first generate step under Unsloth's static cache: transformers calls .contiguous()
on the BlockMask it builds, which died ('BlockMask' object has no attribute 'contiguous') whenever flex decode
was not registered (UNSLOTH_FLEX_DECODE=0, or no zoo flex decode API), e.g. LFM3 on an RX 5700 XT."""

import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import torch
    import unsloth.models.vision as vision  # `import unsloth` loads it on a GPU host
    from transformers import LlamaConfig, LlamaForCausalLM, StaticCache

    config = LlamaConfig(
        num_hidden_layers = 1, hidden_size = 32, intermediate_size = 64, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, vocab_size = 64,
    )
    config._attn_implementation = "flex_attention"
    model = LlamaForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    cache = StaticCache(config = config, max_cache_len = 16)
    vision._generate_routes(model)  # what Unsloth's generate runs first; registers flex decode when wanted
    inputs = model.prepare_inputs_for_generation(
        ids, past_key_values = cache, attention_mask = torch.ones_like(ids), is_first_iteration = True,
    )
    print("MASK", type(inputs["attention_mask"]).__name__)
    """
)


# "auto" passed before too (flex decode registers on the way in); "0" is the case that died.
@pytest.mark.parametrize("flex_decode", ["0", "auto"])
def test_static_cache_prefill_takes_a_block_mask(flex_decode, tmp_path):
    pytest.importorskip("torch.nn.attention.flex_attention")
    # A fresh interpreter: BlockMask is patched at class level, so another test could have done it already.
    # CPU only and no compile: the mask is the point, not a host compiler or card.
    env = dict(
        os.environ,
        UNSLOTH_FLEX_DECODE = flex_decode,
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        TORCHDYNAMO_DISABLE = "1",
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path),
    )
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
        cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert "has no attribute 'contiguous'" not in result.stderr, result.stderr[-2000:]
    assert result.returncode == 0, result.stderr[-2000:]
    assert "MASK BlockMask" in result.stdout
