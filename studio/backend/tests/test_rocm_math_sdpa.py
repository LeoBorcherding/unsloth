# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Long attention on a ROCm card with no fused kernel (RDNA2) runs in row chunks and gives torch's answer."""

import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from core.inference import diffusion_attention as att  # noqa: E402
from core.inference import rocm_math_sdpa as M  # noqa: E402

STOCK = F.scaled_dot_product_attention


@pytest.fixture(autouse = True)
def own_function(monkeypatch):
    monkeypatch.setattr(F, "scaled_dot_product_attention", STOCK)
    monkeypatch.setattr(M, "_CARDS", set())
    monkeypatch.delenv(M.MATH_CHUNK_ENV, raising = False)


@pytest.fixture
def rows(monkeypatch):
    """Wrap a recorder as if this host's tensors sat on a math-only card; 3 rows a chunk at 4 heads x 24 keys."""
    seen = []

    def recorder(q, k, v, **kwargs):
        seen.append(q.shape[-2])
        return STOCK(q, k, v, **kwargs)

    monkeypatch.setattr(M, "_on_math_only_card", lambda q: True)
    monkeypatch.setattr(M, "SCORE_BUDGET_BYTES", 4 * 4 * 24 * 8)
    monkeypatch.setattr(M, "CHUNK_BYTES", 4 * 4 * 24 * 3)
    monkeypatch.setattr(F, "scaled_dot_product_attention", M.wrap(recorder))
    return seen


def _qkv(
    q_len = 16,
    k_len = 24,
    kv_heads = 4,
    dtype = torch.float64,
):
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, q_len, 8, generator = gen, dtype = dtype)
    k, v = (torch.randn(1, kv_heads, k_len, 8, generator = gen, dtype = dtype) for _ in "kv")
    return q, k, v


def _masks(q_len, k_len):
    gen = torch.Generator().manual_seed(1)
    keep = torch.rand(1, 1, q_len, k_len, generator = gen) > 0.3
    keep[..., 0] = True
    return {
        "none": {},
        "bool": {"attn_mask": keep},
        "keys_only": {"attn_mask": keep[..., :1, :]},
        "per_head": {
            "attn_mask": torch.randn(1, 4, q_len, k_len, generator = gen, dtype = torch.float64)
        },
        "causal": {"is_causal": True},
        "scale": {"scale": 0.3},
    }


@pytest.mark.parametrize("gqa", [False, True])
@pytest.mark.parametrize("case", ["none", "bool", "keys_only", "per_head", "causal", "scale"])
def test_chunks_give_the_same_answer_as_one_call(rows, case, gqa):
    q, k, v = _qkv(kv_heads = 2 if gqa else 4)
    kwargs = {**_masks(16, 24)[case], **({"enable_gqa": True} if gqa else {})}
    out = F.scaled_dot_product_attention(q, k, v, **kwargs)
    assert rows == [3, 3, 3, 3, 3, 1]
    torch.testing.assert_close(out, STOCK(q, k, v, **kwargs))


def test_half_precision_keeps_its_dtype(rows):
    q, k, v = _qkv(dtype = torch.float16)
    out = F.scaled_dot_product_attention(q, k, v)
    assert len(rows) == 6 and out.dtype == torch.float16
    torch.testing.assert_close(out, STOCK(q, k, v))


def test_short_and_training_and_dropout_calls_stay_whole(rows):
    q, k, v = _qkv(q_len = 8)
    F.scaled_dot_product_attention(q, k, v)
    q, k, v = _qkv()
    F.scaled_dot_product_attention(q, k, v, dropout_p = 0.1)
    F.scaled_dot_product_attention(q.requires_grad_(), k, v)
    assert rows == [8, 16, 16]


def test_other_cards_keep_torch_s_call(monkeypatch):
    q, k, v = _qkv()
    M._CARDS.add(1)
    assert not M._on_math_only_card(q)
    for index, mine in ((0, False), (1, True)):
        card = types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda", index = index))
        assert M._on_math_only_card(card) is mine


@pytest.mark.parametrize(
    "backend, kernels, env, chunked",
    [
        ("rocm", ("math",), None, True),
        ("rocm", ("math",), "0", False),
        ("rocm", ("math", "flash"), None, False),
        ("rocm", (), None, False),  # an unanswered probe
        ("cuda", ("math",), None, False),
    ],
)
def test_only_a_math_only_rocm_card_is_chunked(monkeypatch, backend, kernels, env, chunked):
    if env is not None:
        monkeypatch.setenv(M.MATH_CHUNK_ENV, env)
    monkeypatch.setattr(att, "_is_cuda_rocm", lambda target: backend == "rocm")
    monkeypatch.setattr(att, "guard_rocm_fused_sdpa", lambda *a, **k: ())
    monkeypatch.setattr(att, "available_sdpa_kernels", lambda target: kernels)
    monkeypatch.setattr(att, "_rocm_device_arch", lambda device: "gfx1030")
    records = []
    logger = types.SimpleNamespace(warning = lambda *a: records.append(a[0]))
    target = types.SimpleNamespace(device = "cuda", ordinal = 1, backend = backend, dtype = torch.float16)
    pipe = types.SimpleNamespace(transformer = types.SimpleNamespace(config = {}))
    att._configure_native_attention(pipe, target, logger)
    assert M._CARDS == ({1} if chunked else set())
    assert (F.scaled_dot_product_attention is not STOCK) is chunked
    assert any("math_chunked" in r for r in records) is chunked
    # The "grows with the square" warning would be wrong once calls are chunked.
    assert any("math_only" in r for r in records) is (not chunked and kernels == ("math",))


def test_a_second_load_wraps_nothing_more(monkeypatch):
    M.install("cuda:0")
    once = F.scaled_dot_product_attention
    M.install("cuda:1")
    assert F.scaled_dot_product_attention is once and M._CARDS == {0, 1}


def test_chunked_cards_price_large_images_without_the_full_table(monkeypatch):
    from core.inference import diffusion

    monkeypatch.setattr(diffusion, "sdpa_math_only", lambda *a, **k: True)
    target = types.SimpleNamespace(device = "cuda", ordinal = 1, dtype = torch.float16)
    pipe = types.SimpleNamespace(unet = torch.nn.Sequential(torch.nn.Linear(4, 4)))
    assert diffusion._quadratic_attention(target, None, pipe)
    M.install("cuda:1")
    assert not diffusion._quadratic_attention(target, None, pipe)
    # Another card, an unknown pipeline and a compiled block all keep the full price.
    other = types.SimpleNamespace(device = "cuda", ordinal = 0, dtype = torch.float16)
    assert diffusion._quadratic_attention(other, None, pipe)
    assert diffusion._quadratic_attention(target, None, None)
    pipe.unet[0].compile()
    assert diffusion._quadratic_attention(target, None, pipe)


def test_cosmos3_attention_is_chunked(rows, monkeypatch):
    """The real processor: grouped keys, a causal text pass, then every video token against text and video."""
    pytest.importorskip("diffusers")
    try:
        from diffusers.models.transformers.transformer_cosmos3 import Cosmos3PackedMoTAttention
    except ImportError:
        pytest.skip("this diffusers has no Cosmos3")
    import inspect

    names = inspect.signature(Cosmos3PackedMoTAttention.__init__).parameters
    sizes = {
        "hidden_size": 32,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
    }
    torch.manual_seed(0)
    attn = Cosmos3PackedMoTAttention(**{n: v for n, v in sizes.items() if n in names}).double()
    und, gen = torch.randn(4, 32).double(), torch.randn(20, 32).double()
    rope = (torch.ones(4, 8), torch.zeros(4, 8), torch.ones(20, 8), torch.zeros(20, 8))
    with torch.no_grad():
        got = attn(und, gen, rope)
        assert rows == [4, 3, 3, 3, 3, 3, 3, 2]
        monkeypatch.setattr(F, "scaled_dot_product_attention", STOCK)
        for a, b in zip(got, attn(und, gen, rope)):
            torch.testing.assert_close(a, b)
