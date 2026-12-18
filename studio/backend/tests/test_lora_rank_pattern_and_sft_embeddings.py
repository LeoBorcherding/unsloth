# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-module LoRA ranks reach PEFT, and a LoRA run can train embed_tokens / lm_head at their own learning rate."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from models.training import TrainingStartRequest  # noqa: E402

_TRAINER = _BACKEND / "core" / "training" / "trainer.py"
_WORKER = _BACKEND / "core" / "training" / "worker.py"


def _tree(path):
    return ast.parse(path.read_text(encoding = "utf-8"))


def _function(tree, name):
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def _module_functions(
    path,
    *names,
    namespace = None,
):
    tree = _tree(path)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    body += [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_CPT_TARGET_NAMES" for t in n.targets)
    ]
    namespace = {"re": re} if namespace is None else namespace
    exec(compile(ast.Module(body = body, type_ignores = []), str(path), "exec"), namespace)
    return namespace


def _keyword(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _request(**kw):
    kw.setdefault("training_type", "LoRA/QLoRA")
    kw.setdefault("format_type", "auto")
    return TrainingStartRequest(model_name = "unsloth/test", **kw)


# Request validation


def test_patterns_default_to_unset():
    req = _request()
    assert req.rank_pattern is None and req.alpha_pattern is None
    assert _request(rank_pattern = {}).rank_pattern is None


def test_patterns_accept_names_and_regexes():
    req = _request(
        rank_pattern = {"down_proj": 32, r"layers\.0\..*q_proj": 8},
        alpha_pattern = {" down_proj ": 64},
    )
    assert req.rank_pattern == {"down_proj": 32, r"layers\.0\..*q_proj": 8}
    assert req.alpha_pattern == {"down_proj": 64}


@pytest.mark.parametrize(
    "bad",
    [{"down_proj": 0}, {"down_proj": 20_000}, {"": 8}, {"(q_proj": 8}, {"down_proj": 2.5}],
)
def test_bad_rank_patterns_are_refused(bad):
    with pytest.raises(ValidationError, match = "rank_pattern"):
        _request(rank_pattern = bad)


def test_full_finetuning_refuses_patterns():
    with pytest.raises(ValidationError, match = "adapter method"):
        _request(training_type = "Full Finetuning", rank_pattern = {"down_proj": 32})


def test_embedding_learning_rate_is_documented_for_lora():
    description = TrainingStartRequest.model_fields["embedding_learning_rate"].description
    assert "LoRA" in description


# Worker: embed_tokens / lm_head in a LoRA run's target list train in full


def test_split_embedding_targets():
    split = _module_functions(_WORKER, "_split_embedding_targets")["_split_embedding_targets"]
    assert split(["q_proj", "embed_tokens", "model.lm_head", "v_proj"]) == (
        ["q_proj", "v_proj"],
        ["embed_tokens", "model.lm_head"],
    )
    assert split(["q_proj"]) == (["q_proj"], [])
    assert split("all-linear") == ("all-linear", [])
    assert split(None) == (None, [])


def _lora_preparations():
    run = _function(_tree(_WORKER), "run_training_process")
    return [
        n
        for n in ast.walk(run)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "prepare_model_for_training"
        and isinstance(_keyword(n, "use_lora"), ast.Constant)
        and _keyword(n, "use_lora").value is True
    ]


def test_worker_moves_lora_embedding_targets_to_modules_to_save():
    calls = _lora_preparations()
    assert len(calls) == 2, "the CPT and the LoRA preparation"
    lora = max(calls, key = lambda c: c.lineno)
    assert ast.unparse(_keyword(lora, "target_modules")) == "lora_target_modules"
    assert ast.unparse(_keyword(lora, "modules_to_save")) == "lora_full_modules or None"


def test_worker_passes_patterns_to_every_lora_preparation():
    for call in _lora_preparations():
        for name in ("rank_pattern", "alpha_pattern"):
            assert ast.unparse(_keyword(call, name)) == f"config.get('{name}')", call.lineno


def test_worker_keeps_embedding_lr_only_when_lora_trains_embeddings():
    text = ast.unparse(_function(_tree(_WORKER), "run_training_process"))
    assert (
        "elif embedding_lr_value is not None and (not (use_lora and lora_trains_embeddings)):"
        in text
    )
    assert "lora_trains_embeddings = _adapter_trains_embeddings(" in text


# Trainer: the embedding learning rate reaches the TRL config, the patterns reach PEFT


def test_trainer_puts_lora_embedding_lr_on_the_trl_config():
    text = ast.unparse(_function(_tree(_TRAINER), "_train_worker"))
    assert (
        "config_args['embedding_learning_rate'] = float(training_args['embedding_learning_rate'])"
        in text
    )
    # CPT hands its own to UnslothTrainingArguments, which would see it twice.
    assert "not training_args.get('is_cpt', False)" in text


def test_every_adapter_call_forwards_the_patterns():
    fn = _function(_tree(_TRAINER), "prepare_model_for_training")
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and (
            getattr(n.func, "attr", None) == "get_peft_model"
            or (
                getattr(n.func, "id", None) == "dict"
                and any(k.arg == "target_modules" for k in n.keywords)
            )
        )
    ]
    # Five LoRA branches: one builds a peft_kwargs dict, the vision branch calls get_peft_model directly.
    forwarded = [
        c.lineno
        for c in calls
        if any(k.arg is None and ast.unparse(k.value) == "pattern_kwargs" for k in c.keywords)
    ]
    assert len(forwarded) == 5, (forwarded, [c.lineno for c in calls])
    diffusion = ast.unparse(_function(_tree(_TRAINER), "_prepare_diffusion_lora"))
    assert "peft_kwargs.update(pattern_kwargs or {})" in diffusion


def _pattern_helpers():
    return _module_functions(
        _TRAINER, "_lora_pattern_kwargs", "_pattern_matches", "_check_lora_patterns_matched"
    )


def test_pattern_kwargs_drop_unset():
    kwargs = _pattern_helpers()["_lora_pattern_kwargs"]
    assert kwargs(None, None) == {}
    assert kwargs({"down_proj": 8}, {}) == {"rank_pattern": {"down_proj": 8}}


class _Lora:
    lora_A = object()


class _Model:
    def __init__(self, names):
        self._names = names

    def named_modules(self):
        yield "", object()
        for name in self._names:
            yield name, _Lora()


_NAMES = [
    "base_model.model.model.layers.0.self_attn.q_proj",
    "base_model.model.model.layers.0.mlp.down_proj",
    "base_model.model.model.layers.1.self_attn.q_proj",
]


def test_patterns_that_match_pass():
    check = _pattern_helpers()["_check_lora_patterns_matched"]
    check(_Model(_NAMES), {})
    check(_Model(_NAMES), {"rank_pattern": {"down_proj": 32, r"layers\.1\.self_attn\.q_proj": 4}})


def test_a_pattern_that_matches_nothing_fails_with_the_module_names():
    check = _pattern_helpers()["_check_lora_patterns_matched"]
    with pytest.raises(
        ValueError, match = r"\['gate_proj'\] match no LoRA module.*down_proj, q_proj"
    ):
        check(_Model(_NAMES), {"alpha_pattern": {"gate_proj": 32}})


def test_pattern_matching_follows_peft():
    peft = pytest.importorskip("peft")
    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8)
            self.down_proj = torch.nn.Linear(8, 8)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block(), Block()])

        def forward(self, x):
            return x

    pattern = {"down_proj": 4, r"layers\.1\.q_proj": 6}
    model = peft.get_peft_model(
        Tiny(),
        peft.LoraConfig(r = 2, target_modules = ["q_proj", "down_proj"], rank_pattern = pattern),
    )
    matches = _pattern_helpers()["_pattern_matches"]
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        expected = next((r for key, r in pattern.items() if matches(key, name)), 2)
        assert module.r["default"] == expected, name


def test_continued_adapter_reports_ignored_patterns():
    ignored = _module_functions(_TRAINER, "_ignored_adapter_settings")["_ignored_adapter_settings"]

    class Adapter:
        r = 16
        lora_alpha = 16
        rank_pattern = {}
        alpha_pattern = {}

    notes = ignored({"default": Adapter()}, 16, 16, None, rank_pattern = {"down_proj": 32})
    assert notes == ["rank_pattern {'down_proj': 32} (adapter has {})"]
    assert ignored({"default": Adapter()}, 16, 16, None) == []


# MLX refuses what its worker would drop


def _mlx_route(monkeypatch):
    import importlib.util

    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.MLX)
    monkeypatch.setattr(hw, "chat_only_mac_install", lambda: False)
    spec = importlib.util.spec_from_file_location(
        "training_route_mlx_embedding_lr", _BACKEND / "routes" / "training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "overrides",
    [
        {"embedding_learning_rate": 2e-5, "target_modules": ["q_proj", "embed_tokens"]},
        {"rank_pattern": {"down_proj": 32}},
    ],
)
def test_mlx_refuses_lora_embedding_lr_and_rank_patterns(monkeypatch, overrides):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        _mlx_route(monkeypatch)._validate_training_platform(_request(**overrides))
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "overrides",
    [
        {"training_type": "Continued Pretraining", "embedding_learning_rate": 2e-5},
        {"target_modules": ["q_proj", "embed_tokens"]},
    ],
)
def test_mlx_keeps_cpt_embedding_lr_and_plain_lora(monkeypatch, overrides):
    _mlx_route(monkeypatch)._validate_training_platform(_request(**overrides))
