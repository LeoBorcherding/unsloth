# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO format warm-up: the examples it teaches score full marks under the default rewards, the
length floor, the defaults and the route's checks. No GPU."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
for _path in (_BACKEND, _BACKEND / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from core.training import grpo_warmup as gw  # noqa: E402
from core.training.grpo import GRPOConfigError, build_reward_functions  # noqa: E402
from models.training import TrainingStartRequest  # noqa: E402

# DEFAULT_GRPO_CONFIG in the frontend.
DEFAULT_REWARDS = [
    {"type": "numeric_match", "weight": 2.0},
    {"type": "xml_format", "weight": 0.5},
]

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class ChatMLTokenizer:
    chat_template = CHATML
    padding_side = "left"

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = False,
    ):
        import jinja2
        return jinja2.Template(self.chat_template).render(
            messages = messages, add_generation_prompt = add_generation_prompt
        )

    def __call__(
        self,
        text,
        add_special_tokens = False,
    ):
        return {"input_ids": text.split()}


ROWS = [
    {
        "problem": "What is 1/2 + 1/4?",
        "generated_solution": "<think>Common denominator 4: 2/4 + 1/4 = 3/4.</think>",
        "expected_answer": "0.75",
    },
    {"problem": "Name it", "generated_solution": "a cat", "expected_answer": "a cat"},
    {"problem": "Big", "generated_solution": "word " * 1500, "expected_answer": "3"},
    {"problem": "Tags", "generated_solution": "see <answer>9</answer>", "expected_answer": "9"},
    {"problem": "Sum 1,200 and 34", "generated_solution": "1200 + 34", "expected_answer": "1,234"},
]


def _scores(completion: str, answer: str) -> list[float]:
    funcs, _ = build_reward_functions(DEFAULT_REWARDS)
    return [f(prompts = [None], completions = [completion], answer = [answer])[0] for f in funcs]


def _assistant(text: str) -> str:
    return text.rsplit("<|im_start|>assistant\n", 1)[1].split("<|im_end|>", 1)[0]


def test_warmup_completion_earns_full_marks_from_the_default_rewards():
    completion = gw.warmup_completion("<think>2 + 2 = 4</think>", "4")
    assert completion == "<think>2 + 2 = 4</think><answer>4</answer>"
    assert _scores(completion, "#### 4") == [1.0, 1.0]


def test_rendered_warmup_rows_score_full_marks():
    ds = gw.build_warmup_dataset(
        ChatMLTokenizer(), 2048, rows = 10, system_prompt = gw.DEFAULT_SYSTEM_PROMPT, dataset = ROWS
    )
    # Non-numeric, too long and stray-tag rows are dropped.
    assert len(ds) == 2
    for text, answer in zip(ds["text"], ("3/4", "1234")):
        assert text.startswith("<|im_start|>system\n" + gw.DEFAULT_SYSTEM_PROMPT)
        assert _scores(_assistant(text), answer) == [1.0, 1.0]


def test_a_vision_models_processor_renders_and_counts_text():
    class Processor(ChatMLTokenizer):
        tokenizer = ChatMLTokenizer()

        def __call__(
            self,
            images = None,
            text = None,
            **_kwargs,
        ):
            assert images is None, "the prompt was read as an image"

    kwargs = {"rows": 10, "system_prompt": None, "dataset": ROWS, "max_completion_length": 1024}
    seen = gw.build_warmup_dataset(Processor(), 2048, **kwargs)
    assert seen["text"] == gw.build_warmup_dataset(ChatMLTokenizer(), 2048, **kwargs)["text"]


def test_rows_are_capped_and_answers_fit_the_completion_cap():
    tok = ChatMLTokenizer()
    assert len(gw.build_warmup_dataset(tok, 2048, rows = 1, system_prompt = None, dataset = ROWS)) == 1
    long_row = {"problem": "q", "generated_solution": "step " * 60, "expected_answer": "5"}
    kept = gw.build_warmup_dataset(
        tok,
        2048,
        rows = 10,
        system_prompt = None,
        dataset = [ROWS[0], long_row],
        max_completion_length = 20,
    )
    assert len(kept) == 1 and "step step" not in kept["text"][0]


def test_nothing_fits_is_a_clear_error():
    with pytest.raises(GRPOConfigError, match = "max_seq_length"):
        gw.build_warmup_dataset(ChatMLTokenizer(), 8, rows = 10, system_prompt = None, dataset = ROWS)


@pytest.mark.parametrize(
    "seq, completion, prompt, expected",
    [(2048, 256, None, 1024), (2048, 1500, None, 1500), (4096, 256, 1024, 2048)],
)
def test_completion_length_is_raised_to_half_the_context(seq, completion, prompt, expected):
    assert gw.warmup_completion_length(seq, completion, prompt) == expected


def test_completion_length_errors_name_the_fix():
    with pytest.raises(GRPOConfigError, match = "2048 or more"):
        gw.warmup_completion_length(1024, 256)
    with pytest.raises(GRPOConfigError, match = "lower max_prompt_length from 1500 to 1024"):
        gw.warmup_completion_length(2048, 256, 1500)


def test_system_prompt_defaults_only_with_the_warmup_on():
    assert gw.system_prompt_for({"format_warmup": True}) == gw.DEFAULT_SYSTEM_PROMPT
    assert gw.system_prompt_for({"format_warmup": True, "system_prompt": " Mine "}) == "Mine"
    assert gw.system_prompt_for({"system_prompt": ""}) is None
    assert "<think>" in gw.DEFAULT_SYSTEM_PROMPT and "<answer>" in gw.DEFAULT_SYSTEM_PROMPT


def test_steps_default_and_resume_skips_the_warmup():
    assert gw.warmup_steps_to_run({"format_warmup": True}, resuming = False) == gw.WARMUP_STEPS == 100
    assert gw.warmup_steps_to_run({"format_warmup": True}, resuming = True) == 0
    assert gw.warmup_steps_to_run({}, resuming = False) == 0


def test_status_matches_the_counted_progress_shape():
    import re

    # preparation-progress.ts COUNTED_PREPARATION_RE
    shape = re.compile(
        r"^(?P<label>.+?)\s+(?P<percent>\d{1,3})%\s+\((?P<current>[\d,]+)\s*/\s*(?P<total>[\d,]+)\)$"
    )
    match = shape.match(gw.warmup_status(42, 100))
    assert match and match["label"] == "Format warm-up" and match["percent"] == "42"
    assert gw.warmup_status(0, 0) == "Format warm-up 0% (0/0)"


def test_callback_reports_steps_and_stops_on_cancel():
    pytest.importorskip("transformers")
    seen, stop = [], [False]
    callback = gw.warmup_callback(
        20, lambda: stop[0], lambda step, steps: seen.append((step, steps))
    )
    control = SimpleNamespace(should_training_stop = False)
    callback.on_step_end(None, SimpleNamespace(global_step = 7), control)
    assert seen == [(7, 20)] and not control.should_training_stop
    stop[0] = True
    callback.on_step_end(None, SimpleNamespace(global_step = 8), control)
    assert control.should_training_stop


def test_import_needs_no_torch():
    import subprocess

    code = (
        "import sys; sys.path.insert(0, %r); import core.training.grpo_warmup; "
        "print('torch' in sys.modules)" % str(_BACKEND)
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, check = True)
    assert out.stdout.strip() == "False"


def _request(**kw):
    grpo = {"rewards": DEFAULT_REWARDS, **kw.pop("grpo", {})}
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-4B-Base",
        training_type = "GRPO",
        format_type = "auto",
        batch_size = 2,
        gradient_accumulation_steps = 4,
        eval_steps = 0,
        grpo = grpo,
        **kw,
    )


def test_format_warmup_defaults_off_and_round_trips():
    assert _request().grpo.format_warmup is False
    on = _request(grpo = {"format_warmup": True})
    assert on.grpo.model_dump()["format_warmup"] is True


def test_route_raises_the_completion_cap_and_refuses_a_short_context():
    from fastapi import HTTPException

    from test_grpo_training import _start

    captured = _start(_request(grpo = {"format_warmup": True}, max_seq_length = 2048))
    assert captured["grpo"]["max_completion_length"] == 1024
    captured = _start(_request(max_seq_length = 2048))
    assert captured["grpo"]["max_completion_length"] == 256
    with pytest.raises(HTTPException) as info:
        _start(_request(grpo = {"format_warmup": True}, max_seq_length = 1024))
    assert info.value.status_code == 400 and "2048 or more" in str(info.value.detail)


def _warmup_host(monkeypatch, *, stop_during = False):
    import ast

    from test_grpo_training import _trainer_methods

    calls = []
    monkeypatch.setattr(gw, "load_warmup_source", lambda: ROWS)

    def fake_run(model, tokenizer, **kw):
        calls.append(kw)
        kw["on_step"](1, kw["steps"])
        if stop_during:
            host.should_stop = True

    monkeypatch.setattr(gw, "run_format_warmup", fake_run)
    namespace = {
        "__name__": "core.training.trainer_under_test",
        "__package__": "core.training",
        "logger": SimpleNamespace(info = lambda *a, **k: None),
    }
    module = ast.Module(
        body = [
            ast.ClassDef(
                name = "Base",
                bases = [],
                keywords = [],
                body = _trainer_methods("_run_grpo_format_warmup"),
                decorator_list = [],
            )
        ],
        type_ignores = [],
    )
    exec(compile(ast.fix_missing_locations(module), "trainer.py", "exec"), namespace)

    class Host(namespace["Base"]):
        should_stop = False
        max_seq_length = 2048
        model = tokenizer = None

        def __init__(self):
            self.progress = []

        def _update_progress(self, **kw):
            self.progress.append(kw)

        def _record_warning(self, message):
            self.progress.append({"warning": message})

    host = Host()
    return host, calls


def test_trainer_runs_the_warmup_and_reports_progress(monkeypatch):
    host, calls = _warmup_host(monkeypatch)
    grpo = {"format_warmup": True, "system_prompt": "S"}
    assert host._run_grpo_format_warmup(grpo, {"max_completion_length": 1024}, {}) is True
    assert calls[0]["steps"] == 100 and calls[0]["system_prompt"] == "S"
    assert calls[0]["max_completion_length"] == 1024
    statuses = [p.get("status_message") for p in host.progress]
    assert statuses == ["Format warm-up 0% (0/100)", "Format warm-up 1% (1/100)"]


def test_trainer_skips_the_warmup_on_resume_and_cancels_on_stop(monkeypatch):
    host, calls = _warmup_host(monkeypatch)
    grpo = {"format_warmup": True}
    assert host._run_grpo_format_warmup(grpo, {}, {"resume_from_checkpoint": "ckpt"}) is True
    assert calls == []
    host, calls = _warmup_host(monkeypatch, stop_during = True)
    assert host._run_grpo_format_warmup(grpo, {"max_completion_length": 1024}, {}) is False
    assert host.progress[-1] == {"is_training": False, "status_message": "Training cancelled."}


def test_train_grpo_runs_the_warmup_before_building_the_trainer():
    import ast

    from test_grpo_training import _trainer_methods

    source = ast.unparse(_trainer_methods("_train_grpo")[0])
    assert source.index("_run_grpo_format_warmup") < source.index("GRPOTrainer(")
