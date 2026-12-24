# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO sample answers: the reward wrappers, the worker event, the parent state and the payloads."""

from __future__ import annotations

import ast
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.training import grpo_samples  # noqa: E402
from core.training.grpo import build_reward_functions, reward_names  # noqa: E402
from core.training.grpo_samples import SampleRecorder, record_samples, track_evaluation  # noqa: E402

REWARDS = [
    {"type": "numeric_match", "weight": 2.0},
    {"type": "xml_format", "weight": 0.5},
]
PROMPT = [
    {"role": "system", "content": "Think, then answer."},
    {"role": "user", "content": "What is 48 + 24?"},
]
COMPLETIONS = [
    [{"role": "assistant", "content": "<reasoning>48+24</reasoning>\n<answer>72</answer>"}],
    [{"role": "assistant", "content": "It is 70."}],
    [{"role": "assistant", "content": "<answer>72</answer>"}],
    [{"role": "assistant", "content": "seventy"}],
]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _call_all(
    funcs,
    step = 4,
    completions = COMPLETIONS,
):
    kwargs = {
        "answer": ["72"] * len(completions),
        "trainer_state": SimpleNamespace(global_step = step),
    }
    return [
        f(prompts = [PROMPT] * len(completions), completions = completions, **kwargs) for f in funcs
    ]


def _recorded(
    sent,
    group_size = 4,
    **kw,
):
    funcs, weights = build_reward_functions(REWARDS)
    recorder = SampleRecorder(reward_names(REWARDS), weights, sent.append, group_size, **kw)
    return funcs, [recorder.wrap(i, f) for i, f in enumerate(funcs)]


def test_wrapped_rewards_return_the_same_scores_and_names():
    sent = []
    plain, wrapped = _recorded(sent)
    assert _call_all(wrapped) == _call_all(plain)
    # TRL logs rewards/<__name__>/mean, so the names must survive the wrapper.
    assert [f.__name__ for f in wrapped] == reward_names(REWARDS) == [f.__name__ for f in plain]


def test_one_group_with_each_reward_and_the_weighted_total():
    sent = []
    plain, wrapped = _recorded(sent)
    scores = _call_all(plain)
    _call_all(wrapped)
    [group] = sent
    assert group["seq"] == 1
    # Generated at global_step 4, before the optimizer step; TRL logs it under step 5.
    assert group["step"] == 5
    assert group["prompt"] == "What is 48 + 24?"
    assert group["answer"] == "72"
    assert len(group["items"]) == 4
    for i, item in enumerate(group["items"]):
        assert item["completion"] == COMPLETIONS[i][0]["content"]
        assert item["rewards"] == {"numeric_match": scores[0][i], "xml_format": scores[1][i]}
        assert item["total"] == 2.0 * scores[0][i] + 0.5 * scores[1][i]


def test_only_the_last_reward_of_a_batch_emits():
    sent = []
    _, wrapped = _recorded(sent)
    kwargs = {"answer": ["72"] * 4}
    wrapped[0](prompts = [PROMPT] * 4, completions = COMPLETIONS, **kwargs)
    assert sent == []
    wrapped[1](prompts = [PROMPT] * 4, completions = COMPLETIONS, **kwargs)
    assert len(sent) == 1 and sent[0]["step"] is None


def test_a_single_reward_is_both_first_and_last():
    sent = []
    funcs, weights = build_reward_functions(REWARDS[:1])
    [wrapped] = record_samples(funcs, weights, reward_names(REWARDS[:1]), sent.append, 2)
    wrapped(prompts = [PROMPT] * 4, completions = COMPLETIONS, answer = ["72"] * 4)
    assert [list(i["rewards"]) for i in sent[0]["items"]] == [["numeric_match"]] * 2


def test_throttled_to_one_group_per_interval():
    sent = []
    clock = Clock()
    _, wrapped = _recorded(sent, clock = clock, min_interval = 15.0)
    _call_all(wrapped)
    clock.now += 14.9
    _call_all(wrapped)
    assert len(sent) == 1
    clock.now += 0.2
    _call_all(wrapped)
    assert [g["seq"] for g in sent] == [1, 2]


def test_window_opening_mid_batch_waits_for_the_next_full_batch():
    sent = []
    clock = Clock()
    _, wrapped = _recorded(sent, clock = clock, min_interval = 15.0)
    _call_all(wrapped)
    clock.now += 10
    wrapped[0](prompts = [PROMPT] * 4, completions = COMPLETIONS, answer = ["72"] * 4)
    clock.now += 10
    # The first reward of this batch ran inside the window: no half-filled group goes out.
    wrapped[1](prompts = [PROMPT] * 4, completions = COMPLETIONS, answer = ["72"] * 4)
    assert len(sent) == 1
    _call_all(wrapped)
    assert len(sent) == 2 and set(sent[1]["items"][0]["rewards"]) == set(reward_names(REWARDS))


def test_evaluation_batches_are_not_shown():
    sent = []
    evaluating = {"now": False}
    _, wrapped = _recorded(sent, active = lambda: not evaluating["now"])

    class Trainer:
        # Unsloth's GRPO leaves the model in training mode while it scores an eval batch.
        model = type("Model", (), {"training": True})()

        def evaluate(self, fail = False):
            _call_all(wrapped)
            if fail:
                raise RuntimeError("eval failed")
            return {"eval_loss": 1.0}

    trainer = Trainer()
    track_evaluation(trainer, evaluating)
    assert trainer.evaluate() == {"eval_loss": 1.0}
    with pytest.raises(RuntimeError):
        trainer.evaluate(fail = True)
    assert sent == []
    _call_all(wrapped)
    assert len(sent) == 1


def test_group_is_one_prompt_and_capped():
    sent = []
    _, wrapped = _recorded(sent, group_size = 2)
    _call_all(wrapped)
    assert len(sent[0]["items"]) == 2
    huge = SampleRecorder(["a"], [1.0], sent.append, 10_000)
    assert huge.group_size == grpo_samples.MAX_ITEMS


def test_long_text_is_trimmed():
    sent = []
    _, wrapped = _recorded(sent)
    long_completion = [[{"role": "assistant", "content": "x" * 50_000}]] * 4
    question = "context " * 1_000 + "the real question?"
    funcs = wrapped
    for f in funcs:
        f(
            prompts = [[{"role": "user", "content": question}]] * 4,
            completions = long_completion,
            answer = ["7" * 5_000] * 4,
        )
    group = sent[0]
    assert len(group["items"][0]["completion"]) == grpo_samples.MAX_COMPLETION_CHARS + 1
    assert group["items"][0]["completion"].endswith("…")
    # The prompt keeps its end, where the question usually is.
    assert len(group["prompt"]) == grpo_samples.MAX_PROMPT_CHARS + 1
    assert group["prompt"].startswith("…") and group["prompt"].endswith("the real question?")
    assert len(group["answer"]) == grpo_samples.MAX_ANSWER_CHARS + 1


def test_missing_and_non_finite_scores_count_as_nothing():
    sent = []

    def first(
        prompts = None,
        completions = None,
        **kw,
    ):
        return [1.0, None]

    def second(
        prompts = None,
        completions = None,
        **kw,
    ):
        return [float("nan"), 3.0]

    wrapped = record_samples([first, second], [1.0, 2.0], ["first", "second"], sent.append, 2)
    out = [f(prompts = ["plain prompt"] * 2, completions = ["a", "b"]) for f in wrapped]
    assert out[0] == [1.0, None] and out[1][1] == 3.0
    items = sent[0]["items"]
    assert items[0]["rewards"] == {"first": 1.0, "second": None} and items[0]["total"] == 1.0
    assert items[1]["rewards"] == {"first": None, "second": 3.0} and items[1]["total"] == 6.0
    assert sent[0]["prompt"] == "plain prompt" and sent[0]["answer"] is None


def test_a_failing_sink_never_reaches_training():
    def sink(_sample):
        raise RuntimeError("display only")

    funcs, weights = build_reward_functions(REWARDS)
    wrapped = record_samples(funcs, weights, reward_names(REWARDS), sink, 4)
    assert _call_all(wrapped) == _call_all(funcs)


def test_no_sink_leaves_the_functions_untouched():
    funcs, weights = build_reward_functions(REWARDS)
    assert record_samples(funcs, weights, reward_names(REWARDS), None, 4) is funcs


# ---------------------------------------------------------------- worker, parent and payloads


def test_worker_sends_each_sample_group_once():
    worker = _BACKEND / "core" / "training" / "worker.py"
    body = [
        n
        for n in ast.parse(worker.read_text(encoding = "utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "_create_trainer_progress_callback"
    ]
    namespace = {
        "time": time,
        "TrainingProgress": object,
        "_process_memory_peaks": lambda: None,
        "Any": object,
        "Callable": object,
        "_send_status": lambda queue, message: None,
    }
    exec(compile(ast.Module(body = body, type_ignores = []), str(worker), "exec"), namespace)

    class Queue(list):
        put = list.append

    from core.training.training import TrainingProgress

    queue = Queue()
    on_progress = namespace["_create_trainer_progress_callback"](queue)
    progress = TrainingProgress(step = 1, total_steps = 10, loss = 0.0)
    progress.rl_sample = {"seq": 1, "prompt": "q", "items": []}
    on_progress(progress)
    on_progress(progress)
    progress.rl_sample = {"seq": 2, "prompt": "q2", "items": []}
    on_progress(progress)
    assert [e["sample"]["seq"] for e in queue if e["type"] == "rl_sample"] == [1, 2]


def test_parent_keeps_only_the_latest_sample():
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    backend._handle_event({"type": "rl_sample", "sample": {"seq": 1, "items": []}})
    backend._handle_event({"type": "rl_sample", "sample": {"seq": 2, "items": []}})
    backend._handle_event({"type": "rl_sample", "sample": "not a dict"})
    assert backend._progress.rl_sample == {"seq": 2, "items": []}
    assert backend.step_history == []


def test_payloads_carry_the_sample_only_when_set():
    from models.training import TrainingProgress, TrainingStatus

    base = {"job_id": "j", "step": 1, "total_steps": 2, "progress_percent": 50.0}
    assert "rl_sample" not in TrainingProgress(**base).model_dump()
    sample = {"seq": 3, "prompt": "q", "answer": None, "items": []}
    assert TrainingProgress(**base, rl_sample = sample).model_dump()["rl_sample"] == sample

    status = {"job_id": "j", "phase": "training", "is_training_running": True, "message": "m"}
    assert "rl_sample" not in TrainingStatus(**status).model_dump()
    assert TrainingStatus(**status, rl_sample = sample).model_dump()["rl_sample"] == sample


def test_trainer_wraps_the_rewards_before_building_grpo_trainer():
    tree = ast.parse((_BACKEND / "core" / "training" / "trainer.py").read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    source = ast.unparse(next(n for n in cls.body if getattr(n, "name", "") == "_train_grpo"))
    wrap = source.index("reward_funcs = record_samples(")
    assert wrap < source.index("self.trainer = GRPOTrainer(")
    assert "track_evaluation(self.trainer, evaluating)" in source
    assert "rl_sample=sample" in source and "is_main_rank()" in source
