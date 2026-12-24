# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO sample answers for the live run view: one prompt's group of completions and each reward's score.

TRL calls every reward function on the same batch in order, so each wrapper keeps its function's scores
and the last one hands the finished group to the sink. Importing this module needs no torch.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

from .grpo import _completion_text, _content_text

MIN_INTERVAL_SECONDS = 15.0
MAX_PROMPT_CHARS = 2_000
MAX_COMPLETION_CHARS = 6_000
MAX_ANSWER_CHARS = 500
MAX_ITEMS = 16


def _trim(
    text: str,
    limit: int,
    *,
    keep_end: bool = False,
) -> str:
    if len(text) <= limit:
        return text
    return ("…" + text[-limit:]) if keep_end else (text[:limit] + "…")


def _prompt_text(prompt: Any) -> str:
    """The last user turn: the system prompt is the same for every row and the question is what differs."""
    if isinstance(prompt, (list, tuple)):
        turns = [m for m in prompt if isinstance(m, dict)]
        users = [m for m in turns if m.get("role") == "user"] or turns
        text = _content_text(users[-1].get("content")) if users else ""
    else:
        text = _completion_text(prompt)
    # A long prompt usually ends with the actual question.
    return _trim(text, MAX_PROMPT_CHARS, keep_end = True)


def _score(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class SampleRecorder:
    def __init__(
        self,
        names: list[str],
        weights: list[float],
        sink: Callable[[dict], None],
        group_size: int,
        *,
        min_interval: float = MIN_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        active: Optional[Callable[[], bool]] = None,
    ):
        self.names = list(names)
        self.weights = [float(w) for w in weights]
        self.sink = sink
        self.group_size = max(1, min(int(group_size or 1), MAX_ITEMS))
        self.min_interval = min_interval
        self.clock = clock
        # Evaluation scores held-out prompts with the same functions; only training batches are shown.
        self.active = active or (lambda: True)
        self._scores: dict[str, list] = {}
        self._capturing = False
        self._last_emit: Optional[float] = None
        self._seq = 0

    def wrap(self, index: int, func: Callable) -> Callable:
        name = self.names[index]
        is_last = index == len(self.names) - 1

        def recorded(
            prompts = None,
            completions = None,
            **kwargs,
        ):
            scores = func(prompts = prompts, completions = completions, **kwargs)
            try:
                if index == 0:
                    self._scores = {}
                    self._capturing = self._due() and bool(self.active())
                if self._capturing:
                    self._scores[name] = list(scores or [])
                    if is_last:
                        self._capturing = False
                        self._emit(prompts, completions, kwargs)
            except Exception:  # noqa: BLE001 - a display aid must never stop training
                self._capturing = False
                self._scores = {}
            return scores

        # TRL logs each reward as rewards/<__name__>/mean.
        recorded.__name__ = getattr(func, "__name__", name)
        recorded.__qualname__ = getattr(func, "__qualname__", name)
        return recorded

    def _due(self) -> bool:
        return self._last_emit is None or self.clock() - self._last_emit >= self.min_interval

    def _emit(self, prompts, completions, kwargs) -> None:
        scores, self._scores = self._scores, {}
        completions = list(completions or [])
        if not completions or len(scores) != len(self.names):
            return
        self._last_emit = self.clock()
        items = []
        for i in range(min(self.group_size, len(completions))):
            rewards = {
                name: _score(scores[name][i]) if i < len(scores[name]) else None
                for name in self.names
            }
            # TRL's total: a weighted sum where a missing score counts as nothing.
            total = sum((rewards[n] or 0.0) * w for n, w in zip(self.names, self.weights))
            items.append(
                {
                    "completion": _trim(_completion_text(completions[i]), MAX_COMPLETION_CHARS),
                    "rewards": rewards,
                    "total": total,
                }
            )
        answers = kwargs.get("answer")
        answer = answers[0] if isinstance(answers, (list, tuple)) and answers else None
        step = getattr(kwargs.get("trainer_state"), "global_step", None)
        self._seq += 1
        self.sink(
            {
                "seq": self._seq,
                # Generated before the optimizer step; TRL logs these rewards under the next one.
                "step": None if step is None else int(step) + 1,
                "prompt": _prompt_text((prompts or [None])[0]),
                "answer": None
                if answer is None
                else _trim(_completion_text(answer), MAX_ANSWER_CHARS),
                "items": items,
            }
        )


def record_samples(
    funcs: list[Callable],
    weights: list[float],
    names: list[str],
    sink: Optional[Callable[[dict], None]],
    group_size: int,
    active: Optional[Callable[[], bool]] = None,
) -> list[Callable]:
    """Wrap the reward functions so one sample group reaches ``sink`` at most every MIN_INTERVAL_SECONDS."""
    if sink is None or not funcs or len(funcs) != len(names):
        return funcs
    recorder = SampleRecorder(names, weights, sink, group_size, active = active)
    return [recorder.wrap(i, f) for i, f in enumerate(funcs)]


def track_evaluation(trainer: Any, state: dict) -> None:
    """Keep ``state["now"]`` true while the trainer evaluates. ``model.training`` can't tell: Unsloth's
    GRPO puts the model back in training mode before an eval batch is scored."""
    evaluate = trainer.evaluate

    def tracked(*args, **kwargs):
        state["now"] = True
        try:
            return evaluate(*args, **kwargs)
        finally:
            state["now"] = False

    trainer.evaluate = tracked
