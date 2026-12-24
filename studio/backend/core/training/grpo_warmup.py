# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO format warm-up: a short SFT pass on worked math examples written as
<think>reasoning</think><answer>final</answer>, so a base model already uses the tags the built-in
xml_format and numeric_match rewards read before GRPO starts scoring it. Importing needs no torch."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

from .grpo import GRPOConfigError, text_token_count

WARMUP_DATASET = "unsloth/OpenMathReasoning-mini"
WARMUP_SPLIT = "cot"
WARMUP_STEPS = 100
WARMUP_BATCH = 1
WARMUP_LEARNING_RATE = 2e-4
# The source's shortest examples are ~800 tokens and only those under half the context are kept.
WARMUP_MIN_SEQ_LENGTH = 2048

DEFAULT_SYSTEM_PROMPT = (
    "Think through the problem step by step inside <think></think>, then give only the final "
    "answer inside <answer></answer>."
)

_TAGS = ("<think>", "</think>", "<answer>", "</answer>")


def warmup_completion_floor(max_seq_length: int) -> int:
    """Every kept example fits half the context, so a completion cap of half the context fits its answer."""
    return max(int(max_seq_length or WARMUP_MIN_SEQ_LENGTH), 64) // 2


def warmup_completion_length(
    max_seq_length: int,
    max_completion_length: int,
    max_prompt_length: Optional[int] = None,
) -> int:
    """The completion cap a warm-up run trains with: raised to the floor so GRPO never cuts off
    the answers the warm-up taught. Raises GRPOConfigError when the context cannot hold it."""
    if max_seq_length < WARMUP_MIN_SEQ_LENGTH:
        raise GRPOConfigError(
            f"The format warm-up needs max_seq_length {WARMUP_MIN_SEQ_LENGTH} or more (got "
            f"{max_seq_length}); its examples do not fit a shorter context."
        )
    floor = warmup_completion_floor(max_seq_length)
    if max_completion_length >= floor:
        return max_completion_length
    if max_prompt_length is not None and max_prompt_length + floor > max_seq_length:
        raise GRPOConfigError(
            f"The format warm-up needs max_completion_length {floor} or more, so lower "
            f"max_prompt_length from {max_prompt_length} to {max_seq_length - floor} or less."
        )
    return floor


def system_prompt_for(grpo: Optional[dict]) -> Optional[str]:
    """The user's system prompt; with the warm-up on and none set, one that asks for the tags."""
    grpo = grpo or {}
    prompt = (grpo.get("system_prompt") or "").strip()
    if prompt:
        return prompt
    return DEFAULT_SYSTEM_PROMPT if grpo.get("format_warmup") else None


def warmup_steps_to_run(grpo: Optional[dict], resuming: bool) -> int:
    """None on a resume: the checkpoint already carries the warm-up."""
    if resuming or not (grpo or {}).get("format_warmup"):
        return 0
    return WARMUP_STEPS


def _is_number(value: Any) -> bool:
    try:
        float(str(value).replace(",", ""))
    except ValueError:
        return False
    return True


def warmup_completion(solution: str, answer: str) -> Optional[str]:
    """The assistant turn the warm-up teaches, or None when the solution holds stray tags."""
    thinking = solution.replace("<think>", "").replace("</think>", "").strip()
    if not thinking or any(tag in thinking for tag in _TAGS):
        return None
    return f"<think>{thinking}</think><answer>{answer}</answer>"


def warmup_messages(problem: str, completion: str, system_prompt: Optional[str]) -> list[dict]:
    messages = [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": completion},
    ]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def load_warmup_source():
    from datasets import load_dataset
    return load_dataset(WARMUP_DATASET, split = WARMUP_SPLIT)


def build_warmup_dataset(
    tokenizer,
    max_seq_length: int,
    rows: int,
    system_prompt: Optional[str],
    dataset: Optional[Iterable[dict]] = None,
    max_completion_length: Optional[int] = None,
):
    """Up to ``rows`` numeric-answer examples rendered with the GRPO chat template, each fitting half
    the context with an answer under the GRPO completion cap."""
    from datasets import Dataset

    if dataset is None:
        dataset = load_warmup_source()
    limit = int(max_seq_length) // 2
    texts = []
    for row in dataset:
        if len(texts) >= rows:
            break
        answer = str(row.get("expected_answer") or "").strip()
        problem = str(row.get("problem") or "").strip()
        if not answer or not problem or not _is_number(answer):
            continue
        completion = warmup_completion(str(row.get("generated_solution") or ""), answer)
        if completion is None:
            continue
        if (
            max_completion_length
            and text_token_count(tokenizer, completion) > max_completion_length
        ):
            continue
        text = tokenizer.apply_chat_template(
            warmup_messages(problem, completion, system_prompt), tokenize = False
        )
        if text_token_count(tokenizer, text) <= limit:
            texts.append(text)
    if not texts:
        raise GRPOConfigError(
            f"No format warm-up example fits in {limit} tokens; raise max_seq_length or "
            "max_completion_length."
        )
    return Dataset.from_dict({"text": texts})


def warmup_status(step: int, steps: int) -> str:
    """The `<label> <pct>% (<n>/<total>)` shape the Train page shows as a progress bar."""
    return f"Format warm-up {step * 100 // max(steps, 1)}% ({step}/{steps})"


def warmup_callback(
    steps: int,
    should_stop: Callable[[], bool],
    on_step: Optional[Callable[[int, int], None]] = None,
):
    from transformers import TrainerCallback
    class _WarmupProgress(TrainerCallback):
        def on_step_end(self, _args, state, control, **_kw):
            if on_step is not None:
                on_step(int(state.global_step), steps)
            if should_stop():
                control.should_training_stop = True

    return _WarmupProgress()


def run_format_warmup(
    model,
    tokenizer,
    *,
    steps: int,
    max_seq_length: int,
    system_prompt: Optional[str],
    run_args: dict,
    should_stop: Callable[[], bool] = lambda: False,
    on_step: Optional[Callable[[int, int], None]] = None,
    max_completion_length: Optional[int] = None,
    dataset = None,
) -> None:
    """``steps`` SFT steps on the same LoRA before GRPO. run_args carries the GRPO run's seed,
    precision, optimizer, output_dir and gradient checkpointing."""
    from trl import SFTConfig, SFTTrainer
    from unsloth.optimizers.muon import build_training_args

    train_dataset = build_warmup_dataset(
        tokenizer,
        max_seq_length,
        rows = max(steps * WARMUP_BATCH * 2, 64),
        system_prompt = system_prompt,
        dataset = dataset,
        max_completion_length = max_completion_length,
    )
    keep = ("seed", "bf16", "fp16", "disable_tqdm", "optim", "gradient_checkpointing")
    args = build_training_args(
        SFTConfig,
        **{k: v for k, v in run_args.items() if k in keep},
        output_dir = str(run_args.get("output_dir") or "outputs") + "/format-warmup",
        dataset_text_field = "text",
        max_seq_length = int(max_seq_length),
        max_steps = steps,
        per_device_train_batch_size = WARMUP_BATCH,
        gradient_accumulation_steps = 1,
        learning_rate = WARMUP_LEARNING_RATE,
        warmup_steps = min(5, steps // 10),
        weight_decay = 0.001,
        lr_scheduler_type = "linear",
        logging_steps = 5,
        save_strategy = "no",
        packing = False,
        # GRPO restarts global_step at 0; warm-up logs in the same W&B run would be dropped as out of order.
        report_to = "none",
    )
    # A vision model brings a processor; the rendered rows are text only.
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    # SFT pads right; GRPO generation needs the side the tokenizer came with.
    padding_side = getattr(tokenizer, "padding_side", None)
    try:
        SFTTrainer(
            model = model,
            processing_class = tokenizer,
            train_dataset = train_dataset,
            args = args,
            callbacks = [warmup_callback(steps, should_stop, on_step)],
        ).train()
    finally:
        if padding_side is not None:
            tokenizer.padding_side = padding_side
