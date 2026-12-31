# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read the fixed start of Code's prompt as soon as its model has loaded.

Every Code chat starts with the same instructions and tools, thousands of tokens that llama-server
would otherwise only read once the first message is sent."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from loggers import get_logger

logger = get_logger(__name__)

# What decides how the start is written out for the model, besides its instructions.
_RENDERED_FROM = ("tools", "tool_choice", "parallel_tool_calls", "chat_template_kwargs")
_KEPT_FILES = 8
# A Code request that can use the start asks for it well within this.
_OTHER_REQUEST_GRACE_S = 1.0
_POLL_S = 0.1


@dataclass
class _Reading:
    backend: object
    start: dict
    task: asyncio.Task | None = None
    waiting: int = 0
    sent: bool = False


# By the id of its backend: models kept side by side each read their own.
_readings: dict[int, _Reading] = {}
# Per model, not per account: only the owner can use Code.
_saved: dict[str, dict] = {}


def start_of(body: dict) -> dict | None:
    messages = []
    for message in body.get("messages") or ():
        if message.get("role") != "system":
            break
        messages.append(message)
    if not messages or not body.get("tools"):
        return None
    # A subagent has instructions of its own, and the next chat doesn't start with them.
    if "\n### YOUR ROLE\n" in str(messages[0].get("content")):
        return None
    return {"messages": messages, **{key: body[key] for key in _RENDERED_FROM if key in body}}


def _file(gguf: str) -> Path:
    from utils.paths import studio_root
    name = hashlib.sha256(gguf.encode()).hexdigest()[:24]
    return studio_root() / "coding" / "prompt-starts" / f"{name}.json"


def _save(gguf: str, start: dict) -> None:
    path = _file(gguf)
    fresh = None
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        fd, fresh = tempfile.mkstemp(prefix = ".start-", dir = path.parent)
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(start, handle)
        os.replace(fresh, path)
        kept = sorted(path.parent.glob("*.json"), key = lambda f: f.stat().st_mtime, reverse = True)
        for old in kept[_KEPT_FILES:]:
            old.unlink(missing_ok = True)
    except OSError as exc:
        logger.debug("Code's prompt start wasn't saved: %s", exc)
        if fresh:
            Path(fresh).unlink(missing_ok = True)


async def remember(backend, body: dict) -> None:
    """Keep the start of a request that Code just sent to this model."""
    gguf, start = getattr(backend, "_gguf_path", None), start_of(body)
    if not gguf or start is None or _saved.get(str(gguf)) == start:
        return
    # A copy: the request's own messages may still be cut to fit.
    start = _saved[str(gguf)] = json.loads(json.dumps(start))
    await asyncio.to_thread(_save, str(gguf), start)


def _load(gguf: str) -> dict | None:
    try:
        start = json.loads(_file(gguf).read_text(encoding = "utf-8"))
        return start if start_of(start) == start else None
    except (OSError, ValueError, AttributeError):
        return None


async def _post(backend, start: dict) -> None:
    from core.inference.llama_cpp import _local_ssl_context

    # The message only closes the start. llama-server keeps what comes before it.
    body = {
        **start,
        "messages": [*start["messages"], {"role": "user", "content": "."}],
        "max_tokens": 1,
        "stream": True,
    }
    async with httpx.AsyncClient(
        timeout = httpx.Timeout(10, read = 600), trust_env = False, verify = _local_ssl_context()
    ) as client:
        async with client.stream(
            "POST",
            f"{backend.base_url}/v1/chat/completions",
            json = body,
            headers = dict(getattr(backend, "_auth_headers", None) or {}),
        ) as response:
            async for _ in response.aiter_bytes():
                pass


async def _run(reading: _Reading) -> None:
    from core.inference.llama_keepwarm import inference_in_flight

    backend = reading.backend
    tokens = await asyncio.to_thread(backend._slot_tokens)
    # A conversation restored with the model is worth more than the start.
    if tokens is None or any(tokens.values()):
        return
    reading.sent = True
    post = asyncio.create_task(_post(backend, reading.start))
    busy = 0.0
    try:
        while not (await asyncio.wait({post}, timeout = _POLL_S))[0]:
            busy = busy + _POLL_S if inference_in_flight() and not reading.waiting else 0.0
            if busy >= _OTHER_REQUEST_GRACE_S:
                return
        post.result()
    except httpx.HTTPError as exc:
        logger.debug("Code's prompt start wasn't read ahead: %s", exc)
    finally:
        post.cancel()
        await asyncio.gather(post, return_exceptions = True)


async def read_ahead(backend) -> None:
    """Start reading in the background. Returns at once."""
    gguf = getattr(backend, "_gguf_path", None)
    if not gguf or not getattr(backend, "is_loaded", False) or backend._prompt_cache_off():
        return
    start = _saved.get(str(gguf)) or await asyncio.to_thread(_load, str(gguf))
    if start is None or id(backend) in _readings:
        return
    reading = _readings[id(backend)] = _Reading(backend, start)
    reading.task = asyncio.create_task(_run(reading))

    def done(task) -> None:
        _readings.pop(id(backend), None)
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Code's prompt start wasn't read ahead: %s", task.exception())

    reading.task.add_done_callback(done)


def reading(backend) -> bool:
    return id(backend) in _readings


def holds_only_the_start(backend) -> bool:
    """A read is only sent to a model that holds no conversation."""
    current = _readings.get(id(backend))
    return current is not None and current.sent


def stop(backend) -> None:
    """For a model that is being unloaded. From any thread."""
    current = _readings.get(id(backend))
    if current is not None and current.task is not None:
        with contextlib.suppress(RuntimeError):  # the app is closing
            current.task.get_loop().call_soon_threadsafe(current.task.cancel)


async def settle(backend, body: dict) -> None:
    """Let a request that needs the same start have all of it, and stop for any other.

    llama-server would give a request that comes meanwhile another slot, and read the start twice."""
    current = _readings.get(id(backend))
    if current is None or current.task is None:
        return
    wants_it = start_of(body) == current.start
    if not wants_it:
        current.task.cancel()
    current.waiting += wants_it
    try:
        await asyncio.wait({current.task})
    finally:
        current.waiting -= wants_it
