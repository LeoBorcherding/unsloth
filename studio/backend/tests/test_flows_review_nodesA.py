# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import random
import socket
import threading
import time
import tracemalloc
from difflib import SequenceMatcher

import pytest

from core.flows import loop as loop_rounds
from core.flows import memory as mem
from core.flows.expr import MAX_TEXT, ExprError, eval_expr
from core.flows.nodes import _common, audio, automation, benchmark
from core.flows.registry import FlowNodeError

from ._flows_helpers import RouteCtx


def _failure(prompt, reference = "billing"):
    return {"failed_prompt": prompt, "failed_reference": reference, "failed_output": ""}


def test_distinct_keeps_its_answer_and_bounds_the_pairwise_work(monkeypatch):
    def reference(rows):
        kept = []
        for row in rows:
            p, r = (
                loop_rounds._norm(row["failed_prompt"]),
                loop_rounds._norm(row["failed_reference"]),
            )
            if any(
                r == ref and (p == seen or SequenceMatcher(None, p, seen).ratio() >= 0.9)
                for seen, ref, _ in kept
            ):
                continue
            kept.append((p, r, row))
        return [row for *_, row in kept]

    rng = random.Random(3)
    words = "my card was charged twice for one order the package never arrived".split()
    for _ in range(200):
        rows = [
            _failure(" ".join(rng.choices(words, k = rng.randint(1, 8))), rng.choice("ab"))
            for _ in range(rng.randint(0, 12))
        ]
        assert loop_rounds.distinct(rows) == reference(rows)

    # 200 long, alike-looking failures with one reference: all-pairs ratio() would stall the loop.
    calls = []
    real = SequenceMatcher.ratio
    monkeypatch.setattr(SequenceMatcher, "ratio", lambda self: calls.append(1) or real(self))
    alike = "the a billing account refund order customer please help card".split()
    rows = [_failure(" ".join(rng.choices(alike, k = 300))) for _ in range(200)]
    assert len(loop_rounds.distinct(rows)) == 200
    assert len(calls) < 200


def test_streamed_text_matches_visible_so_far_one_delta_at_a_time():
    toks = [
        "<think>",
        "</think>",
        "<THINK>",
        "</Think>",
        "hi ",
        "a<",
        "<thin",
        "k",
        "x>",
        "<",
        "</thi",
        "k>",
    ]
    for trial in range(3000):
        rng = random.Random(trial)
        raw = "".join(rng.choice(toks) for _ in range(rng.randint(0, 12)))
        cuts = sorted(rng.sample(range(len(raw) + 1), min(len(raw) + 1, rng.randint(0, 6))))
        pieces = [raw[a:b] for a, b in zip([0] + cuts, cuts + [len(raw)]) if raw[a:b]]
        stream, shown, text = _common.VisibleStream(), 0, ""
        for piece in pieces:
            # What llm_text sent per delta before it streamed incrementally.
            text += piece
            visible = _common.visible_so_far(text)
            want = visible[shown:] if len(visible) > shown else ""
            shown = max(shown, len(visible))
            assert stream.feed(piece) == want, (pieces, piece)


def test_llm_text_streams_a_long_reply_in_linear_time(monkeypatch):
    from core.flows import caller as flow_caller

    pieces = ["<think>"] + ["plan "] * 4000 + ["</think>"] + ["word "] * 12000

    async def stream_sse(caller, path, body):
        for piece in pieces:
            yield {"choices": [{"delta": {"content": piece}}]}

    async def noop(*a, **k):
        return {}

    async def chat_body(ctx, **k):
        return {}

    scanned = []
    real_open, real_close = _common._OPEN, _common._CLOSE

    class Counting:
        def __init__(self, pattern):
            self.pattern = pattern

        def search(
            self,
            text,
            pos = 0,
        ):
            scanned.append(len(text) - pos)
            return self.pattern.search(text, pos)

    monkeypatch.setattr(_common, "_OPEN", Counting(real_open))
    monkeypatch.setattr(_common, "_CLOSE", Counting(real_close))
    monkeypatch.setattr(flow_caller, "stream_sse", stream_sse)
    monkeypatch.setattr(_common, "ensure_model", noop)
    monkeypatch.setattr(_common, "_chat_body", chat_body)
    deltas = []

    class Ctx:
        caller = None

        def check_cancelled(self):
            pass

        def text_delta(self, port, text):
            deltas.append(text)

    out = asyncio.run(_common.llm_text(Ctx(), model = None, system = "", prompt = "hi"))
    assert out == ("word " * 12000).strip() and "".join(deltas) == "word " * 12000
    # Each delta rescans only its own text (plus a tag's width), never the whole reply.
    assert sum(scanned) < 4 * len("".join(pieces))


def test_benchmark_loads_its_pick_into_chats_main_slot(monkeypatch):
    """Under Keep multiple models loaded a pick that is not the main model goes beside it unless asked for
    the main slot, and Benchmark then refuses the model it loaded itself."""
    state = {"main": "org/X", "kept": None}

    async def ensure(
        kind,
        choice,
        primary = False,
    ):
        repo = (choice or {}).get("repo")
        if repo and repo != state["main"]:
            if primary:
                state["main"] = repo
            else:
                state["kept"] = repo
        ctx.chat_model = None if primary else state["kept"]

    async def resident(ctx, kind):
        return state["main"]

    monkeypatch.setattr(benchmark, "resident_name", resident)

    class Ctx(RouteCtx):
        node_type = "train.benchmark"

    ctx = Ctx(lambda *a: {}, model = {"repo": "org/Y"})
    ctx.inputs = {"dataset": {"kind": "dataset", "source": "recipe", "ref": "job1"}}
    ctx.chat_model = None
    ctx.ensure_model = ensure
    assert asyncio.run(benchmark._load_target(ctx)) == ("org/Y", False)
    assert state == {"main": "org/Y", "kept": None}


def test_concat_past_the_cap_is_refused_before_it_is_built():
    big = "x" * MAX_TEXT
    tracemalloc.start()
    try:
        for op in ("concat", "+"):
            with pytest.raises(ExprError, match = "text too long"):
                eval_expr({"op": op, "args": [{"var": "s"}] * 200}, {"s": big})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * MAX_TEXT


def test_lower_upper_and_concat_of_a_big_value_are_capped():
    items = ["a" * 600_000, "b" * 600_000]
    for op in ("lower", "upper", "concat"):
        with pytest.raises(ExprError, match = "text too long"):
            eval_expr({"op": op, "args": [{"var": "l"}]}, {"l": items})
    # Upper-casing can grow a text ("ß" is "SS").
    with pytest.raises(ExprError, match = "text too long"):
        eval_expr({"op": "upper", "args": [{"var": "s"}]}, {"s": "ß" * 600_000})
    emoji = "\U0001f600" * MAX_TEXT
    assert len(eval_expr({"op": "concat", "args": [{"var": "s"}]}, {"s": emoji})) == MAX_TEXT
    with pytest.raises(ExprError, match = "text too long"):
        eval_expr({"op": "concat", "args": [{"var": "s"}, 1]}, {"s": emoji})


@pytest.mark.parametrize("clip", [b"", b"RIFF", b"junk"])
def test_a_truncated_clip_is_reported_as_not_a_wav(clip):
    with pytest.raises(FlowNodeError, match = "Clip 1 is not a WAV file"):
        audio.concat_wav([clip], 0)


def test_imported_records_with_bad_fields_still_score_and_cap():
    stream = mem.as_stream(
        {
            "records": [
                {
                    "text": "a",
                    "t_access": "yesterday",
                    "importance": {"x": 1},
                    "t_created": [1],
                    "cites": 5,
                },
                {"text": "b", "t_access": "3.5", "importance": "7", "t_created": float("nan")},
                {"text": "c", "t_access": 2, "importance": float("inf"), "cites": ["m0", {"a": 1}]},
            ],
            "since_reflection": "lots",
        }
    )
    a, b, c = stream["records"]
    assert (
        "t_access" not in a and "t_created" not in a and a["importance"] == 5 and a["cites"] == []
    )
    assert b["t_access"] == 3.5 and b["importance"] == 7 and "t_created" not in b
    assert c["t_access"] == 2 and c["importance"] == 5 and c["cites"] == ["m0"]
    assert stream["since_reflection"] == 0.0
    for mode in ("hours", "rank"):
        scores = mem.score(stream["records"], now = 10.0, query = "a", recency_mode = mode)
        assert len(mem.top(stream["records"], scores, 2)) == 2
    mem.cap(stream, 1)
    assert [r["text"] for r in stream["records"]] == ["b"]


def test_stop_ends_a_request_whose_headers_never_finish(monkeypatch):
    from core.inference import tools as web

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]

    sent = []

    def trickle():
        conn, _ = server.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
            # A byte at a time, each inside the socket timeout, until the client hangs up.
            for _ in range(60):
                try:
                    conn.sendall(b"a")
                except OSError:
                    return
                sent.append(1)
                time.sleep(0.05)
            conn.sendall(b"\r\n\r\n")

    server_thread = threading.Thread(target = trickle, daemon = True)
    server_thread.start()
    monkeypatch.setattr(
        web, "_validate_and_resolve_host", lambda host, port: (True, "", ["127.0.0.1"])
    )
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    try:
        with pytest.raises(FlowNodeError, match = "Stopped"):
            automation.guarded_request("GET", f"http://127.0.0.1:{port}/", {}, None, 30, stop)
        server_thread.join(10)
    finally:
        server.close()
    # Stop closed the connection mid-headers instead of waiting for them to finish (3 s of bytes).
    assert len(sent) < 45
