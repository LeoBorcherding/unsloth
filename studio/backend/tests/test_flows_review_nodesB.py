# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import tracemalloc

import pytest

from core.flows import notebook_import, recipe_compile, recipe_import
from core.flows.nodes import output, table as T, text, training, video
from core.flows.registry import FlowNodeError


class Ctx:
    def __init__(
        self,
        answer,
        inputs = None,
        params = None,
    ):
        self.answer, self.calls, self.hooks = answer, [], []
        self.inputs, self.params = inputs or {}, params or {}
        self.seed, self.node_id = 7, "n1"

    async def call(self, method, path, **kw):
        self.calls.append((method, path, kw.get("json")))
        return self.answer(method, path, kw.get("json"))

    def on_cancel(self, fn):
        self.hooks.append(fn)

    def check_cancelled(self):
        pass

    def set_status(self, *a, **k):
        pass

    def progress(self, *a, **k):
        pass

    def log(self, *a, **k):
        pass

    async def ensure_model(self, *a, **k):
        return None


@pytest.mark.parametrize("fmt", ["../../train/stop", "base", "gguf/../../x"])
def test_export_refuses_a_format_outside_the_three_routes(fmt):
    ctx = Ctx(lambda *a: pytest.fail("no route should be called"))
    ctx.inputs = {"checkpoint": {"kind": "checkpoint", "name": "run-1"}}
    ctx.params = {"format": fmt}
    with pytest.raises(FlowNodeError, match = "Export format"):
        asyncio.run(training.export(ctx))
    assert ctx.calls == []


def _video_ctx(statuses):
    it = iter(statuses)

    def answer(method, path, body):
        if method == "POST" and path == "/v1/videos":
            return {"id": "vid1"}
        if method == "GET":
            got = next(it)
            if isinstance(got, Exception):
                raise got
            return got
        return {}

    return Ctx(answer, inputs = {"prompt": "a cat"})


def test_video_survives_one_missed_status_read(monkeypatch):
    monkeypatch.setattr(video, "POLL_S", 0)
    ctx = _video_ctx(
        [
            FlowNodeError("connection reset"),
            {"status": "in_progress", "progress": 50},
            {"status": "completed", "progress": 100, "seed": 3},
        ]
    )
    out = asyncio.run(video.generate(ctx))
    assert out["video"]["ref"] == "video:vid1" and out["video"]["seed"] == 3


def test_video_cancels_the_render_when_it_stops_polling(monkeypatch):
    monkeypatch.setattr(video, "POLL_S", 0)
    ctx = _video_ctx([FlowNodeError("down")] * 5)
    with pytest.raises(FlowNodeError, match = "down"):
        asyncio.run(video.generate(ctx))
    assert ("POST", "/api/inference/video/generate/cancel", {"video_id": "vid1"}) in ctx.calls


def test_embed_rank_batches_inputs_and_skips_empty_strings():
    sent = []

    def answer(method, path, body):
        batch = body["input"]
        sent.append(batch)
        return {
            "data": [
                {"index": i, "embedding": [1.0, 0.0] if t in ("q", "match") else [0.0, 1.0]}
                for i, t in enumerate(batch)
            ]
        }

    items = [f"item {i}" for i in range(3000)] + ["", "match"]
    ctx = Ctx(answer, inputs = {"query": "q", "items": items}, params = {"top_k": 2})
    out = asyncio.run(text.embed_rank(ctx))
    assert out["best"] == "match"
    assert all(0 < len(b) <= 2048 and "" not in b for b in sent)
    assert sum(len(b) for b in sent) == 3002  # the query plus every non-empty item, once


def _chain(n):
    # c0 reads c1, c1 reads c2, ...: listed first, so each visit descends the whole chain.
    return [
        {
            "name": f"c{i}",
            "column_type": "expression",
            "expr": "{{ c%d }}" % (i + 1) if i < n - 1 else "1",
        }
        for i in range(n)
    ]


def test_a_long_reference_chain_compiles_and_imports_without_recursing():
    columns = _chain(1500)
    graph = {
        "kind": "recipe_graph",
        "version": 1,
        "group": {"id": "g"},
        "nodes": [
            {"id": str(i), "type": recipe_import.COLUMN_TYPE, "group": "g", "params": {"column": c}}
            for i, c in enumerate(columns)
        ],
    }
    assert len(recipe_compile.compile_recipe(graph)["recipe"]["columns"]) == 1500
    depths = recipe_import._depths(columns, {c["name"] for c in columns})
    assert depths[0] == 1499 and depths[-1] == 0


def test_a_reference_loop_is_still_named():
    columns = _chain(3)
    columns[-1]["expr"] = "{{ c0 }}"
    graph = {
        "kind": "recipe_graph",
        "version": 1,
        "group": {"id": "g"},
        "nodes": [
            {"id": str(i), "type": recipe_import.COLUMN_TYPE, "group": "g", "params": {"column": c}}
            for i, c in enumerate(columns)
        ],
    }
    with pytest.raises(recipe_compile.RecipeCompileError, match = "c0 -> c1 -> c2 -> c0"):
        recipe_compile.compile_recipe(graph)


@pytest.mark.parametrize(
    "src",
    ["x = " + " + ".join(["a"] * 3000), "x = " + "-" * 200_000 + "1"],
    ids = ["deep-visit", "parser-overflow"],
)
def test_a_cell_too_deep_to_read_is_skipped_not_a_server_error(src):
    data = json.dumps({"cells": [{"cell_type": "code", "source": src}]}).encode()
    _doc, report = notebook_import.read_notebook(data)
    assert "1 code cell(s) could not be read and were skipped" in report["approximated"]


def test_names_media_reads_string_leaves_only(tmp_path):
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    blob = os.urandom(2 << 20)
    rows = 8
    file = tmp_path / "rows.parquet"
    pq.write_table(
        pa.table(
            {
                "text": ["plain"] * rows,
                "image": [{"bytes": blob, "path": None}] * (rows - 1)
                + [{"bytes": blob, "path": "x.png"}],
            }
        ),
        file,
    )
    tracemalloc.start()
    try:
        assert training._names_media(str(file))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The image bytes (16 MB) are never turned into Python objects.
    assert peak < 4 << 20
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"text": ["no media"], "blob": [b"cat.png"]}), plain)
    assert not training._names_media(str(plain))


def test_list_and_dict_cells_group_compare_and_chart():
    table = T.make_table(
        [
            {"tags": ["a", "b"], "cfg": {"k": 1}, "score": 1.0},
            {"tags": ["a", "b"], "cfg": {"k": 1}, "score": 3.0},
            {"tags": ["c"], "cfg": {"k": 2}, "score": 5.0},
        ]
    )
    summary = T.aggregate(table, ["tags"], ["score"], "mean")
    assert [(r["tags"], r["score"]) for r in summary["rows"]] == [(["a", "b"], 2.0), (["c"], 5.0)]
    base = T.make_table([{"cfg": {"k": 1}, "score": 2.0}, {"cfg": {"k": 2}, "score": 4.0}])
    by_cfg = T.aggregate(table, ["cfg"], ["score"], "mean")
    deltas = T.compare(by_cfg, base, ["cfg"], "score")
    assert [r["delta"] for r in deltas["rows"]] == [0.0, 1.0]
    plot = T.chart(summary, "tags", ["score"], kind = "bar", group = None, error = None)
    assert plot["x"] == [["a", "b"], ["c"]] and plot["series"][0]["y"] == [2.0, 5.0]
    grouped = T.chart(table, "score", ["score"], kind = "line", group = "cfg", error = None)
    assert [s["name"] for s in grouped["series"]] == [str({"k": 1}), str({"k": 2})]


def test_an_oversized_evaluation_split_is_refused_before_it_is_read(monkeypatch):
    import datasets

    class Huge:
        def __len__(self):
            return training.EVAL_MAX_ROWS + 1

        def to_list(self):
            pytest.fail("the whole split was read")

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: Huge())
    with pytest.raises(FlowNodeError, match = r"test\[:10000\]"):
        training._eval_rows({"ref": "org/data"}, None, "test")


def test_save_to_library_leaves_media_already_in_a_folder_where_it_is():
    def answer(method, path, body):
        if path == "/api/library":
            return {
                "folders": [{"id": "f-flows", "name": "Flows"}, {"id": "f-mine", "name": "Mine"}],
                "items": [
                    {"id": "image:picked", "folderId": "f-mine"},
                    {"id": "image:fresh", "folderId": None},
                ],
            }
        return {"ok": True}

    ctx = Ctx(
        answer,
        inputs = {
            "value": [
                {"kind": "image", "ref": "image:picked"},
                {"kind": "image", "ref": "image:fresh"},
            ]
        },
    )
    out = asyncio.run(output.library(ctx))
    assert out == {"saved": ["image:picked", "image:fresh"]}
    moved = [body for method, _, body in ctx.calls if method == "PATCH"]
    assert moved == [{"id": "image:fresh", "folderId": "f-flows"}]
