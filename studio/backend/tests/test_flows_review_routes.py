# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import copy
import json
from datetime import datetime

import pytest

from core.flows import triggers
from core.flows.compiler import parse_document
from core.flows.nodes import story as story_nodes
from core.flows.registry import FlowNodeError
from core.flows.story import (
    StoryCompileError,
    compile_story_report,
    repair_generated,
    repair_live_scene,
)
from core.inference import gpu_arbiter
from storage import flows_db

from ._flows_helpers import doc, flows_test_client, node
from ._flows_recipe_helpers import recipe_flow
from .flows_player_fakes import FakeCtx, run
from .mcp_harness import run_tool
from .test_flows_story import _raw_story


def test_a_starred_day_field_makes_cron_need_both_days():
    # Real cron ORs the two day fields only when neither starts with "*"; "*/2" counts as "*".
    odd_mondays = triggers.parse_cron("0 9 */2 * 1")
    assert not triggers.cron_matches(odd_mondays, datetime(2026, 10, 26, 9, 0))  # even Monday
    assert not triggers.cron_matches(odd_mondays, datetime(2026, 10, 13, 9, 0))  # odd Tuesday
    assert triggers.cron_matches(odd_mondays, datetime(2026, 10, 19, 9, 0))  # odd Monday
    # Both restricted without "*": either is enough, even when one lists every day.
    every_day = triggers.parse_cron("0 9 1-31 * 1")
    assert triggers.cron_matches(every_day, datetime(2026, 10, 27, 9, 0))
    sundays = triggers.parse_cron("0 9 * * 0")
    assert not triggers.cron_matches(sundays, datetime(2026, 10, 1, 9, 0))


@pytest.fixture
def client(monkeypatch):
    with flows_test_client(monkeypatch) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d: d["nodes"].append("x"),
        lambda d: d["notes"].append({"id": "n", "rect": ["a", 0, 1, 1]}),
        lambda d: d["edges"].append(7),
    ],
)
def test_recipe_export_answers_a_malformed_doc_with_400(client, spoil):
    bad = recipe_flow()
    body = {"doc": bad, "group_id": "recipe"}
    assert client.post("/api/flows/export/recipe", json = body).is_success
    spoil(bad)
    out = client.post("/api/flows/export/recipe", json = body)
    assert out.status_code == 400, out.text


def test_two_creates_with_one_id_never_overwrite(client, monkeypatch):
    first = client.post("/api/flows/", json = {"doc": doc([node("a", "input.text")], id = "race")})
    assert first.status_code == 200 and first.json()["id"] == "race"
    with monkeypatch.context() as race:
        # The race window: the second create's existence check ran before the first one saved.
        race.setattr(flows_db, "get_flow", lambda flow_id: None)
        race.setattr(flows_db, "flow_deleted", lambda flow_id: False)
        second = client.post(
            "/api/flows/",
            json = {"doc": doc([node("b", "input.text")], id = "race", name = "Second")},
        )
    assert second.status_code == 200 and second.json()["id"] != "race"
    kept = flows_db.get_flow("race")
    assert [n["id"] for n in kept["doc"]["nodes"]] == ["a"]


def test_insert_flow_refuses_a_taken_or_deleted_id():
    made = parse_document(doc([], id = "ins-1"))[0]
    assert flows_db.insert_flow(made)["id"] == "ins-1"
    assert flows_db.insert_flow(made) is None
    flows_db.delete_flow("ins-1")
    assert flows_db.insert_flow(made) is None


def test_a_live_scene_with_bad_llm_shapes_repairs_or_fails_cleanly():
    state = {
        "story": {
            "characters": ["junk", {"id": "mo", "name": "Mo"}],
            "scenes": ["x", {"id": "porch"}],
        },
        "scene_id": "porch",
    }
    raw = {
        "title": "T",
        "lines": [{"speaker": "Mo", "text": "hi"}],
        "choices": [
            {"text": "Go", "goto": ["porch"], "effects": 3},
            {"text": "Home", "goto": "porch"},
        ],
    }
    scene = repair_live_scene(raw, state)
    assert scene["choices"][0]["goto"].startswith("gen_") and scene["choices"][1]["goto"] == "porch"
    assert scene["lines"][0]["speaker"] == "mo"
    assert repair_live_scene({"title": "T", "lines": "oops", "choices": {"a": 1}}, state)["choices"]
    with pytest.raises(StoryCompileError):
        repair_live_scene(raw, {"story": {"characters": [{"id": 5, "name": "Mo"}]}})


def test_next_scene_turns_a_bad_shape_into_a_retryable_error():
    state = {"story": {"characters": ["junk", {"id": 5, "name": "Mo", "expressions": 3}]}}
    raw = {"title": "T", "lines": [{"speaker": "Mo", "text": "hi"}], "choices": []}
    ctx = FakeCtx("story.next_scene", inputs = {"state": state}, llm = lambda **kw: raw)
    with pytest.raises(FlowNodeError) as caught:
        run(story_nodes.story_next_scene(ctx))
    assert caught.value.retryable


def test_compiling_the_story_leaves_the_run_outputs_alone():
    manifest = repair_generated(_raw_story(), seed = 1)
    manifest["scenes"][0]["choices"].append({"id": "lost", "text": "Lost", "goto": "nowhere"})
    outputs = {"gen": {"story": manifest}}
    before = copy.deepcopy(outputs)
    story_doc = {
        "id": "f",
        "name": "S",
        "nodes": [{"id": "gen", "type": "story.generator", "v": 1, "params": {}, "pos": [0, 0]}],
        "edges": [],
    }
    compiled, warnings = compile_story_report(story_doc, outputs)
    assert all(c["goto"] != "nowhere" for c in compiled["scenes"][0]["choices"])
    assert any("missing scene" in w for w in warnings)
    assert outputs == before


def test_a_lease_refusal_names_no_ttl_as_time_left():
    refusal = gpu_arbiter.GpuLeaseHeldError("Evaluate Model", 24 * 3600.0)
    assert str(refusal) == "Evaluate Model is using the GPU. Try again when it finishes."
    assert refusal.retry_after == 300


def _finished_run(run_id: str, flow: str, created: int) -> None:
    flows_db.create_run(run_id, flow, {})
    conn = flows_db.get_connection()
    try:
        conn.execute(
            "UPDATE flow_runs SET created_at = ?, status = 'completed' WHERE id = ?",
            (created, run_id),
        )
        conn.commit()
    finally:
        conn.close()


def test_old_run_rows_go_once_nothing_needs_them(monkeypatch):
    monkeypatch.setattr(flows_db, "RUN_ROWS_KEPT", 3)
    flow = "rows-cap"
    ids = [f"rows-{i:02d}" for i in range(6)]
    for i, run_id in enumerate(ids):
        _finished_run(run_id, flow, i)
        if i == 0:
            flows_db.write_batch(run_id, [], [("only", "done", {"v": "first"}, None)], [])
    flows_db.create_run("rows-live", flow, {})
    flows_db.prune_runs(flow, keep = 2)
    # The newest 3 rows stay (the live run is one); rows-00 holds node "only"'s output too.
    assert [flows_db.get_run(r) is not None for r in ids] == [True, False, False, False, True, True]
    assert flows_db.get_run("rows-live") is not None
    assert flows_db.node_output_history(flow, "only")[0]["outputs"] == {"v": "first"}


def test_finished_recipe_runs_are_capped_per_node(monkeypatch):
    monkeypatch.setattr(flows_db, "RECIPE_RUNS_KEPT", 2)
    flow = "recipe-cap"
    for i in range(4):
        status = "running" if i == 0 else "completed"
        flows_db.save_recipe_run(flow, "gen", {"id": f"rr-{i}", "createdAt": i, "status": status})
    flows_db.save_recipe_run(flow, "other", {"id": "rr-o", "createdAt": 0, "status": "completed"})
    flows_db.prune_runs(flow)
    assert [r["id"] for r in flows_db.recipe_runs(flow, "gen")] == ["rr-3", "rr-2", "rr-0"]
    assert [r["id"] for r in flows_db.recipe_runs(flow, "other")] == ["rr-o"]


def test_run_flow_forwards_the_callers_hugging_face_token(monkeypatch):
    payloads = {
        ("POST", "/api/flows/{flow_id}/runs"): {"run_id": "run-1"},
        ("GET", "/api/flows/runs/{run_id}"): {
            "run": {"id": "run-1", "flow_id": "f1", "status": "completed", "outputs": {}},
            "nodes": {},
            "last_seq": 1,
        },
    }
    _, studio = run_tool(
        monkeypatch,
        payloads,
        "run_flow",
        {"flow_id": "f1"},
        headers = {"X-Unsloth-HF-Token": "hf_caller"},
    )
    sent = [c for c in studio.state.calls if c[1] == "/api/flows/f1/runs"]
    assert sent and sent[0][2].get("x-unsloth-hf-token") == "hf_caller"
    assert json.loads(sent[0][3]) == {"params": {}}
