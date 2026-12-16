# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Review fixes in the Flows engine, compiler and caller, and the benchmark parser."""

import copy
import os

import httpx
import pytest

from core.flows import caller as flow_caller
from core.flows import engine as engine_mod
from core.flows.compiler import compile_flow, model_needs, parse_document
from core.flows.specs import SPECS_BY_TYPE

from ._flows_helpers import BASE_HANDLERS, doc, edge, make_engine, node, run_async, run_doc
from ._flows_recipe_helpers import recipe_flow


def test_a_dangling_link_in_a_model_folder_keeps_its_fingerprint(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    os.symlink(tmp_path / "gone.bin", tmp_path / "shard.bin")
    before = engine_mod._local_fingerprint(str(tmp_path))
    assert before is not None
    (tmp_path / "config.json").write_text('{"edited": true}')
    os.utime(tmp_path / "config.json", ns = (1, 2_000_000_000))
    assert engine_mod._local_fingerprint(str(tmp_path)) != before


def test_a_folder_the_account_may_not_load_is_never_walked(tmp_path, monkeypatch):
    from utils.account_context import AccountContext, bind_account, reset_account

    (tmp_path / "a.bin").write_bytes(b"x")
    walked = []
    monkeypatch.setattr(engine_mod.os, "walk", lambda *a, **k: walked.append(a) or iter(()))
    token = bind_account(AccountContext("bob-flows", "bob"))
    try:
        first = engine_mod._local_fingerprint(str(tmp_path))
        second = engine_mod._local_fingerprint(str(tmp_path))
    finally:
        reset_account(token)
    assert walked == []
    assert first != second  # no cached output of it is ever reused


def test_a_huge_folder_stops_the_walk_and_is_never_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_mod, "FINGERPRINT_MAX_FILES", 3)
    for i in range(5):
        (tmp_path / f"f{i}").write_bytes(b"x")
    first = engine_mod._local_fingerprint(str(tmp_path))
    assert first[0][0] == "unbounded"
    assert engine_mod._local_fingerprint(str(tmp_path)) != first


def test_a_saved_recipe_keeps_its_baked_step():
    flow = recipe_flow()
    generate = next(n["id"] for n in flow["nodes"] if n["type"] == "recipe.generate")
    flow["baked"] = {generate: {"dataset": "made"}}
    plan = compile_flow(flow)
    kept = engine_mod.without_stale_baked(flow, copy.deepcopy(flow), plan)
    assert list(kept["baked"]) == [generate]


def test_an_edited_recipe_column_still_drops_the_baked_step():
    from ._flows_recipe_helpers import recipe_column

    saved = recipe_flow()
    generate = next(n["id"] for n in saved["nodes"] if n["type"] == "recipe.generate")
    saved["baked"] = {generate: {"dataset": "made"}}
    edited = copy.deepcopy(saved)
    column = next(n for n in edited["nodes"] if n["id"] == recipe_column(saved, "sql_prompt")["id"])
    column["params"]["column"]["prompt"] = "Something else entirely"
    assert engine_mod.without_stale_baked(edited, saved, compile_flow(edited))["baked"] == {}


def test_a_run_key_is_deleted_not_left_inactive(tmp_path, monkeypatch):
    import secrets
    import sqlite3

    from auth import policy, storage
    from utils.account_context import AccountContext

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    try:
        storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(32))
        alice = storage.issue_account_setup_code(username = "alice")["account"]
        account = AccountContext(alice["account_id"], "alice", "user")
        token, key_id = flow_caller.mint_run_key(account)
        assert storage.validate_api_key_account(token, touch = False) is not None
        flow_caller.revoke_run_key(key_id)
        assert storage.validate_api_key_account(token, touch = False) is None
        conn = sqlite3.connect(tmp_path / "auth.db")
        try:
            found = conn.execute("SELECT COUNT(*) FROM api_keys WHERE id = ?", (key_id,))
            assert found.fetchone() == (0,)
        finally:
            conn.close()
    finally:
        policy.invalidate_account_cache()


def test_model_needs_skips_a_non_string_repo_or_variant():
    parsed, errors = parse_document(
        doc(
            [
                node("a", "llm.generate", model = {"repo": 5}),
                node("b", "llm.generate", model = {"repo": "unsloth/x", "variant": 7}),
            ]
        )
    )
    assert not errors, errors
    needs = model_needs(compile_flow(parsed))
    assert needs == [{"kind": "chat", "repo": "unsloth/x", "variant": None}]


@run_async
async def test_an_unnamed_flow_output_is_returned_as_result():
    eng = make_engine(dict(BASE_HANDLERS))
    d = doc(
        [node("a", "input.text", value = "hi"), node("o", "output.result")],
        [edge("a", "text", "o", "value")],
    )
    rs = await run_doc(eng, d)
    assert rs.status == "completed"
    assert rs.outputs == {"result": "hi"}


def test_a_run_key_outlives_a_spare_that_starts_the_longest_run():
    from core.flows.schema import MAX_RUN_SECONDS

    lifetime = flow_caller.FLOW_KEY_LIFETIME.total_seconds()
    assert lifetime > MAX_RUN_SECONDS + engine_mod.SPARE_KEY_IDLE_S


def test_flows_reach_only_the_hub_routes_nodes_call():
    url = lambda p: httpx.URL("http://studio" + p)  # noqa: E731
    for path in ("/api/hub/datasets/upload", "/api/hub/download-status", "/api/hub/gguf-variants"):
        flow_caller.checked_path(url(path), "POST")
    for path in ("/api/hub/local/delete", "/api/hub/scan-folders"):
        with pytest.raises(RuntimeError):
            flow_caller.checked_path(url(path), "POST")


def test_mc2_counts_a_sample_with_most_of_the_mass_on_true_answers():
    from core.benchmark.parse import _sample_correct

    assert _sample_correct({"mc2": 0.8}) is True
    assert _sample_correct({"mc2": 0.3}) is False
    assert _sample_correct({"f1": 0.6}) is False and _sample_correct({"f1": 1.0}) is True


def test_numeric_strings_meet_the_min_and_max():
    spec = SPECS_BY_TYPE["logic.random_pick"]
    assert engine_mod.param_values(spec, {"params": {"count": "1000000000"}})["count"] == 256
    assert engine_mod.param_values(spec, {"params": {"count": " 3 "}})["count"] == 3
    # Not a number at all: left for the handler to refuse, as before.
    assert engine_mod.param_values(spec, {"params": {"count": "lots"}})["count"] == "lots"
