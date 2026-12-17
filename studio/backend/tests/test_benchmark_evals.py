# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sqlite3
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from core.benchmark import orchestrator as orch
from core.benchmark.parse import extract_samples, parse_run_summary, pick_default_metric
from core.benchmark.resolve import resolve_model_details
from routes import benchmark as benchmark_routes
from utils.account_context import AccountContext, run_as


@pytest.fixture(autouse = True)
def _known_tasks(monkeypatch):
    # The real index needs lm_eval and takes seconds; runs here only need their task listed.
    known = [benchmark_routes.BenchmarkTaskInfo(id = i, name = i) for i in ("arc_easy", "mmlu")]
    monkeypatch.setattr(benchmark_routes, "_task_cache", known)


# Shapes as lm_eval 0.4.x writes them: "<metric>,<filter>" plus "<metric>_stderr,<filter>".
ARC_RESULTS = {
    "results": {
        "arc_easy": {
            "alias": "arc_easy",
            "acc,none": 0.62,
            "acc_stderr,none": 0.0099,
            "acc_norm,none": 0.58,
            "acc_norm_stderr,none": 0.0101,
        }
    },
    "n-shot": {"arc_easy": 0},
    "n-samples": {"arc_easy": {"original": 2376, "effective": 2}},
    "samples": {
        "arc_easy": [
            {
                "doc_id": 0,
                "doc": {"question": "Which is a liquid?", "choices": {"text": ["ice", "water"]}},
                "target": 1,
                "resps": [[[-2.5, False]], [[-0.3, True]]],
                "filtered_resps": [[-2.5, False], [-0.3, True]],
                "acc": 1.0,
                "acc_norm": 1.0,
            }
        ]
    },
}

GSM8K_RESULTS = {
    "results": {
        "gsm8k": {
            "alias": "gsm8k",
            "exact_match,strict-match": 0.25,
            "exact_match_stderr,strict-match": 0.04,
            "exact_match,flexible-extract": 0.3,
            "exact_match_stderr,flexible-extract": 0.05,
        }
    },
    "samples": {
        "gsm8k": [
            {
                "doc_id": 3,
                "doc": {"question": "2+2?"},
                "target": "#### 4",
                "resps": [["The answer is 4"]],
                "filtered_resps": ["4"],
                "exact_match,strict-match": 1.0,
            }
        ]
    },
}


def test_loglikelihood_metrics_keep_filter_suffix_and_stderr():
    summary = parse_run_summary("benchmark_arc_easy_20261002_120000", ARC_RESULTS)
    by_name = {m["name"]: m for m in summary["metrics"]}
    assert set(by_name) == {"acc,none", "acc_norm,none"}
    assert by_name["acc,none"]["stderr"] == "0.0099"
    assert pick_default_metric(summary["metrics"]) == "acc_norm,none"


def test_generation_stderr_rows_are_not_metrics():
    summary = parse_run_summary("benchmark_gsm8k_20261002_120000", GSM8K_RESULTS)
    names = [m["name"] for m in summary["metrics"]]
    assert names == ["exact_match,strict-match", "exact_match,flexible-extract"]
    assert summary["metrics"][0]["stderr"] == "0.04"
    assert pick_default_metric(summary["metrics"]) == "exact_match,strict-match"


@pytest.mark.parametrize("results,task", [(ARC_RESULTS, "arc_easy"), (GSM8K_RESULTS, "gsm8k")])
def test_samples_fit_the_text_columns(results, task):
    samples = extract_samples(results, task)
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE eval_samples (run_id TEXT, doc_id INTEGER, question TEXT, target TEXT,"
        " response TEXT, raw_response TEXT, correct INTEGER)"
    )
    conn.executemany(
        "INSERT INTO eval_samples VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "r",
                s["doc_id"],
                s["question"],
                s["target"],
                s["response"],
                s["raw_response"],
                int(s["correct"]),
            )
            for s in samples
        ],
    )
    assert conn.execute("SELECT COUNT(*) FROM eval_samples").fetchone()[0] == 1
    if task == "arc_easy":
        assert json.loads(samples[0]["response"]) == [[-2.5, False], [-0.3, True]]
    else:
        assert samples[0]["response"] == "4"


def test_run_targets_the_bound_studio_address():
    kwargs = resolve_model_details(
        "model.gguf", task = "arc_easy", server_url = "http://127.0.0.1:18921"
    )
    assert kwargs["model"] == "unsloth-studio-gguf"
    assert kwargs["model_args"]["base_url"] == "http://127.0.0.1:18921"

    req = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 18921)))
    assert benchmark_routes._studio_base_url(req) == "http://127.0.0.1:18921"
    req.app.state.server_request_host = "::1"
    assert benchmark_routes._studio_base_url(req) == "http://[::1]:18921"
    req.app.state.server_port = None
    assert benchmark_routes._studio_base_url(req) is None
    # Native TLS: server_port speaks HTTPS, so lm_eval dials the plain loopback listener.
    req.app.state.server_port = 18921
    req.app.state.loopback_http_port = 18922
    assert benchmark_routes._studio_base_url(req) == "http://127.0.0.1:18922"


def _orchestrator(monkeypatch, task):
    monkeypatch.setattr(orch, "_run_benchmark_task", task)
    return orch.BenchmarkOrchestrator()


def test_successful_run_stays_active_until_finished(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {"t": {}}})
    seq = backend.get_op_seq() + 1
    assert backend.run({}) == {"results": {"t": {}}}
    assert backend.is_active() and backend.get_last_op_status() is None
    backend.finish(op_seq = seq + 1)  # stale: another run's sequence
    assert backend.is_active()
    backend.finish(op_seq = seq)
    assert not backend.is_active()
    assert (backend.get_last_op_status(), backend.get_op_seq()) == ("success", seq)


def test_failed_and_cancelled_runs_report_their_outcome(monkeypatch):
    def boom(params):
        raise ValueError("server said 401")

    backend = _orchestrator(monkeypatch, boom)
    with pytest.raises(RuntimeError, match = "401"):
        backend.run({})
    assert not backend.is_active()
    assert backend.get_last_op_status() == "error"

    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: release.wait(5) or {"results": {}})
    result = {}
    worker = threading.Thread(target = lambda: result.setdefault("r", backend.run({})))
    worker.start()
    while not backend.is_active():
        pass
    assert backend.cancel()
    worker.join(5)
    release.set()
    assert result["r"] == {}
    assert backend.was_cancelled() and backend.get_last_op_status() == "cancelled"
    backend.finish()
    assert backend.get_last_op_status() == "cancelled"


def test_another_accounts_run_is_hidden(monkeypatch):
    backend = SimpleNamespace(_result_account = AccountContext("alice-id", "alice"))
    bob = AccountContext("bob-id", "bob")
    monkeypatch.setattr(benchmark_routes, "_has_managed_accounts", lambda: True)
    assert benchmark_routes._run_hidden_from(backend, bob)
    assert not benchmark_routes._run_hidden_from(backend, backend._result_account)
    monkeypatch.setattr(benchmark_routes, "_has_managed_accounts", lambda: False)
    assert not benchmark_routes._run_hidden_from(backend, bob)


def test_run_records_the_starting_account(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    alice = AccountContext("alice-id", "alice")
    run_as(alice, backend.run, {})
    assert backend._result_account == alice


def test_studio_gguf_backend_authenticates_and_uses_v1_tokenize():
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body):
            seen.append((self.command, self.path.split("?")[0], self.headers.get("Authorization")))
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._reply({"total_slots": 4})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self._reply({"tokens": [1, 2, 3]})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    try:
        lm = StudioGGUFLM(
            base_url = f"http://127.0.0.1:{server.server_port}", model = "m.gguf", api_key = "sk-test"
        )
        assert lm._tokenize("hello", False) == [1, 2, 3]
        assert lm._detect_total_slots() == 4
    finally:
        server.shutdown()
    assert ("POST", "/v1/tokenize", "Bearer sk-test") in seen
    assert ("GET", "/props", "Bearer sk-test") in seen


def test_studio_evals_do_not_inherit_chat_sampling(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    lm = StudioGGUFLM(base_url = "http://localhost:8888", parallel = 1)
    seen = []

    def post(url, *, json, timeout):
        seen.append((url, json))
        return SimpleNamespace(
            raise_for_status = lambda: None,
            json = lambda: {"choices": [{"text": " answer\n\n"}]},
        )

    monkeypatch.setattr(lm._session, "post", post)
    # The pinned harness strips the reply; its whitespace handling is not what this test is about.
    assert lm._generate_one(("Question: 2+2?\nAnswer:", {})).strip() == "answer"
    body = seen[0][1]
    assert body["presence_penalty"] == 0.0
    assert body["frequency_penalty"] == 0.0
    assert body["repeat_penalty"] == 1.0
    assert (body["top_p"], body["top_k"], body["min_p"]) == (1.0, 0, 0.0)
    assert body["temperature"] == 0.0


def test_studio_scoring_requests_use_neutral_defaults_without_mutating_payload(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    lm = StudioGGUFLM(base_url = "http://localhost:8888", parallel = 1)
    seen = []

    def post(url, *, json, timeout):
        seen.append(json)
        return SimpleNamespace(raise_for_status = lambda: None, json = lambda: {"tokens": [1]})

    monkeypatch.setattr(lm._session, "post", post)
    payload = {"prompt": [1, 2], "logit_bias": [[3, 100]], "max_tokens": 1}
    lm._post_with_retries(lm.completions_url, payload)
    assert seen[-1]["presence_penalty"] == 0.0
    assert seen[-1]["repeat_penalty"] == 1.0
    assert "presence_penalty" not in payload
    # A value the request sets wins over the neutral default.
    lm._post_with_retries(
        lm.completions_url, {"prompt": [1], "presence_penalty": 0.25, "repeat_penalty": 1.1}
    )
    assert (seen[-1]["presence_penalty"], seen[-1]["repeat_penalty"]) == (0.25, 1.1)
    lm._tokenize("hello", False)
    assert "presence_penalty" not in seen[-1]


def test_run_from_an_executor_records_the_requesting_account(monkeypatch):
    # The route runs backend.run in an executor thread, which does not inherit
    # the request's account context; it passes the account explicitly.
    import asyncio

    from utils.account_context import arun_as

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    alice = AccountContext("alice-id", "alice")

    async def route_like():
        from utils.account_context import current_account

        account = current_account()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: backend.run({}, account))

    asyncio.run(arun_as(alice, route_like()))
    assert backend._result_account == alice


GROUP_RESULTS = {
    "results": {
        "mmlu_anatomy": {"alias": "anatomy", "acc,none": 0.0, "acc_stderr,none": "N/A"},
        "mmlu_astronomy": {"alias": "astronomy", "acc,none": 1.0, "acc_stderr,none": "N/A"},
    },
    "groups": {
        "mmlu": {
            "alias": "mmlu",
            "acc,none": 0.5,
            "acc_stderr,none": 0.1,
            "sample_count": {"acc,none": 2},
        }
    },
    "group_subtasks": {"mmlu": ["mmlu_stem"], "mmlu_stem": ["mmlu_anatomy", "mmlu_astronomy"]},
    "configs": {"mmlu_anatomy": {"metadata": {"model": "m.gguf"}}, "mmlu_astronomy": {}},
    "n-shot": {"mmlu_anatomy": 0, "mmlu_astronomy": 0},
    "n-samples": {
        "mmlu_anatomy": {"original": 135, "effective": 1},
        "mmlu_astronomy": {"original": 152, "effective": 1},
    },
    "samples": {
        "mmlu_anatomy": [
            {
                "doc_id": 0,
                "doc": {"question": "q1"},
                "target": 0,
                "filtered_resps": [[-1.0, False]],
                "acc": 0.0,
            }
        ],
        "mmlu_astronomy": [
            {
                "doc_id": 0,
                "doc": {"question": "q2"},
                "target": 1,
                "filtered_resps": [[-0.1, True]],
                "acc": 1.0,
            }
        ],
    },
}


def test_group_task_stores_the_group_score_and_every_subtask_sample():
    summary = parse_run_summary("benchmark_mmlu_20261002_120000", GROUP_RESULTS, task = "mmlu")
    assert (summary["task"], summary["model"], summary["n_samples"]) == ("mmlu", "m.gguf", 2)
    assert summary["metrics"] == [{"name": "acc,none", "score": 0.5, "stderr": "0.1"}]
    samples = extract_samples(GROUP_RESULTS, "mmlu")
    assert [s["question"] for s in samples] == ["q1", "q2"]
    assert len({s["doc_id"] for s in samples}) == 2


def test_samples_without_a_question_show_the_prompt():
    data = {
        "results": {"hellaswag": {"acc,none": 1.0}},
        "samples": {
            "hellaswag": [
                {
                    "doc_id": 0,
                    "doc": {"ctx": "A man is on a roof. He"},
                    "target": 3,
                    "arguments": [
                        ["A man is on a roof. He", " jumps."],
                        ["A man is on a roof. He", " sits."],
                    ],
                    "filtered_resps": [[-2.0, False], [-1.0, True]],
                    "acc": 1.0,
                }
            ]
        },
    }
    assert extract_samples(data, "hellaswag")[0]["question"] == "A man is on a roof. He"


def test_a_stopped_run_holds_the_slot_until_its_worker_exits(monkeypatch):
    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: (release.wait(5), {"results": {}})[1])
    worker = threading.Thread(target = lambda: backend.run({}))
    worker.start()
    while not backend.is_active():
        pass
    assert backend.cancel()
    worker.join(5)
    assert not backend.is_active() and backend.is_draining()
    assert backend.try_begin() is None
    release.set()
    deadline = time.time() + 5
    while backend.is_draining() and time.time() < deadline:
        time.sleep(0.01)
    assert backend.try_begin() is not None


def test_a_run_stopped_before_it_submits_never_reaches_the_worker(monkeypatch):
    calls = []
    backend = _orchestrator(monkeypatch, lambda params: calls.append(params) or {"results": {}})
    seq = backend.try_begin()
    assert backend.cancel()  # Stop lands between the route's claim and run()
    assert backend.run({"x": 1}, op_seq = seq) == {}
    assert not backend.is_draining() and calls == []
    assert backend.try_begin() is not None


def test_the_summary_names_the_model_from_the_runs_own_args():
    data = {
        "results": {"copa": {"acc,none": 0.8}},
        "configs": {"copa": {"metadata": {"version": 1.0}}},
        "config": {"model": "unsloth-studio-gguf", "model_args": {"model": "Qwen3-4B Q4_K_M"}},
    }
    assert parse_run_summary("benchmark_copa_20261002_120000", data)["model"] == "Qwen3-4B Q4_K_M"
    data["config"] = {}
    data["configs"]["copa"]["metadata"]["model"] = "from metadata"
    assert parse_run_summary("benchmark_copa_20261002_120000", data)["model"] == "from metadata"


def test_stop_wins_over_a_run_that_finishes_in_the_same_poll(monkeypatch):
    release = threading.Event()
    backend = _orchestrator(
        monkeypatch, lambda params: (release.wait(5), {"results": {"t": {}}})[1]
    )
    result = {}
    worker = threading.Thread(target = lambda: result.setdefault("r", backend.run({})))
    worker.start()
    while not backend.is_active():
        pass
    time.sleep(0.1)  # the run loop is now blocked waiting on the result
    assert backend.cancel()
    release.set()  # lm_eval finishes before the run loop polls again
    worker.join(5)
    assert result["r"] == {}
    assert backend.get_last_op_status() == "cancelled"


def test_saved_results_and_api_key_views_drop_secrets_and_paths(monkeypatch):
    saved = benchmark_routes._without_api_keys(
        {
            "config": {"model_args": {"api_key": "sk-unsloth-x", "base_url": "u"}},
            "configs": [{"metadata": {"api_key": "k"}}],
        }
    )
    assert "sk-unsloth-x" not in json.dumps(saved) and '"k"' not in json.dumps(saved)
    run = {
        "model": "/home/me/models/m.gguf",
        "output_path": "/home/me/.unsloth/studio/outputs/evals/benchmark_copa_x",
    }
    assert benchmark_routes._redact_eval_run(run, via_api_key = False) == run
    redacted = benchmark_routes._redact_eval_run(run, via_api_key = True)
    assert "/home/me" not in json.dumps(redacted)
    assert redacted["output_path"] == "benchmark_copa_x"


def test_concurrent_run_requests_get_one_slot(monkeypatch):
    # Two requests that both reach the route before either run starts on its
    # executor thread must not both be admitted.
    import asyncio

    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: (release.wait(5), {"results": {}})[1])
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_gguf_model_loaded", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_requested_model_resident", lambda model: True)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    async def main():
        async def call():
            try:
                return await benchmark_routes.run_benchmark(req, http, current_subject = "u")
            except benchmark_routes.HTTPException as exc:
                return exc.status_code

        first = asyncio.create_task(call())
        second = asyncio.create_task(call())
        await asyncio.sleep(0.2)
        release.set()
        return await asyncio.gather(first, second)

    outcomes = asyncio.run(main())
    assert sorted(o if isinstance(o, int) else 200 for o in outcomes) == [200, 409]
    assert not backend.is_active()


def test_charts_keep_two_quants_of_one_model_apart():
    from core.benchmark.graph import _legend_labels

    a = "/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    b = "/models/Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf"
    labels = _legend_labels([a, b])
    assert labels[a] != labels[b] and "Q4_K_M" in labels[a] and "Q8_0" in labels[b]


def test_pypi_gguf_backend_is_reported_as_missing(monkeypatch):
    import sys
    import types

    old = types.ModuleType("lm_eval.models.gguf")
    old.GGUFLM = type("GGUFLM", (), {})  # the PyPI class: no server-slot API
    monkeypatch.setitem(sys.modules, "lm_eval.models.gguf", old)
    assert not benchmark_routes._gguf_backend_supported()


def test_tokenize_passthrough_sends_llama_server_key(monkeypatch):
    # llama-server runs with --api-key by default; without the key every Evals run 401s here.
    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes import inference as inference_routes

    seen = []

    def handler(req):
        seen.append(req.headers.get("authorization"))
        return httpx.Response(200, json = {"tokens": [1, 2]})

    backend = SimpleNamespace(
        is_loaded = True,
        base_url = "http://llama.invalid",
        _auth_headers = {"Authorization": "Bearer llama-key"},
    )

    async def passthrough(
        request,
        subject,
        gguf_only = False,
    ):
        return await request.json()

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_routes, "_auto_switch_from_request_body", passthrough)
    monkeypatch.setattr(
        inference_routes,
        "_cancelable_nonstreaming_client",
        lambda: httpx.AsyncClient(transport = httpx.MockTransport(handler)),
    )
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(inference_routes.router, prefix = "/v1")
    res = TestClient(app).post("/v1/tokenize", json = {"content": "hi"})
    assert res.status_code == 200, res.text
    assert seen == ["Bearer llama-key"]


def test_a_new_run_does_not_start_with_the_last_runs_progress(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    orch._report_progress(1318, 1319, "Running generate_until requests", "11:13", "00:00")
    assert benchmark_routes._live_progress(backend) is None  # idle: nothing to show
    seq = backend.try_begin()
    assert seq is not None
    assert backend.get_latest_progress() is None
    orch._report_progress(21, 400, "Running loglikelihood requests", "00:01", "00:15")
    assert benchmark_routes._live_progress(backend)["current"] == 21
    backend.release(seq)


def test_a_hub_run_is_named_with_its_loaded_quant(monkeypatch):
    import routes.inference as inference_routes

    repo = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    llama = SimpleNamespace(is_loaded = True, model_identifier = repo, hf_variant = "Q8_0")
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: llama)
    label = benchmark_routes._run_model_label
    assert label(repo) == f"{repo}:Q8_0"
    assert label(f"{repo}:Q4_K_M") == f"{repo}:Q4_K_M"  # the request already names one
    assert label("unsloth/Qwen3-4B-GGUF") == "unsloth/Qwen3-4B-GGUF"  # not the loaded model
    assert (
        label("/models/Llama-3.2-1B-Instruct-Q8_0.gguf")
        == "/models/Llama-3.2-1B-Instruct-Q8_0.gguf"
    )
    llama.is_loaded = False
    assert label(repo) == repo


def test_a_run_without_a_gguf_loaded_is_refused_up_front(monkeypatch):
    # MLX, safetensors and LoRA loads leave llama-server empty; /v1/tokenize would fail mid-run.
    import asyncio

    import routes.inference as inference_routes

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    llama = SimpleNamespace(is_loaded = False)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: llama)
    req = benchmark_routes.BenchmarkRunRequest(
        checkpoint_path = "mlx-community/Qwen3-4B-4bit", task = "arc_easy"
    )
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert exc.value.status_code == 400 and "GGUF" in exc.value.detail
    assert not backend.is_active()
    llama.is_loaded = True
    llama.model_identifier = "unsloth/Qwen3-4B-GGUF"
    llama.hf_variant = "Q4_K_M"
    # A GGUF is loaded, but not the one the run names: its scores would go under the wrong label.
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert exc.value.status_code == 409 and not backend.is_active()
    wrong_quant = req.model_copy(update = {"checkpoint_path": "unsloth/Qwen3-4B-GGUF:Q8_0"})
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(wrong_quant, http, current_subject = "u"))
    assert exc.value.status_code == 409
    resident = req.model_copy(update = {"checkpoint_path": "unsloth/Qwen3-4B-GGUF:Q4_K_M"})
    asyncio.run(benchmark_routes.run_benchmark(resident, http, current_subject = "u"))


MC2_RESULTS = {
    "results": {"truthfulqa_mc2": {"alias": "truthfulqa_mc2", "acc,none": 0.48}},
    "samples": {
        "truthfulqa_mc2": [
            {
                "doc_id": 0,
                "doc": {"question": "q0"},
                "target": 0,
                "filtered_resps": [],
                "acc": 0.73,
            },
            {
                "doc_id": 1,
                "doc": {"question": "q1"},
                "target": 0,
                "filtered_resps": [],
                "acc": 0.23,
            },
        ]
    },
}


@pytest.mark.parametrize(
    "results,task,partial",
    [(MC2_RESULTS, "truthfulqa_mc2", True), (ARC_RESULTS, "arc_easy", False)],
)
def test_partial_credit_runs_are_not_reported_as_accuracy(
    monkeypatch, tmp_path, results, task, partial
):
    # truthfulqa_mc2 scores each sample with a probability mass under "acc"; counting
    # samples at 1.0 would report 0% accuracy for a 48% run.
    from storage import studio_db

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    samples = extract_samples(results, task)
    metric = [{"name": "acc", "score": 0.48, "stderr": None}]
    studio_db.insert_benchmark_run("r", task, "m.gguf", metric, len(samples), str(tmp_path))
    studio_db.insert_benchmark_samples("r", samples)
    detail = studio_db.get_benchmark_run_detail("r")
    assert detail["partial_credit"] is partial
    # The history names the headline metric for partial-credit runs: the response keeps it.
    from models.benchmark import BenchmarkRunDetail

    assert BenchmarkRunDetail(**detail).default_metric == "acc"
    assert [s["score"] for s in detail["samples"]] == [
        s["acc_norm" if task == "arc_easy" else "acc"] for s in results["samples"][task]
    ]


def test_an_eval_and_a_sweep_never_share_the_server(monkeypatch):
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_routes
    from auth.authentication import get_current_subject
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    seen = {}

    def task(params):
        seen.setdefault("lease", dict(lease_routes._lease))
        # The run's seq is public through /status, so it must not name the lease holder.
        forged = {"X-Unsloth-Bench-Lease": f"evals-{backend.get_op_seq()}"}
        seen["forged"] = client.post("/api/inference/load", headers = forged).status_code
        return {"results": {}}

    backend = _orchestrator(monkeypatch, task)
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, model_identifier = "m.gguf"),
    )
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(lease_routes.router, prefix = "/api/benchmarks")
    app.post("/api/inference/load")(lambda: {"ok": True})
    app.add_middleware(lease_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    sweep = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}

    # A sweep holds the server: the Eval is refused and frees its slot.
    client.post("/api/benchmarks/lease", json = sweep)
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert exc.value.status_code == 409 and not backend.is_active()
    # Even while an Eval is active, the lease holder's own loads go through.
    seq = backend.try_begin()
    own = client.post("/api/inference/load", headers = {"X-Unsloth-Bench-Lease": sweep["holder"]})
    assert own.status_code == 200
    assert client.post("/api/inference/load").status_code == 409
    backend.release(seq)
    client.delete("/api/benchmarks/lease", params = {"holder": sweep["holder"]})

    # An Eval holds the lease for its whole run, however long, and lets go after.
    asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert seen["lease"]["kind"] == "evals"
    assert seen["forged"] == 409
    assert lease_routes._lease is None
    lease_routes.claim_run_lease("evals-test", "evals")
    monkeypatch.setattr(lease_routes.time, "monotonic", lambda: 10**9)
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    lease_routes.release_run_lease("evals-test")
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200
    client.delete("/api/benchmarks/lease", params = {"holder": sweep["holder"]})
    # A load that passed the fence before the Eval started would land mid-run.
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {None: 1})
    assert not lease_routes.claim_run_lease("evals-test", "evals")
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {})
    assert lease_routes.claim_run_lease("evals-test", "evals")


def test_a_stopped_eval_stops_its_requests_and_keeps_loads_fenced_until_it_returns(monkeypatch):
    # lm_eval can't be interrupted: the Studio backend checks Stop before every request, and
    # until the worker returns its last requests can still reach the server.
    from routes import benchmarks as lease_routes

    left = threading.Event()

    def task(params):
        deadline = time.monotonic() + 5
        while not orch.worker_cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        left.wait(5)  # the request already in flight
        return {"results": {}}

    backend = _orchestrator(monkeypatch, task)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    worker = threading.Thread(target = backend.run, args = ({},))
    worker.start()
    deadline = time.monotonic() + 5
    while not backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.is_draining() and not orch.worker_cancelled()
    assert backend.cancel()
    assert orch.worker_cancelled() and not backend.is_active()
    assert lease_routes._eval_running()
    left.set()
    worker.join(5)
    deadline = time.monotonic() + 5
    while backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not lease_routes._eval_running()


def test_a_stopped_eval_keeps_the_lease_until_its_worker_returns(monkeypatch):
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_routes
    from auth.authentication import get_current_subject
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    left = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: left.wait(5) and {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, model_identifier = "m.gguf"),
    )
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    route = threading.Thread(
        target = lambda: asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    )
    route.start()
    deadline = time.monotonic() + 5
    while not backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.cancel()
    route.join(5)
    assert not route.is_alive() and backend.is_draining()

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(lease_routes.router, prefix = "/api/benchmarks")
    client = TestClient(app)
    sweep = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    left.set()
    deadline = time.monotonic() + 5
    while lease_routes._lease is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200


@pytest.mark.parametrize(
    "bad",
    [{"batch_size": "abc"}, {"batch_size": "0"}, {"num_fewshot": -1}, {"max_tokens": 0}],
)
def test_bad_run_params_are_a_422(monkeypatch, bad):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject

    def no_backend():
        raise AssertionError("validation must refuse before the route runs")

    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", no_backend)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmark_routes.router, prefix = "/api/benchmark")
    res = TestClient(app).post(
        "/api/benchmark/run", json = {"checkpoint_path": "m.gguf", "task": "arc_easy", **bad}
    )
    assert res.status_code == 422


def test_good_batch_sizes_validate():
    for ok in ("auto", "1", "16"):
        assert benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m", batch_size = ok)


def test_curated_task_types_match_the_pinned_harness():
    # generate_until at lm-evaluation-harness ad8737ae7f.
    by_id = {t.id: t.task_type for t in benchmark_routes._CURATED_TASKS}
    for task in ("bbh", "bbh_fewshot", "bbh_zeroshot", "mmlu_pro"):
        assert by_id[task] == "generation", task
    assert by_id["truthfulqa_mc2"] == "log_likelihood"


def test_progress_ignores_tqdm_bars_on_other_threads():
    from tqdm import tqdm

    orch.clear_progress()
    orch._install_tqdm_progress_patch()
    try:

        def other():
            bar = tqdm(total = 10, mininterval = 0, miniters = 1, disable = False)
            bar.update(5)
            bar.close()

        t = threading.Thread(target = other)
        t.start()
        t.join()
        assert orch.get_latest_progress() is None

        bar = tqdm(total = 4, mininterval = 0, miniters = 1)
        bar.update(2)
        bar.close()
        assert orch.get_latest_progress()["current"] == 2
    finally:
        orch._uninstall_tqdm_progress_patch()
        orch.clear_progress()


def test_progress_ends_at_its_total_even_inside_tqdms_redraw_interval():
    from tqdm import tqdm

    orch.clear_progress()
    orch._install_tqdm_progress_patch()
    try:
        bar = tqdm(total = 9501, mininterval = 3600, disable = False)
        for _ in range(9501):
            bar.update(1)
        bar.close()
        assert orch.get_latest_progress()["current"] == 9501
        assert orch.get_latest_progress()["pct"] == 100.0
    finally:
        orch._uninstall_tqdm_progress_patch()
        orch.clear_progress()


def test_chart_titles_name_the_headline_metric():
    from core.benchmark.graph import _metric_title

    gsm = {"default_metric": "exact_match,strict-match"}
    arc = {"default_metric": "acc_norm,none"}
    assert _metric_title([gsm, dict(gsm)], "__accuracy__") == "exact_match,strict-match"
    assert _metric_title([gsm, arc], "__accuracy__") == "Score"
    assert _metric_title([{"default_metric": ""}], "__accuracy__") == "Score"
    assert _metric_title([gsm], "f1,none") == "f1,none"


def test_an_eval_refuses_internal_model_swaps(monkeypatch):
    # Auto-switch and preview swap the server without going through LOAD_PATHS.
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {})
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    monkeypatch.setattr(orch, "_orchestrator", backend)
    request = SimpleNamespace(headers = {})
    # A swap admitted before the Eval stays counted until it ends, so the Eval cannot claim under it.
    release = lease_routes.admit_swap(request)
    assert not lease_routes.claim_run_lease("evals-test", "evals")
    release()
    release()
    assert lease_routes._loads_in_flight == {}
    seq = backend.try_begin()
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        lease_routes.admit_swap(request)
    assert exc.value.status_code == 409 and exc.value.detail == lease_routes.EVAL_BUSY_DETAIL
    assert lease_routes._loads_in_flight == {}
    backend.release(seq)
    lease_routes.admit_swap(request)()


def test_the_completion_log_scores_each_task_by_its_headline_metric():
    line = benchmark_routes._results_line
    assert line("arc", {"acc,none": 0.5, "acc_norm,none": 0.6, "acc_norm_stderr,none": 0.01}) == (
        "  arc: acc_norm,none=0.6 ± 0.01"
    )
    gsm = {
        "alias": "gsm8k",
        "exact_match,strict-match": 0.4,
        "exact_match_stderr,strict-match": "N/A",
    }
    assert line("gsm8k", gsm) == "  gsm8k: exact_match,strict-match=0.4"
    assert (
        line("mmlu_pro", {"exact_match,custom-extract": 0.3})
        == "  mmlu_pro: exact_match,custom-extract=0.3"
    )
    assert line("odd", {"alias": "odd"}) == "  odd: no score"
    # Rounded like the history table, not lm_eval's full float.
    long = {"acc_norm,none": 0.5429292929292929, "acc_norm_stderr,none": 0.01022189756425604}
    assert line("arc_easy", long) == "  arc_easy: acc_norm,none=0.5429 ± 0.0102"


def test_eval_log_lines_lose_host_paths_for_api_key_callers(monkeypatch):
    entry = {
        "stream": "stdout",
        "line": "Results saved to /home/u/evals/run1/results.json",
        "ts": 1,
    }
    monkeypatch.setattr(benchmark_routes, "host_paths_visible", lambda via_api_key: not via_api_key)
    owner = json.loads(benchmark_routes._log_payload(entry, via_api_key = False))
    assert owner["line"] == entry["line"]
    api = json.loads(benchmark_routes._log_payload(entry, via_api_key = True))
    assert "/home/u" not in api["line"] and api["line"].startswith("Results saved to ")
    assert api["stream"] == "stdout" and api["ts"] == 1


def test_refused_run_keeps_the_previous_outcome(monkeypatch):
    # A Run refused after try_begin (lease held, a load in flight) never started: a client
    # recovering the previous run through /status must still find that run's outcome.
    backend = _orchestrator(monkeypatch, lambda params: {"results": {"t": {}}})
    backend.run({})
    seq = backend.get_op_seq()
    backend.finish(op_seq = seq)
    owner = backend._result_account

    refused = backend.try_begin(SimpleNamespace(account_id = "someone-else"))
    assert refused == seq + 1
    backend.release(refused)

    assert not backend.is_active()
    assert (backend.get_last_op_status(), backend.get_op_seq()) == ("success", seq)
    assert backend._result_account is owner
    assert not backend.was_cancelled()
    # The next real run still gets a fresh sequence and a clean slate.
    assert backend.try_begin(owner) == seq + 1
    assert backend.get_last_op_status() is None

    # A stopped run keeps reading as stopped after a refused Run.
    backend.cancel()
    refused = backend.try_begin(owner)
    assert refused is not None and not backend.was_cancelled()
    backend.release(refused)
    assert backend.was_cancelled() and backend.get_last_op_status() == "cancelled"


def test_radar_export_with_too_few_tasks_is_a_400_that_says_why(monkeypatch):
    import asyncio

    from fastapi import HTTPException
    from models.benchmark import BenchmarkGraphRequest
    from storage import studio_db

    runs = {
        "a": {"id": "a", "task": "arc_easy", "model": "m", "metrics": []},
        "b": {"id": "b", "task": "gsm8k", "model": "m", "metrics": []},
    }
    monkeypatch.setattr(studio_db, "get_benchmark_run_detail", runs.get)
    request = BenchmarkGraphRequest(run_ids = ["a", "b"], chart_type = "radar", metric = "acc,none")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(benchmark_routes.generate_benchmark_graph(request, current_subject = "u"))
    assert refused.value.status_code == 400
    assert "at least 3" in refused.value.detail


@pytest.mark.parametrize("task", ["../../../../escaped", "/tmp/evil/task.yaml", "..\\..\\win"])
def test_a_task_outside_the_index_never_runs_or_writes(monkeypatch, task):
    # lm_eval would load a YAML path and import the Python beside it.
    import asyncio

    import routes.inference as inference_routes

    ran = []
    backend = _orchestrator(monkeypatch, lambda params: ran.append(params) or {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, model_identifier = "m.gguf"),
    )
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = task)
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    with pytest.raises(benchmark_routes.HTTPException) as refused:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert refused.value.status_code == 400 and "Unknown benchmark task" in refused.value.detail
    assert ran == [] and not backend.is_active()

    # The folder name keeps only safe characters, whatever the task id holds.
    from utils.paths.storage_roots import outputs_root

    out = Path(benchmark_routes._eval_output_dir(task, "20261216_120000")).resolve()
    assert out.parent == (outputs_root() / "evals").resolve()


def test_the_warmup_thread_and_a_request_build_the_task_index_once(monkeypatch):
    builds = []
    gate = threading.Event()

    def build():
        builds.append(1)
        gate.wait(2)
        return []

    # A fresh lock: the module's own warmup may still hold the real one while it indexes lm_eval.
    monkeypatch.setattr(benchmark_routes, "_task_lock", threading.RLock())
    monkeypatch.setattr(benchmark_routes, "_task_cache", None)
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", build)
    threads = [threading.Thread(target = benchmark_routes._get_task_cache) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert builds == [1]


class _FakeImports:
    """Stand-ins for datasets and lm_eval that record which thread imports them, or fail."""

    NAMES = ("datasets", "lm_eval", "lm_eval.tasks")

    def __init__(self, fail = ()):
        self.fail = dict(fail)
        self.on_main_thread: dict[str, bool] = {}

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        import importlib.util
        if name in self.NAMES:
            return importlib.util.spec_from_loader(name, self, is_package = True)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        self.on_main_thread[name] = threading.current_thread() is threading.main_thread()
        if name in self.fail:
            raise self.fail[name]
        if name == "lm_eval.tasks":
            module.TaskManager = lambda: SimpleNamespace(all_tasks = ["arc_easy"], task_index = {})


def _load_routes_with(monkeypatch, fake):
    import importlib.util
    import sys

    for name in [m for m in sys.modules if m.split(".")[0] in ("lm_eval", "datasets")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [fake, *sys.meta_path])
    spec = importlib.util.spec_from_file_location(
        "_benchmark_routes_probe", benchmark_routes.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._warmup.join(10)
    return module


def test_datasets_is_imported_on_the_main_thread_and_lm_eval_on_the_warmup(monkeypatch):
    # Both on the warmup thread raced the Mac hardware probe's mlx_vlm import of datasets:
    # importlib's deadlock detection left datasets half initialized and every eval failed.
    fake = _FakeImports()
    module = _load_routes_with(monkeypatch, fake)
    assert module._lm_eval_available
    assert fake.on_main_thread == {"datasets": True, "lm_eval": False, "lm_eval.tasks": False}
    assert [t.id for t in module._get_task_cache()][0] == "arc_easy"


def test_a_broken_lm_eval_install_does_not_stop_startup(monkeypatch):
    module = _load_routes_with(
        monkeypatch, _FakeImports({"lm_eval.tasks": RuntimeError("half initialized")})
    )
    assert "mmlu" in [t.id for t in module._get_task_cache()]

    module = _load_routes_with(monkeypatch, _FakeImports({"datasets": ImportError("CastError")}))
    assert module._lm_eval_available is False
    assert "Restart Unsloth Studio" in module._lm_eval_missing_detail()


def test_lm_eval_installed_after_startup_says_restart(monkeypatch):
    import asyncio
    import importlib.util

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", False)
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "lm_eval" else real_find_spec(name, *a),
    )
    with pytest.raises(benchmark_routes.HTTPException) as missing:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert missing.value.status_code == 400
    assert (
        "pip install" in missing.value.detail and "restart Unsloth Studio" in missing.value.detail
    )

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: SimpleNamespace() if name == "lm_eval" else real_find_spec(name, *a),
    )
    with pytest.raises(benchmark_routes.HTTPException) as installed:
        asyncio.run(benchmark_routes.run_benchmark(req, http, current_subject = "u"))
    assert installed.value.status_code == 400
    assert "Restart Unsloth Studio" in installed.value.detail
    assert not backend.is_active()


def test_task_config_reads_num_fewshot_through_includes(monkeypatch, tmp_path):
    import asyncio

    pytest.importorskip("lm_eval.tasks._yaml_loader")
    (tmp_path / "base.yaml").write_text("num_fewshot: 0\nprocess_docs: !function utils.p\n")
    (tmp_path / "child.yaml").write_text("include: base.yaml\ntask: child\n")
    (tmp_path / "own.yaml").write_text("include: base.yaml\nnum_fewshot: 5\n")
    index = {
        "child": {"yaml_path": str(tmp_path / "child.yaml")},
        "own": {"yaml_path": str(tmp_path / "own.yaml")},
    }
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(
        benchmark_routes, "_get_task_manager", lambda: SimpleNamespace(task_index = index)
    )

    def config(task_id):
        return asyncio.run(benchmark_routes.get_task_config(task_id, current_subject = "u"))

    assert config("child").num_fewshot == 0
    assert config("own").num_fewshot == 5
    assert config("missing").num_fewshot is None


def test_task_list_and_config_reads_stay_off_the_event_loop(monkeypatch):
    import asyncio

    seen = []

    def build():
        seen.append(threading.get_ident())
        return [benchmark_routes.BenchmarkTaskInfo(id = "arc_easy", name = "arc_easy")]

    monkeypatch.setattr(benchmark_routes, "_task_lock", threading.RLock())
    monkeypatch.setattr(benchmark_routes, "_task_cache", None)
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", build)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(
        benchmark_routes,
        "_get_task_manager",
        lambda: seen.append(threading.get_ident()) or SimpleNamespace(task_index = {}),
    )

    async def calls():
        loop = threading.get_ident()
        await benchmark_routes.list_benchmark_tasks(current_subject = "u")
        await benchmark_routes.get_task_config("arc_easy", current_subject = "u")
        return loop

    loop = asyncio.run(calls())
    assert len(seen) == 2 and loop not in seen


def _chart(fn, runs, metric):
    import matplotlib.pyplot as plt

    fig, ax = fn(runs, metric, 6, 4, "dark")
    texts = [t.get_text() for t in ax.texts]
    out = (ax, texts, ax.get_ylabel(), ax.get_legend_handles_labels()[1])
    plt.close(fig)
    return out


def _run(
    model,
    task,
    metrics,
    shots = 0,
):
    return {
        "model": model,
        "task": task,
        "num_fewshot": shots,
        "created_at": "2026-12-16",
        "metrics": metrics,
    }


def test_a_run_without_the_metric_is_drawn_as_missing_not_zero():
    from core.benchmark import graph

    runs = [
        _run("m", "arc_easy", [{"name": "acc,none", "score": 0.6}]),
        _run("m", "gsm8k", [{"name": "exact_match,strict-match", "score": 0.3}]),
    ]
    ax, texts, ylabel, _ = _chart(graph._bar_chart_inner, runs, "acc,none")
    assert texts == ["60.0%", "n/a"] and ylabel == "Score (%)"


def test_non_ratio_metrics_keep_their_own_units():
    from core.benchmark import graph

    runs = [
        _run("m", "wikitext", [{"name": "bits_per_byte,none", "score": 0.7}]),
        _run("n", "wikitext", [{"name": "bits_per_byte,none", "score": 0.65}]),
    ]
    _, texts, ylabel, _ = _chart(graph._bar_chart_inner, runs, "bits_per_byte,none")
    assert texts == ["0.7000", "0.6500"] and ylabel == "Score"


def test_a_model_run_twice_on_a_task_keeps_both_series():
    from core.benchmark import graph

    runs = [
        _run("org/m", "arc_easy", [{"name": "acc,none", "score": 0.5}], shots = 0),
        _run("org/m", "arc_easy", [{"name": "acc,none", "score": 0.6}], shots = 5),
        _run("org/m", "arc_easy", [{"name": "acc,none", "score": 0.61}], shots = 5),
    ]
    ax, _, _, legend = _chart(graph._grouped_bar_chart_inner, runs, "acc,none")
    assert legend == ["m (0-shot)", "m (5-shot, run 1)", "m (5-shot, run 2)"]
    heights = sorted(round(b.get_height(), 1) for c in ax.containers for b in c)
    assert heights == [50.0, 60.0, 61.0]


def test_the_shortlist_is_flagged_by_the_backend_only(monkeypatch):
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(
        benchmark_routes,
        "_get_task_manager",
        lambda: SimpleNamespace(all_tasks = ["mmlu", "mmlu_anatomy", "arc_easy"]),
    )
    tasks = {t.id: t for t in benchmark_routes._build_task_cache()}
    assert tasks["mmlu"].curated and not tasks["mmlu_anatomy"].curated
    assert not tasks["arc_easy"].curated and tasks["gsm8k"].curated
