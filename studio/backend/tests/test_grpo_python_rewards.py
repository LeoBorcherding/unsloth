# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools
import os
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from auth.authentication import get_current_subject
from core.training import grpo, python_rewards
from core.training.python_rewards import PythonRewardError, RewardWorker
from models.training import GRPORewardSpec, TrainingStartRequest
from routes.training import router as training_router

NOTEBOOK = (Path(__file__).parent / "fixtures" / "notebook_rewards" / "qwen25_gsm8k.py").read_text(
    "utf-8"
)
NOTEBOOK_FUNCS = (
    "xmlcount_reward_func",
    "soft_format_reward_func",
    "strict_format_reward_func",
    "int_reward_func",
    "correctness_reward_func",
)
GOOD = "<reasoning>\n48 + 24 = 72\n</reasoning>\n<answer>\n72\n</answer>\n"
TEXTS = [
    GOOD,
    "<reasoning>\nsome work\n</reasoning>\n<answer>\n73\n</answer>\n",
    "<reasoning>x</reasoning> <answer>72</answer>",
    "The answer is 72.",
    "",
    "<reasoning>\néè unicode ✓\n</reasoning>\n<answer>\n72\n</answer>\n",
]
LEN_REWARD = (
    "def reward(completions, **kwargs):\n    return [len(c[0]['content']) for c in completions]\n"
)


def _notebook(func: str) -> str:
    return (
        NOTEBOOK
        + f"\n\ndef reward(prompts, completions, **kwargs):\n    return {func}(prompts = prompts, completions = completions, **kwargs)\n"
    )


def _spec(name: str, code: str) -> dict:
    return {"name": name, "code": code}


@pytest.fixture
def worker_factory():
    # "full" skips the OS sandbox so these tests check the protocol, not the host they run on.
    started = []

    def make(specs, **kwargs):
        worker = RewardWorker(specs, mode = "full", **kwargs).start()
        started.append(worker)
        return worker

    yield make
    for worker in started:
        worker.close()


@pytest.fixture
def unsandboxed(monkeypatch):
    """Python rewards as Studio wires them, with the sandbox mode swapped for "full" on any runner."""
    monkeypatch.setattr(python_rewards, "sandbox_refusal", lambda: None)
    monkeypatch.setattr(
        python_rewards, "RewardWorker", functools.partial(RewardWorker, mode = "full")
    )


@pytest.fixture
def no_os_sandbox(monkeypatch):
    # Stands in for a Linux host without bubblewrap (stock Colab, most containers), on any runner.
    from core.inference import os_sandbox
    monkeypatch.setattr(
        os_sandbox,
        "capability_snapshot",
        lambda **kw: os_sandbox.SandboxCapability(
            backend = "bubblewrap",
            available = False,
            reason = "bubblewrap is not installed",
            remediation = f"Install bubblewrap. {os_sandbox._FALLBACK_NOTE}",
        ),
    )


# ---------------------------------------------------------------- request validation


@pytest.mark.parametrize(
    "code, message",
    [
        ("", "needs code"),
        ("def reward(completions:\n", "syntax error on line 1"),
        ("def score(completions, **kwargs):\n    return []\n", "must define"),
        ("async def reward(completions, **kwargs):\n    return []\n", "not async def"),
        ("def reward(prompts):\n    return []\n", "must take completions"),
        ("def reward(completions, /):\n    return []\n", "positional-only"),
        ("x = 1\n" * 4000, "limited to 20,000"),
    ],
)
def test_bad_python_rewards_are_refused_at_request_time(code, message):
    with pytest.raises(grpo.GRPOConfigError, match = message):
        python_rewards.validate_code(code)
    if len(code) <= python_rewards.MAX_CODE_CHARS:
        with pytest.raises(ValidationError, match = message):
            GRPORewardSpec(type = "python", code = code)


def test_validation_never_runs_the_code(tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').write('x')\ndef reward(completions, **kwargs):\n    return []\n"
    GRPORewardSpec(type = "python", code = code)
    grpo.validate_rewards([{"type": "python", "code": code}])
    assert not marker.exists()


def test_a_python_reward_is_a_grpo_reward_with_code_and_a_weight():
    request = TrainingStartRequest(
        model_name = "m",
        format_type = "auto",
        training_type = "GRPO",
        grpo = {
            "rewards": [
                {"type": "python", "code": LEN_REWARD, "weight": 0.5},
                {"type": "xml_format"},
            ]
        },
    )
    rewards = [r.model_dump() for r in request.grpo.rewards]
    assert rewards[0]["code"] == LEN_REWARD and rewards[0]["weight"] == 0.5
    assert grpo.reward_names(rewards + [rewards[0]]) == ["python", "xml_format", "python_2"]
    with pytest.raises(ValidationError, match = "code applies only to a python reward"):
        GRPORewardSpec(type = "exact_match", code = LEN_REWARD)


# ---------------------------------------------------------------- worker protocol


def test_notebook_rewards_score_the_same_in_the_worker(worker_factory):
    specs = [_spec(f, _notebook(f)) for f in NOTEBOOK_FUNCS]
    worker = worker_factory(specs)
    namespace: dict = {}
    exec(compile(NOTEBOOK, "notebook", "exec"), namespace)
    prompts = [[{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]] * len(TEXTS)
    completions = [[{"role": "assistant", "content": t}] for t in TEXTS]
    answer = ["72"] * len(TEXTS)
    got = worker.score(list(NOTEBOOK_FUNCS), prompts, completions, {"answer": answer})
    for func in NOTEBOOK_FUNCS:
        expected = namespace[func](prompts = prompts, completions = completions, answer = answer)
        assert got[func] == pytest.approx(expected), func


def test_a_gsm8k_answer_arrives_bare_with_the_raw_text_beside_it(worker_factory):
    raw_reward = (
        "def reward(completions, answer_raw, **kwargs):\n    return [float(len(answer_raw[0]))]\n"
    )
    strict = "def reward(prompts, completions, answer):\n    return [float(answer[0])]\n"
    worker = worker_factory(
        [
            _spec("correct", _notebook("correctness_reward_func")),
            _spec("raw", raw_reward),
            _spec("strict", strict),
        ]
    )
    answer = "48 + 24 = <<48+24=72>>72 clips.\n#### 72"
    got = worker.score(
        ["correct", "raw", "strict"],
        [[{"role": "user", "content": "q"}]],
        [[{"role": "assistant", "content": GOOD}]],
        {"answer": [answer]},
    )
    # A reward that does not name answer_raw never gets it.
    assert got == {"correct": [2.0], "raw": [float(len(answer))], "strict": [72.0]}


def test_columns_reach_the_reward_and_trainer_kwargs_do_not(worker_factory):
    code = (
        "def reward(completions, **kw):\n"
        "    assert sorted(kw) == ['level', 'prompts'], sorted(kw)\n"
        "    return [float(kw['level'][0]) + 1]\n"
    )
    worker = worker_factory([_spec("cols", code)])
    got = worker.score(
        ["cols"],
        [[{"role": "user", "content": "q"}]],
        [[{"role": "assistant", "content": "a"}]],
        {"level": [3], "trainer_state": object(), "completion_ids": [[1, 2]]},
    )
    assert got == {"cols": [4.0]}


def test_bad_scores_and_errors_name_their_reward(worker_factory):
    worker = worker_factory(
        [
            _spec("boom", "def reward(completions, **kw):\n    raise KeyError('answer')\n"),
            _spec("short", "def reward(completions, **kw):\n    return [1.0]\n"),
            _spec("huge", "def reward(completions, **kw):\n    return [1e7] * len(completions)\n"),
            _spec("odd", "def reward(completions, **kw):\n    return [float('nan'), None]\n"),
        ]
    )
    completions = [[{"content": "a"}], [{"content": "b"}]]
    scores, errors = worker.score_each(["boom", "short", "huge", "odd"], [], completions, {})
    assert scores == {"odd": [None, None]}
    assert errors["boom"] == "KeyError: 'answer'"
    assert "returned 1 scores for 2 completions" in errors["short"]
    assert "outside -1,000,000 to 1,000,000" in errors["huge"]
    with pytest.raises(PythonRewardError, match = "boom: KeyError"):
        worker.score(["boom"], [], completions, {})


def test_a_reward_that_fails_to_load_stops_training_before_it_starts():
    bad = "import not_a_real_module_xyz\ndef reward(completions, **kw):\n    return []\n"
    with pytest.raises(PythonRewardError, match = "bad: ModuleNotFoundError"):
        RewardWorker([_spec("bad", bad)], mode = "full").start()


def test_a_hanging_reward_times_out_and_the_worker_is_killed(worker_factory):
    code = "import time\ndef reward(completions, **kw):\n    time.sleep(60)\n"
    worker = worker_factory([_spec("slow", code)], batch_timeout = 2.0)
    with pytest.raises(PythonRewardError, match = "did not answer within 2 s"):
        worker.score(["slow"], [], [[{"content": ""}]], {})
    with pytest.raises(PythonRewardError, match = "not running"):
        worker.score(["slow"], [], [[{"content": ""}]], {})


def test_prints_do_not_block_the_worker_and_its_files_go_on_close(worker_factory):
    code = "def reward(completions, **kw):\n    print('x' * 1_000_000)\n    return [1.0] * len(completions)\n"
    worker = worker_factory([_spec("loud", code)])
    for _ in range(3):
        assert worker.score(["loud"], [], [[{"content": ""}]], {})["loud"] == [1.0]
    workdir, proc = worker._workdir, worker._proc
    worker.close()
    assert not os.path.exists(workdir) and proc.poll() is not None


def test_a_reward_that_edits_its_inputs_does_not_change_the_next_one(worker_factory):
    editor = "def reward(completions, **kw):\n    completions[0][0]['content'] = 'xxxxxxxx'\n    return [0.0]\n"
    worker = worker_factory([_spec("edit", editor), _spec("len", LEN_REWARD)])
    got = worker.score(["edit", "len"], [], [[{"role": "assistant", "content": "abc"}]], {})
    assert got == {"edit": [0.0], "len": [3.0]}


# ---------------------------------------------------------------- training wiring


def test_python_rewards_sit_beside_built_ins_with_their_weights(unsandboxed):
    funcs, weights = grpo.build_reward_functions(
        [
            {"type": "python", "code": LEN_REWARD, "weight": 0.5},
            {"type": "exact_match", "weight": 2.0},
            {"type": "python", "code": LEN_REWARD.replace("len(", "-len("), "weight": 1.0},
        ]
    )
    try:
        assert [f.__name__ for f in funcs] == ["python", "exact_match", "python_2"]
        assert weights == [0.5, 2.0, 1.0]
        # TRL's conversational call: prompts and completions as messages, dataset columns as kwargs.
        call = dict(
            prompts = [[{"role": "user", "content": "q"}]] * 2,
            completions = [
                [{"role": "assistant", "content": "ab"}],
                [{"role": "assistant", "content": "abcd"}],
            ],
            answer = ["ab", "x"],
            trainer_state = object(),
        )
        assert funcs[0](**call) == [2.0, 4.0]
        assert funcs[1](**call) == [1.0, 0.0]
        assert funcs[2](**call) == [-2.0, -4.0]
        # Plain-text completions (non-chat prompts) get the conversational shape notebooks read.
        assert funcs[0](prompts = ["q"], completions = ["abc"]) == [3.0]
        worker = funcs[0].reward_worker
        assert funcs[2].reward_worker is worker
    finally:
        grpo.close_reward_functions(funcs)
    assert worker._proc is None


def test_a_training_run_without_the_os_sandbox_refuses_python_rewards(no_os_sandbox):
    with pytest.raises(grpo.GRPOConfigError, match = "only inside the OS sandbox") as err:
        grpo.build_reward_functions([{"type": "python", "code": LEN_REWARD}])
    assert "Install bubblewrap." in str(err.value)
    assert "software safeguards" not in str(err.value)


def test_start_refuses_python_rewards_without_the_os_sandbox(no_os_sandbox):
    from routes.training import _refuse_python_rewards_without_sandbox

    def request(reward):
        return TrainingStartRequest(
            model_name = "m", format_type = "auto", training_type = "GRPO", grpo = {"rewards": [reward]}
        )

    with pytest.raises(HTTPException) as err:
        _refuse_python_rewards_without_sandbox(request({"type": "python", "code": LEN_REWARD}))
    assert err.value.status_code == 400
    assert err.value.detail.startswith("Python rewards run only inside the OS sandbox")
    # Built-in rewards never ask for the sandbox.
    _refuse_python_rewards_without_sandbox(request({"type": "xml_format"}))


# ---------------------------------------------------------------- Test rewards endpoint


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(training_router, prefix = "/api/train")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _test(client, rewards, completion, **extra):
    return client.post(
        "/api/train/grpo/test-rewards",
        json = {"rewards": rewards, "prompt": "What is 48 + 24?", "completion": completion, **extra},
    )


def test_built_in_rewards_say_why_they_scored(client):
    response = _test(
        client,
        [
            {"type": "exact_match"},
            {"type": "numeric_match", "weight": 2},
            {"type": "regex_match", "pattern": r"\d+"},
            {"type": "length_penalty", "target_chars": 5},
            {"type": "xml_format"},
        ],
        "<think>add</think><answer>72</answer>",
        answer = "#### 72",
    )
    assert response.status_code == 200, response.text
    rows = {r["name"]: r for r in response.json()["results"]}
    assert rows["exact_match"]["score"] == 1.0
    assert rows["exact_match"]["detail"] == "Extracted '72', which matches the reference '72'."
    assert rows["numeric_match"]["weight"] == 2.0
    assert rows["numeric_match"]["detail"].startswith("Read 72 against the reference 72, within")
    assert rows["regex_match"]["detail"] == "The pattern matched the completion."
    assert rows["length_penalty"]["score"] == -1.0
    assert rows["length_penalty"]["detail"] == "37 characters against a target of 5."
    assert rows["xml_format"]["detail"] == "Every tag is present, once and in order."


def test_an_answer_reward_without_a_reference_says_so(client):
    rows = _test(client, [{"type": "exact_match"}], "72").json()["results"]
    assert rows == [
        {
            "name": "exact_match",
            "type": "exact_match",
            "weight": 1.0,
            "score": 0.0,
            "detail": "No reference answer was given, so it scores 0.",
        }
    ]


def test_python_rewards_are_tested_beside_built_ins(client, unsandboxed):
    rewards = [
        {"type": "python", "code": _notebook("correctness_reward_func")},
        {"type": "python", "code": "def reward(completions, **kw):\n    return [None]\n"},
        {"type": "python", "code": "def reward(completions, **kw):\n    return [1 / 0]\n"},
        {
            "type": "python",
            "code": "import nope_xyz\ndef reward(completions, **kw):\n    return [1]\n",
        },
        {"type": "xml_format", "think_tag": "reasoning"},
    ]
    response = _test(client, rewards, GOOD, answer = "x\n#### 72")
    assert response.status_code == 200, response.text
    rows = response.json()["results"]
    assert [(r["name"], r["score"]) for r in rows] == [
        ("python", 2.0),
        ("python_2", None),
        ("python_3", None),
        ("python_4", None),
        ("xml_format", 1.0),
    ]
    assert rows[0]["detail"] == "Returned 2."
    assert rows[1]["detail"] == "Returned None: this sample is not scored."
    assert rows[2]["detail"] == "ZeroDivisionError: division by zero"
    assert rows[3]["detail"].startswith("ModuleNotFoundError")


def test_without_the_os_sandbox_python_rows_say_so_and_built_ins_still_score(client, no_os_sandbox):
    rows = _test(
        client, [{"type": "python", "code": LEN_REWARD}, {"type": "xml_format"}], "x"
    ).json()["results"]
    assert rows[0]["score"] is None
    assert rows[0]["detail"].startswith("Python rewards run only inside the OS sandbox")
    assert rows[1]["score"] == 0.0


def test_the_test_endpoint_refuses_bad_input(client):
    assert _test(client, [{"type": "xml_format"}], "  ").status_code == 400
    bad = _test(client, [{"type": "python", "code": "def reward(:\n"}], "x")
    assert bad.status_code == 422 and "syntax error" in bad.text
    assert _test(client, [{"type": "xml_format"}] * 9, "x").status_code == 422
    assert _test(client, [{"type": "xml_format"}], "x" * 50_001).status_code == 422


def test_one_reward_test_at_a_time_per_account(client, monkeypatch):
    from routes import training as training_routes
    from utils.account_context import current_account_id

    monkeypatch.setattr(
        training_routes, "_reward_tests_running", {current_account_id() or "test-user"}
    )
    response = _test(client, [{"type": "xml_format"}], "x")
    assert response.status_code == 429


# ---------------------------------------------------------------- the real sandbox


def _os_sandbox_available() -> bool:
    try:
        return python_rewards.sandbox_refusal() is None
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _os_sandbox_available(), reason = "this host cannot start the OS sandbox")
def test_rewards_run_os_isolated_and_cannot_read_home(tmp_path):
    secret = Path.home() / f"unsloth-reward-sandbox-probe-{os.getpid()}.txt"
    secret.write_text("host secret", "utf-8")
    code = (
        "def reward(completions, **kw):\n"
        "    try:\n"
        f"        open({str(secret)!r}).read()\n"
        "        return [1.0]\n"
        "    except OSError:\n"
        "        return [0.0]\n"
    )
    try:
        worker = RewardWorker([_spec("probe", code)]).start()
        try:
            assert worker.backend not in (None, "none", "software-safeguards")
            assert worker.score(["probe"], [], [[{"content": ""}]], {}) == {"probe": [0.0]}
        finally:
            worker.close()
    finally:
        secret.unlink()


@pytest.mark.skipif(not _os_sandbox_available(), reason = "this host cannot start the OS sandbox")
def test_the_test_endpoint_scores_python_in_the_real_sandbox(client):
    rows = _test(client, [{"type": "python", "code": LEN_REWARD}], "abcd").json()["results"]
    assert rows[0]["score"] == 4.0, rows


def test_the_worker_runs_on_its_own_standard_library():
    # It is copied into the sandbox and run with -u worker.py, so it can import nothing from Studio.
    import ast

    tree = ast.parse(python_rewards._WORKER_SOURCE.read_text("utf-8"))
    imported = {
        (n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


# ---------------------------------------------------------------- processes and threads a reward leaves behind


def _gone_within(pid: int, seconds: float = 10.0) -> bool:
    import psutil
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


# Double fork with setsid in between: the grandchild leaves the worker's process group and tree.
_ESCAPE = (
    "import os, time\n"
    "def reward(completions, **kw):\n"
    "    if os.fork() == 0:\n"
    "        os.setsid()\n"
    "        if os.fork() == 0:\n"
    "            with open('escaped.pid', 'w') as f:\n"
    "                f.write(str(os.getpid()))\n"
    "            time.sleep(120)\n"
    "        os._exit(0)\n"
    "    time.sleep(0.5)\n"
    "    return [1.0] * len(completions)\n"
)


@pytest.mark.skipif(
    sys.platform != "darwin" or not _os_sandbox_available(),
    reason = "Seatbelt only: bubblewrap's pid namespace and the Windows job end these with the worker",
)
def test_a_reward_that_leaves_its_session_does_not_outlive_close():
    worker = RewardWorker([_spec("escape", _ESCAPE)]).start()
    try:
        assert worker.backend == "macos-seatbelt"
        assert worker.score(["escape"], [], [[{"content": ""}]], {}) == {"escape": [1.0]}
        pid = int(Path(worker._workdir, "escaped.pid").read_text())
        assert not _gone_within(
            pid, 0.5
        ), "the escaped process should still be running before close"
    finally:
        worker.close()
    assert _gone_within(pid), f"pid {pid} outlived close()"


_SPINNER = (
    "import threading\n"
    "def _spin():\n"
    "    while True:\n"
    "        pass\n"
    "def reward(completions, **kw):\n"
    "    threading.Thread(target=_spin, daemon=True).start()\n"
    "    return [1.0] * len(completions)\n"
)


@pytest.mark.parametrize("mode", ["full", "required"])
def test_a_reward_that_leaves_a_thread_spinning_stops_the_worker(monkeypatch, mode):
    import time

    if mode == "required" and not _os_sandbox_available():
        pytest.skip("this host cannot start the OS sandbox")
    monkeypatch.setattr(python_rewards, "HEARTBEAT_SECONDS", 0.5)
    worker = RewardWorker([_spec("spin", _SPINNER)], mode = mode).start()
    try:
        assert worker.score(["spin"], [], [[{"content": ""}]], {}) == {"spin": [1.0]}
        deadline = time.monotonic() + 15
        while worker._over_quota is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert worker._over_quota == "cpu"
        with pytest.raises(PythonRewardError, match = "kept using CPU after it returned its scores"):
            worker.score(["spin"], [], [[{"content": ""}]], {})
    finally:
        worker.close()


def test_an_idle_worker_is_not_stopped_for_cpu(monkeypatch, worker_factory):
    import time

    monkeypatch.setattr(python_rewards, "HEARTBEAT_SECONDS", 0.5)
    worker = worker_factory([_spec("len", LEN_REWARD)])
    for _ in range(3):
        assert worker.score(["len"], [], [[{"content": "ab"}]], {}) == {"len": [2.0]}
        time.sleep(1.5)
    assert worker._over_quota is None


def test_a_reward_can_define_a_dataclass_with_postponed_annotations(worker_factory):
    code = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\nclass Score:\n    value: float\n"
        "def reward(completions, **kwargs):\n    return [Score(0.5).value for _ in completions]\n"
    )
    worker = worker_factory([_spec("data", code)])
    assert worker.score(["data"], ["q"], ["a"], {}) == {"data": [0.5]}


def test_an_integer_past_the_float_range_is_that_rewards_own_error():
    reply = {"scores": {"huge": [10**400], "nan": [float("nan")], "good": [1]}, "errors": {}}
    good, bad = python_rewards._checked_result(reply, ["huge", "nan", "good"], 1)
    assert good == {"good": [1.0]}
    assert set(bad) == {"huge", "nan"}


def test_the_worker_asks_for_a_read_only_model_cache(monkeypatch):
    from core.inference import os_sandbox

    plans = []

    def prepare(plan):
        plans.append(plan)
        raise os_sandbox.SandboxUnavailableError("stop here")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", prepare)
    with pytest.raises(PythonRewardError):
        RewardWorker([_spec("len", LEN_REWARD)]).start()
    assert plans[0].model_cache_read_only is True


def test_dataset_columns_reach_python_rewards_only():
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_dict(
        {
            "question": ["q"],
            "solution": ["72"],
            "level": [3],
            "answer": ["other"],
            "image": ["x"],
        }
    )
    python = [{"type": "python", "code": LEN_REWARD}]
    mapped, _, _ = grpo.build_prompt_dataset(rows, "question", "solution", None, python)
    # image would switch TRL to its vision path; answer is the mapped reference, not the raw column.
    assert set(mapped.column_names) == {"prompt", "answer", "question", "solution", "level"}
    assert mapped[0]["answer"] == "72" and mapped[0]["level"] == 3
    built_in = [{"type": "numeric_match"}]
    mapped, _, _ = grpo.build_prompt_dataset(rows, "question", "solution", None, built_in)
    assert set(mapped.column_names) == {"prompt", "answer"}


def test_the_test_endpoint_passes_the_prompt_to_the_reward(client, unsandboxed):
    code = "def reward(prompts, completions, **kwargs):\n    return [len(p[-1]['content']) for p in prompts]\n"
    rows = _test(client, [{"type": "python", "code": code}], "a", prompt = "seven c").json()[
        "results"
    ]
    assert rows[0]["score"] == 7.0
