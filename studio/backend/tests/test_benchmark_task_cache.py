# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Evals task list: lm_eval stays off Studio's import path, and its task index (minutes of
CPU for ~15k YAML files) is built once and never on the event loop."""

import asyncio
import importlib.util
import sys
import threading
import time

import pytest

from routes import benchmark as benchmark_routes


@pytest.fixture
def broken_lm_eval(tmp_path, monkeypatch):
    pkg = tmp_path / "lm_eval"
    (pkg / "tasks").mkdir(parents = True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks" / "__init__.py").write_text("raise RuntimeError('broken lm_eval install')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    saved = {k: v for k, v in sys.modules.items() if k == "lm_eval" or k.startswith("lm_eval.")}
    for name in saved:
        del sys.modules[name]
    yield
    for name in [k for k in sys.modules if k == "lm_eval" or k.startswith("lm_eval.")]:
        del sys.modules[name]
    sys.modules.update(saved)


def test_a_broken_lm_eval_install_does_not_stop_studio_importing_the_routes(broken_lm_eval):
    spec = importlib.util.spec_from_file_location(
        "_routes_benchmark_broken_lm_eval", benchmark_routes.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert "mmlu" in [t.id for t in module._get_task_cache()]


@pytest.fixture
def cold_cache(monkeypatch):
    # The import-time warmup shares the lock and the cache; with lm_eval installed it is still building.
    benchmark_routes._warmup.join(timeout = 900)
    assert not benchmark_routes._warmup.is_alive()
    monkeypatch.setattr(benchmark_routes, "_task_cache", None)


def _slow_build(record):
    def build():
        record.append(threading.get_ident())
        time.sleep(0.3)
        return list(benchmark_routes._CURATED_TASKS)

    return build


def test_requests_racing_the_warmup_build_the_task_index_once(monkeypatch, cold_cache):
    calls = []
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", _slow_build(calls))

    threads = [threading.Thread(target = benchmark_routes._get_task_cache) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1


def test_listing_tasks_builds_the_index_off_the_event_loop(monkeypatch, cold_cache):
    built_on = []
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", _slow_build(built_on))

    async def list_tasks():
        loop_thread = threading.get_ident()
        response = await benchmark_routes.list_benchmark_tasks(current_subject = "owner")
        return loop_thread, response

    loop_thread, response = asyncio.run(list_tasks())

    assert built_on and built_on[0] != loop_thread
    assert "mmlu" in [t.id for t in response.tasks]


class _FakeTaskManager:
    def __init__(self, index):
        self.task_index = index
        self.all_tasks = list(index)


def _task_config(monkeypatch, index, task_id):
    manager = _FakeTaskManager(index)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_get_task_manager", lambda: manager)
    response = asyncio.run(benchmark_routes.get_task_config(task_id, current_subject = "owner"))
    return response.num_fewshot


def test_task_config_reads_few_shot_from_an_included_template(tmp_path, monkeypatch):
    import yaml

    (tmp_path / "_default_template_yaml").write_text(
        "dataset_path: TIGER-Lab/MMLU-Pro\nnum_fewshot: 5\nprocess_docs: !function utils.process_docs\n"
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "_mid.yaml").write_text(
        "include: ../_default_template_yaml\nnum_fewshot: 3\n"
    )
    (tmp_path / "sub" / "math.yaml").write_text("include: _mid.yaml\ntask: mmlu_pro_math\n")
    (tmp_path / "biology.yaml").write_text(
        "include: _default_template_yaml\ntask: mmlu_pro_biology\n"
    )
    # A cycle must not recurse forever; the task still reads its own keys.
    (tmp_path / "a.yaml").write_text("include: b.yaml\nnum_fewshot: 1\n")
    (tmp_path / "b.yaml").write_text("include: a.yaml\n")
    index = {
        "mmlu_pro_biology": {"yaml_path": str(tmp_path / "biology.yaml")},
        "mmlu_pro_math": {"yaml_path": str(tmp_path / "sub" / "math.yaml")},
        "loop": {"yaml_path": str(tmp_path / "a.yaml")},
    }
    monkeypatch.delitem(yaml.FullLoader.yaml_constructors, "!function", raising = False)

    assert _task_config(monkeypatch, index, "mmlu_pro_biology") == 5
    # Relative to the including file's folder, nearest file wins.
    assert _task_config(monkeypatch, index, "mmlu_pro_math") == 3
    assert _task_config(monkeypatch, index, "loop") == 1
    # The `!function` tag is handled without touching PyYAML's shared loader.
    assert "!function" not in yaml.FullLoader.yaml_constructors


def test_task_index_build_does_not_grow_lm_evals_own_task_list(monkeypatch):
    manager = _FakeTaskManager({"some_new_task": {}})
    owned = manager.all_tasks
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_get_task_manager", lambda: manager)

    ids = [t.id for t in benchmark_routes._build_task_cache()]

    assert "some_new_task" in ids and "mmlu" in ids
    assert owned == ["some_new_task"]
