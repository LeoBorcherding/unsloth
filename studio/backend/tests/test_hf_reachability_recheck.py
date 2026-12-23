# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An expired "unreachable" verdict must not make every later load wait for the full probe again."""

from __future__ import annotations

import threading
import time

import pytest

import utils.transformers_version as tv
import utils.utils as uu


@pytest.fixture
def probe(monkeypatch):
    state = {"verdict": True, "delay": 0.0, "calls": 0}
    release = threading.Event()

    def _probe(*_a, **_k):
        state["calls"] += 1
        if state["delay"]:
            release.wait(state["delay"])
        return state["verdict"]

    monkeypatch.setattr(tv, "hf_endpoint_unreachable", _probe)
    monkeypatch.delenv("UNSLOTH_OFFLINE_PROBE", raising = False)
    monkeypatch.setattr(uu, "_HF_REACHABILITY_TTL_S", 0.05)
    uu.reset_hf_reachability_cache()
    yield state
    release.set()
    uu.reset_hf_reachability_cache()


def _expire():
    time.sleep(0.1)


def test_a_dead_route_costs_the_budget_not_the_probe(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["delay"] = 5.0  # a blackholed route: the probe runs to its timeouts
    started = time.monotonic()
    assert uu.hf_unreachable() is True
    assert time.monotonic() - started < uu._HF_UNREACHABLE_RECHECK_BUDGET_S + 1.0


def test_the_memo_the_load_guard_reads_also_answers_within_the_budget(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["delay"] = 5.0
    started = time.monotonic()
    assert uu.hf_reachability_memo() is True
    assert time.monotonic() - started < uu._HF_UNREACHABLE_RECHECK_BUDGET_S + 1.0


def test_reconnecting_is_seen_on_the_next_request(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["verdict"] = False  # the plug is back; an online Hub answers inside the budget
    assert uu.hf_unreachable() is False
    assert uu.hf_reachability_memo() is False


def test_a_slow_recheck_updates_the_memo_when_it_finishes(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["delay"] = uu._HF_UNREACHABLE_RECHECK_BUDGET_S + 0.5
    probe["verdict"] = False
    assert uu.hf_unreachable() is True
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and uu._hf_reachability[1] is not False:
        time.sleep(0.05)
    assert uu._hf_reachability[1] is False


def test_concurrent_checks_share_one_recheck(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["delay"] = 3.0
    calls_before = probe["calls"]
    results = []
    threads = [threading.Thread(target = lambda: results.append(uu.hf_unreachable())) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout = 10)
    assert results == [True] * 4
    assert probe["calls"] - calls_before == 1


def test_a_reachable_verdict_still_probes_in_full(probe):
    probe["verdict"] = False
    assert uu.hf_unreachable() is False
    _expire()
    probe["verdict"] = True
    probe["delay"] = 0.3
    assert uu.hf_unreachable() is True


def test_a_reset_discards_a_recheck_still_running(probe):
    assert uu.hf_unreachable() is True
    _expire()
    probe["delay"] = uu._HF_UNREACHABLE_RECHECK_BUDGET_S + 0.3
    probe["verdict"] = False
    assert uu.hf_unreachable() is True
    uu.reset_hf_reachability_cache()
    time.sleep(0.6)
    assert uu._hf_reachability is None
