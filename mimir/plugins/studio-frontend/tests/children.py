#!/usr/bin/env python3
"""Read-only exact-attempt child inspection through real production Wasm/native processes.

A gated loopback provider drives native agent tools; the inspector never receives
individual delegation controls. No live provider credentials or GPU are used.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from reconnect import Consumer, Provider, digest
from smoke import TIMEOUT


def tool(provider, stream, call_id, name, arguments):
    data = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id,
        "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "finish_reason": None}]}
    provider.send(stream, ("data: " + json.dumps(data) + "\n\n").encode())
    provider.send(stream, b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n')
    stream.put(None)


def request(provider, child=False):
    body, stream = provider.pending.get(timeout=TIMEOUT)
    is_child = "<delegated_task>" in json.dumps(body["messages"])
    assert is_child == child, ("unexpected request identity", child, body)
    return body, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimir", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--component-cache", type=Path,
        help="Copy an existing behaviorless Wasmtime cache into the isolated sandbox; installation and all workload assertions still run.")
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-children-" + uuid.uuid4().hex[:12])
    home, agent, project = [out / "sandbox" / name for name in ["home", "agent", "project"]]
    for path in [home, agent, project]:
        path.mkdir(parents=True)
    if args.component_cache:
        shutil.copytree(args.component_cache.resolve(), agent / "cache/wasmtime")
    provider = Provider()
    trace, processes = [], []
    report = {"status": "running", "evidence": "real native processes and production Wasm, deterministic loopback provider",
        "binary": str(binary), "binary_sha256": digest(binary), "package": str(package),
        "plugin_sha256": digest(package / "plugin.wasm"), "timeout_seconds": TIMEOUT,
        "component_cache_source": str(args.component_cache.resolve()) if args.component_cache else None, "checks": []}
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", ""), "MIMIR_CODING_AGENT_DIR": str(agent),
        "MIMIR_DISABLE_MODELS_FETCH": "1", "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
        "TERM": "xterm-256color", "NO_COLOR": "1"}
    (agent / "settings.json").write_text(json.dumps({"defaultProvider": "child-test", "defaultModel": "offline", "model": {"thinkingEffort": "high"}}))
    (agent / "models.json").write_text(json.dumps({"providers": {"child-test": {
        "name": "Deterministic child fixture", "baseUrl": provider.url, "api": "openai-chat-completions", "auth": "none",
        "models": {"offline": {"name": "Offline", "limit": {"context": 128000}, "input": ["text"]}}}}}))
    (project / "oversized.txt").write_text("PUBLIC_TOOL_DETAIL\n" + ("x" * 100 + "\n") * 400)

    def launch(label):
        frontend = Consumer(binary, env, home, out, label, trace)
        processes.append(frontend)
        return frontend

    def child_event(frontend, handle=None, attempt=1, terminal=False, subscription=None):
        return frontend.event(lambda f: (subscription is None or f.get("subscription") == subscription)
            and f.get("event", {}).get("type") == "child"
            and f["event"]["child"]["attempt"] == attempt
            and (handle is None or f["event"]["child"]["handle"] == handle)
            and (not terminal or f["event"]["child"]["status"] not in ["queued", "running"]))["event"]["child"]

    try:
        installed = subprocess.run([str(binary), "plugin", "install", str(package)], env=env, cwd=home,
            capture_output=True, text=True, timeout=180)
        (out / "install.stdout.log").write_text(installed.stdout)
        (out / "install.stderr.log").write_text(installed.stderr)
        assert installed.returncode == 0, installed.stderr
        frontend = launch("owner")
        conversation = frontend.call("create", {"cwd": str(project)})["info"]["id"]
        opened = frontend.call("view", {"conversation_id": conversation})
        assert opened["event"]["children"] == []
        admitted = frontend.call("prompt", {"conversation_id": conversation, "submission_key": "launch-key", "text": "Delegate a bounded inspection."})
        _, stream = request(provider)
        tool(provider, stream, "launch-child", "agent", {"operation": {"kind": "launch", "agent": "general-purpose"},
            "brief": {"objective": "Inspect oversized.txt and report the result."}, "description": "Native child inspection", "run_in_background": True})
        child = child_event(frontend)
        handle = child["handle"]
        report["handle"] = handle
        # Parent and child provider requests may race; identify actual native scoped input.
        streams = {}
        for _ in range(2):
            body, stream = provider.pending.get(timeout=TIMEOUT)
            key = "child" if "<delegated_task>" in json.dumps(body["messages"]) else "root"
            assert key not in streams
            streams[key] = stream
        tool(provider, streams["child"], "read-large", "read_file", {"paths": ["oversized.txt"]})
        _, child_stream = request(provider, child=True)
        retained = "FIRST_EXACT_OUTCOME\n" + "r" * 40000
        provider.complete(child_stream, retained)
        first = child_event(frontend, handle, terminal=True)
        assert first["status"] == "completed", first
        assert first["completion_pending"] is True
        assert first["cut"]["journal"] == {"child": handle}
        params = {"conversation_id": conversation, "handle": handle, "attempt": 1}
        detail = frontend.call("child_detail", params)
        assert detail["child"]["completion_pending"] is True
        assert detail["outcome"]["handle"] == handle and detail["outcome"]["attempt"] == 1
        assert detail["outcome"]["result"].startswith("FIRST_EXACT_OUTCOME")
        assert detail["outcome"]["result_clipped"] is True
        assert len(detail["outcome"]["result"].encode()) <= 16384
        again = frontend.call("child_detail", params)
        assert again == detail, "inspection cannot consume a parent completion"
        rows, pages = frontend.history(conversation, first["cut"])
        assert all(page["bytes"] <= 1024 for page in pages)
        assert any(row.get("tool", {}).get("output", "").startswith("1\tPUBLIC_TOOL_DETAIL") or "PUBLIC_TOOL_DETAIL" in row.get("tool", {}).get("output", "") for row in rows), rows
        assert any(row.get("tool", {}).get("clipped") for row in rows)
        assert any(row.get("kind") == "assistant" and row.get("clipped") for row in rows)
        report["first_cut"] = first["cut"]
        report["checks"].append("captured exact child cut, oversized entry chunk hydration and clipped result; repeat inspection preserves completion_pending")
        frontend.call("close_view", {"subscription": opened["subscription"]})
        reopened = frontend.call("view", {"conversation_id": conversation})
        # Native captures children as of the root cut, not independently current
        # children. A parent mid-response can still have a pre-launch root cut;
        # its retained ordered suffix then replays the child forward.
        captured = next((c for c in reopened["event"]["children"] if c["handle"] == handle and c["attempt"] == 1 and c["status"] == "completed"), None)
        if captured is None:
            captured = child_event(frontend, handle, terminal=True, subscription=reopened["subscription"])
        assert captured["attempt"] == 1 and captured["status"] == "completed"
        assert captured["completion_pending"] is True
        # Only the parent model claims its result, then starts a continued attempt.
        tool(provider, streams["root"], "parent-boundary", "wait_for_updates", {"timeout_seconds": 1})
        body, root_stream = request(provider)
        assert "FIRST_EXACT_OUTCOME" in json.dumps(body["messages"]), "parent still receives retained completion after inspection"
        tool(provider, root_stream, "continue-child", "agent", {"operation": {"kind": "continue", "handle": handle},
            "brief": {"objective": "Continue the same child with another exact result."}, "description": "Second native attempt", "run_in_background": True})
        second = child_event(frontend, handle, attempt=2)
        streams = {}
        for _ in range(2):
            body, stream = provider.pending.get(timeout=TIMEOUT)
            key = "child" if "<delegated_task>" in json.dumps(body["messages"]) else "root"
            assert key not in streams
            streams[key] = stream
        old = frontend.call("child_detail", params)
        assert old["child"] is None
        assert old["outcome"] == detail["outcome"]
        provider.complete(streams["child"], "SECOND_EXACT_OUTCOME")
        second = child_event(frontend, handle, attempt=2, terminal=True)
        current = frontend.call("child_detail", {**params, "attempt": 2})
        assert current["outcome"]["result"] == "SECOND_EXACT_OUTCOME"
        assert frontend.call("child_detail", params)["outcome"] == detail["outcome"]
        assert frontend.history(conversation, first["cut"])[0] == rows, "old immutable cut stays readable after continuation"
        report["second_cut"] = second["cut"]
        report["checks"].append("continuation preserves earlier immutable cut and exact outcome, with null mismatched current child")
        frontend.call("child_detail", {**params, "attempt": 3}, error="not_found")
        frontend.call("child_detail", {**params, "attempt": 0}, error="invalid")
        for method in ["launch_child", "continue_child", "steer_child", "stop_child"]:
            frontend.call(method, params, error="invalid")
        # Settle the parent through normal model-owned completion delivery.
        tool(provider, streams["root"], "parent-second-boundary", "wait_for_updates", {"timeout_seconds": 1})
        _, stream = request(provider)
        provider.complete(stream, "Parent completed after inspecting both attempts.")
        frontend.completed(admitted["request_id"])
        final = frontend.call("view", {"conversation_id": conversation})
        root_rows, _ = frontend.history(conversation, final["event"]["root"]["cut"])
        identities = {(r["child"]["handle"], r["child"]["attempt"]) for r in root_rows if r["kind"] == "child"}
        assert {(handle, 1), (handle, 2)} <= identities, root_rows
        assert all(r["child"]["historical"] and r["child"]["cut"] is None for r in root_rows if r["kind"] == "child")
        frontend.call("close", {"conversation_id": conversation})
        frontend.finish()
        fresh = launch("reopened-owner")
        fresh.call("open", {"conversation_id": conversation})
        assert fresh.call("child_detail", params)["outcome"] == detail["outcome"]
        assert fresh.call("child_detail", {**params, "attempt": 2})["outcome"]["result"] == "SECOND_EXACT_OUTCOME"
        fresh.call("close", {"conversation_id": conversation})
        fresh.finish()
        report["checks"].append("compact historical root completion identities and exact outcomes survive actual native process reopen; no individual controls")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for frontend in processes:
            frontend.cleanup()
        provider.close()
        (out / "stdio.json").write_text(json.dumps(trace, indent=2))
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
