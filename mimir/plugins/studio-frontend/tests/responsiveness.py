#!/usr/bin/env python3
"""Linux real native/production-Wasm pump regression, with a held journal writer.

Only loopback inference is used. The actual configure waits on its native flock;
Stop and another conversation's view must progress before that lock is released.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import uuid

from reconnect import Consumer, Provider, delta, digest
import smoke


def send(owner, method, params):
    owner.sequence += 1
    request = {"id": owner.sequence, "method": method, "params": params}
    body = json.dumps(request).encode()
    owner.process.stdin.write(struct.pack(">I", len(body)) + body)
    owner.process.stdin.flush()
    owner.trace.append({"process": owner.label, "request": request})
    return owner.sequence


def wait_for_writer(lock):
    inode = str(os.fstat(lock.fileno()).st_ino)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        blocked = [line for line in Path("/proc/locks").read_text().splitlines()
                   if "-> FLOCK" in line and any(field.endswith(":" + inode) for field in line.split())]
        if blocked:
            return blocked
        time.sleep(0.02)
    raise AssertionError("native configure never reached the held journal writer lock")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimir", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--install-timeout", type=int, default=180)
    args = parser.parse_args()
    binary, package = args.mimir.resolve(), args.package.resolve()
    out = args.out.resolve() / ("studio-responsiveness-" + uuid.uuid4().hex[:12])
    home, agent, first, second = [out / "sandbox" / name for name in ["home", "agent", "first", "second"]]
    for path in [home, agent, first, second]:
        path.mkdir(parents=True)
    provider = Provider()
    trace, processes = [], []
    report = {"status": "running", "binary": str(binary), "binary_sha256": digest(binary),
              "package": str(package), "wasm_sha256": digest(package / "plugin.wasm"),
              "install_timeout_seconds": args.install_timeout, "response_timeout_seconds": 10,
              "checks": [], "evidence": "native journal lock and loopback provider; production Wasm"}
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", ""),
           "MIMIR_CODING_AGENT_DIR": str(agent), "MIMIR_DISABLE_MODELS_FETCH": "1",
           "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
           "TERM": "xterm-256color", "NO_COLOR": "1"}
    (agent / "settings.json").write_text(json.dumps({"defaultProvider": "pump-test", "defaultModel": "offline"}))
    (agent / "models.json").write_text(json.dumps({"providers": {"pump-test": {
        "name": "Pump fixture", "baseUrl": provider.url, "api": "openai-chat-completions", "auth": "none",
        "models": {"offline": {"name": "Offline", "limit": {"context": 128000}, "input": ["text"]}}}}}))
    lock = None
    try:
        install = subprocess.run([str(binary), "plugin", "install", str(package)], cwd=home,
                                 env=env, capture_output=True, timeout=args.install_timeout)
        (out / "install.stdout.log").write_bytes(install.stdout)
        (out / "install.stderr.log").write_bytes(install.stderr)
        assert install.returncode == 0, install.stderr.decode(errors="replace")
        owner = Consumer(binary, env, home, out, "owner", trace)
        processes.append(owner)
        a, b = [owner.call("create", {"cwd": str(path)})["info"]["id"] for path in [first, second]]
        subscriptions = {id: owner.call("view", {"conversation_id": id})["subscription"] for id in [a, b]}
        requests, streams = {}, {}
        for id in [a, b]:
            requests[id] = owner.call("prompt", {"conversation_id": id, "submission_key": "held",
                                                 "text": "Wait for the pump regression."})["request_id"]
            streams[id] = provider.request()
        report.update(conversations=[a, b], requests=requests)
        # The lock already belongs to this isolated journal, not another user's data.
        locks = list(agent.rglob(a + ".jsonl.lock"))
        assert len(locks) == 1, locks
        lock = locks[0].open("r+")
        fcntl.flock(lock, fcntl.LOCK_EX)
        configure = send(owner, "configure", {"conversation_id": a, "configuration": {"mode": "plan"}})
        report["blocked_native_writer"] = wait_for_writer(lock)
        # This read waits on the same native configuration boundary. It must
        # remain independently retained rather than re-blocking the pump.
        models = send(owner, "models", {"conversation_id": a})
        smoke.TIMEOUT = 10  # Test assertion deadline only; no production timeout change.
        provider.send(streams[b], delta("VIEW_PROGRESS_WHILE_CONFIGURE_HELD"))
        owner.event(lambda frame: frame.get("subscription") == subscriptions[b]
                    and "VIEW_PROGRESS_WHILE_CONFIGURE_HELD" in json.dumps(frame.get("event", {})))
        assert not {configure, models}.intersection(owner.responses)
        report["checks"].append("live view progresses while real native configure is held")
        for id in [a, b]:
            cancelled = owner.call("cancel", {"conversation_id": id, "request_id": requests[id]})
            assert cancelled["cancel_requested"], cancelled
            streams[id].put(None)
        terminal = owner.completed(requests[b])
        assert terminal["event"]["stop_reason"] == "cancelled", terminal
        assert not {configure, models}.intersection(owner.responses)
        report["checks"].append("exact Stop responds for held and independent conversation; independent terminal cleanup precedes configure release")
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        lock = None
        while not {configure, models}.issubset(owner.responses):
            frame = owner.frame()
            trace.append({"process": owner.label, "response": frame})
            if "subscription" in frame:
                owner.events.append(frame)
            else:
                assert frame["id"] in {configure, models} and frame["id"] not in owner.responses, frame
                owner.responses[frame["id"]] = frame
        assert owner.responses[configure]["result"]["mode"] == "plan", owner.responses
        assert any(choice["id"] == "pump-test" for choice in owner.responses[models]["result"]), owner.responses
        terminal = owner.completed(requests[a])
        assert terminal["event"]["stop_reason"] == "cancelled", terminal
        assert len(provider.calls) == 2, provider.calls
        owner.finish()
        report["checks"].append("retained configure reply and exact terminal settle after release; two provider calls and clean EOF")
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        if lock:
            lock.close()
        provider.close()
        for process in processes:
            process.cleanup()
        report["provider_requests"] = provider.calls
        (out / "stdio.json").write_text(json.dumps(trace, indent=2))
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({"status": report["status"], "report": str(out / "report.json")}))


if __name__ == "__main__":
    main()
