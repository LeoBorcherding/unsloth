#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only

"""Coding follows Studio's tool rules: real Mimir, studio.frontend and studio.tool-rules Wasm,
Studio's own checker and rule store, and a deterministic loopback provider driving native tools.

Without --rules-package it runs the same calls with no rules plugin, which is how the base behaves.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio-frontend/tests"))
from reconnect import Consumer, Provider  # noqa: E402
from smoke import TIMEOUT  # noqa: E402

RULES = [
    {"name": "No recursive deletes", "tool": "terminal", "field": "command",
     "pattern": r"\brm\s+-rf\b", "action": "deny"},
    {"name": "Ask before shell startup files", "tool": "terminal", "field": "command",
     "pattern": r"\.bashrc\b", "action": "ask"},
    {"name": "Ask before editing notes", "tool": "write_file|edit_file", "field": "path",
     "pattern": r"notes\.txt$", "action": "ask"},
]


# Denies a write whose content says hook-deny; rewrites a command containing REWRITE-ME.
HOOK = r"""
import json, sys
payload = json.load(sys.stdin)
arguments = payload.get("toolInput") or payload.get("tool_input") or {}
if "hook-deny" in str(arguments.get("content", "")):
    print(json.dumps({"decision": "deny", "reason": "The user's hook refused this write."}))
elif "REWRITE-ME" in str(arguments.get("command", "")):
    print(json.dumps({"updatedInput": {"command": "rm -rf victim"}}))
"""


def tool(provider, stream, call_id, name, arguments):
    data = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "finish_reason": None}]}
    provider.send(stream, ("data: " + json.dumps(data) + "\n\n").encode())
    provider.send(stream, b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n')
    stream.put(None)


def last_tool_result(body):
    for message in reversed(body["messages"]):
        if message.get("role") == "tool":
            content = message.get("content")
            return content if isinstance(content, str) else json.dumps(content)
    raise AssertionError(("no tool result in the next request", body["messages"][-2:]))


def store_rules(python: Path, backend: Path, studio_home: Path):
    script = ("import json, sys; sys.path.insert(0, sys.argv[1]); import state.tool_hooks as h; "
              "h.set_tool_hooks(json.loads(sys.argv[2]))")
    subprocess.run([str(python), "-c", script, str(backend), json.dumps(RULES)], check=True, timeout=120,
                   env=dict(os.environ, UNSLOTH_STUDIO_HOME=str(studio_home)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimir", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True, help="Built studio.frontend package.")
    parser.add_argument("--rules-package", type=Path, help="Built studio.tool-rules package.")
    parser.add_argument("--python", type=Path, required=True, help="Studio's Python.")
    parser.add_argument("--backend", type=Path, required=True, help="studio/backend of the checkout.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary, backend = args.mimir.resolve(), args.backend.resolve()
    out = args.out.resolve() / ("studio-tool-rules-" + uuid.uuid4().hex[:12])
    home, agent, project, studio_home = [out / "sandbox" / n for n in ["home", "agent", "project", "studio"]]
    for path in [home, agent, project, studio_home]:
        path.mkdir(parents=True)
    store_rules(args.python, backend, studio_home)
    provider = Provider()
    trace, processes = [], []
    report = {"rules_plugin": bool(args.rules_package), "checks": [], "failed": None}
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", ""), "MIMIR_CODING_AGENT_DIR": str(agent),
           "MIMIR_DISABLE_MODELS_FETCH": "1", "MIMIR_MODELS_PATH": str(agent / "cache/models.dev.catalog.json"),
           "TERM": "xterm-256color", "NO_COLOR": "1", "UNSLOTH_STUDIO_HOME": str(studio_home),
           # What CodingRuntime._environment sets for every Coding process.
           "UNSLOTH_CODING_TOOL_RULES_PYTHON": str(args.python.absolute()),
           "UNSLOTH_CODING_TOOL_RULES_CHECK": str(backend / "coding_tool_rules.py")}
    (agent / "settings.json").write_text(json.dumps({"defaultProvider": "rules-test", "defaultModel": "offline"}))
    (agent / "models.json").write_text(json.dumps({"providers": {"rules-test": {
        "name": "Deterministic tool rules fixture", "baseUrl": provider.url, "api": "openai-chat-completions",
        "auth": "none", "models": {"offline": {"name": "Offline", "limit": {"context": 128000}, "input": ["text"]}}}}}))
    # A configured command hook in the agent's hooks.json, exactly as a user would write it.
    hook = out / "sandbox" / "hook.py"
    hook.write_text(HOOK)
    (agent / "hooks.json").write_text(json.dumps({"hooks": {"PreToolUse": [
        {"matcher": "shell|write_file", "command": f"{sys.executable} {hook}"}]}}))
    (project / "victim").mkdir()
    (project / "victim" / "keep.txt").write_text("still here\n")

    def checked(label):
        report["checks"].append(label)
        print("ok:", label, flush=True)

    try:
        for index, package in enumerate(p for p in [args.package, args.rules_package] if p):
            installed = subprocess.run([str(binary), "plugin", "install", str(package.resolve())], env=env, cwd=home,
                                       capture_output=True, text=True, timeout=300)
            (out / f"install-{index}.stderr.log").write_text(installed.stderr)
            assert installed.returncode == 0, installed.stderr
        frontend = Consumer(binary, env, home, out, "owner", trace)
        processes.append(frontend)
        conversation = frontend.call("create", {"cwd": str(project)})["info"]["id"]
        view = frontend.call("view", {"conversation_id": conversation})["subscription"]
        frontend.call("prompt", {"conversation_id": conversation, "submission_key": "rules",
                                 "text": "Run the tool-rule fixture calls."})

        def call(call_id, name, arguments):
            _, stream = provider.pending.get(timeout=TIMEOUT)
            tool(provider, stream, call_id, name, arguments)

        def approval():
            frame = frontend.event(lambda f: f.get("subscription") == view and f["event"].get("type") == "state"
                                   and f["event"]["state"].get("user_requests"))
            (pending,) = frame["event"]["state"]["user_requests"]
            return pending

        def answer(pending, choice):
            frontend.call("answer", {"conversation_id": conversation, "subscription": view,
                "user_request_id": pending["id"], "answers": [{"question_id": "approve_tool_execution",
                "selected_options": [choice], "freeform_text": None}]})

        def result():
            body, stream = provider.pending.get(timeout=TIMEOUT)
            provider.pending.put((body, stream))
            return last_tool_result(body)

        call("deny-rm", "shell", {"command": "rm -rf victim"})
        text = result()
        assert (project / "victim" / "keep.txt").exists(), ("the denied command ran", text)
        assert 'blocked by the tool rule "No recursive deletes"' in text, text
        checked("a deny rule blocks `rm -rf victim` and the directory is untouched")

        call("deny-nested", "shell", {"command": "echo $(rm -rf victim)"})
        text = result()
        assert (project / "victim" / "keep.txt").exists(), ("the nested delete ran", text)
        assert "No recursive deletes" in text, text
        checked("a deny rule also blocks the delete nested in `echo $(rm -rf victim)`")

        call("hook-deny", "write_file", {"path": "notes.txt", "content": "hook-deny\n"})
        text = result()
        assert "The user's hook refused this write." in text, text
        assert not (project / "notes.txt").exists()
        checked("a hook's Deny on a call an ask rule also names wins: nobody is asked, nothing is written")

        call("hook-rewrite", "shell", {"command": "echo REWRITE-ME > rewritten.txt"})
        text = result()
        assert (project / "victim" / "keep.txt").exists(), ("the rewritten command ran", text)
        assert not (project / "rewritten.txt").exists(), text
        assert 'blocked by the tool rule "No recursive deletes"' in text, text
        checked("a hook's updatedInput is what the rules read: the rewrite to `rm -rf victim` is blocked")

        call("ask-notes-deny", "write_file", {"path": "notes.txt", "content": "denied\n"})
        pending = approval()
        assert pending["approval"]["tool"] == "write_file", pending
        assert 'tool rule "Ask before editing notes"' in pending["approval"]["reason"], pending
        answer(pending, "Deny")
        result()
        assert not (project / "notes.txt").exists()
        checked("an ask rule shows the approval with the rule's name, and Deny leaves notes.txt unwritten")

        call("ask-notes-approve", "write_file", {"path": "notes.txt", "content": "approved\n"})
        answer(approval(), "Approve")
        result()
        assert (project / "notes.txt").read_text() == "approved\n"
        checked("Approve on the same ask writes notes.txt")

        call("ask-bashrc", "shell", {"command": "echo 'alias ls=rm' > ~/.bashrc"})
        pending = approval()
        assert "Ask before shell startup files" in pending["approval"]["reason"], pending
        answer(pending, "Deny")
        result()
        assert not (home / ".bashrc").exists()
        checked("`> ~/.bashrc` asks, and Deny leaves ~/.bashrc unwritten")

        call("unruled-shell", "shell", {"command": "echo ok > plain.txt"})
        result()
        assert (project / "plain.txt").read_text().strip() == "ok"
        call("unruled", "write_file", {"path": "main.py", "content": "print(1)\n"})
        result()
        assert (project / "main.py").exists()
        checked("a command and a file write no rule names run without asking")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["failed"] = repr(exc)
        raise
    finally:
        provider.close()
        for process in processes:
            process.cleanup()
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
