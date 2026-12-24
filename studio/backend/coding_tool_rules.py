# SPDX-License-Identifier: AGPL-3.0-only
"""Check one Mimir tool call against Studio's tool rules, for the studio.tool-rules plugin.

Stdin is {"tool": <Mimir tool name>, "input": <its arguments>}. Exit 0 runs the call, 10 asks the
user, 20 refuses it; stderr is then the one-line reason. Anything else refuses it too.
"""

import json
import os
from pathlib import Path
import sys

# Invoked as python -I with the project as cwd. Import from the installed backend.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout = open(os.devnull, "w")

RUN, ASK, DENY, FAILED = 0, 10, 20, 125
ASK_MESSAGE = 'The tool rule "{name}" asks before this call runs.'
FAILED_MESSAGE = "Studio could not check this tool call against its tool rules, so it did not run."


def studio_call(tool: str, arguments):
    """The Studio tool name and arguments a rule reads, or None when the call runs no command."""
    if tool == "shell":
        # Only these two run nothing; anything else Mimir would still read as a run, or reject.
        if isinstance(arguments, dict) and arguments.get("action") in ("inspect", "terminate"):
            return None
        command = arguments.get("command") if isinstance(arguments, dict) else None
        return "terminal", {"command": command}
    return tool, arguments


def check(tool: str, arguments) -> tuple[int, str]:
    from state import tool_hooks

    call = studio_call(tool, arguments)
    if call is None:
        return RUN, ""
    # No account context here, so an allow rule never widens Coding; ask and deny hold in every account.
    verdict = tool_hooks.evaluate(*call)
    if verdict is None or verdict.action == "allow":
        return RUN, ""
    if verdict.action == "deny":
        return DENY, tool_hooks.denied_message(verdict)
    return ASK, ASK_MESSAGE.format(name = verdict.rule_name)


def main() -> int:
    try:
        request = json.load(sys.stdin)
        if (
            not isinstance(request, dict)
            or set(request) != {"tool", "input"}
            or not isinstance(request["tool"], str)
            or not request["tool"]
        ):
            raise ValueError('Expected {"tool", "input"}.')
        code, reason = check(request["tool"], request["input"])
    except Exception:  # noqa: BLE001 - any failure refuses the call
        code, reason = FAILED, FAILED_MESSAGE
    if reason:
        print(reason, file = sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
