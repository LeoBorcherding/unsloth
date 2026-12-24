# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-written tool rules: allow a call unasked, ask before it, or block it, matched on tool name and arguments.

Block beats ask beats allow. Ask and block hold under Full access and in every account, and an unreadable store
or a pattern that runs too long restricts too. Allow only lifts the approval card, only in the owner's own chats,
and only for calls it matches whole. ``execute_tool`` enforces them; the tool loops check first to show a card.
"""

from __future__ import annotations

import contextvars
import fnmatch
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Optional

try:
    import regex as _engine
except ImportError:
    _engine = None

logger = logging.getLogger(__name__)

TOOL_HOOKS_SETTING_KEY = "tool_hooks"
ACTIONS = ("ask", "deny", "allow")
MAX_RULES = 200
MAX_TEXT = 1000
# A pattern that backtracks past this counts as matched for ask and block, and unmatched for allow.
MATCH_TIMEOUT_S = 0.25
# Redirects that write no file, dropped before an allow pattern reads a terminal command.
_INERT_REDIRECT = re.compile(r"\s(?:[0-9]?>&[0-9]|[0-9&]?>{1,2}\s*/dev/null)(?=[\s;&|]|$)")
_COMMAND_SEPARATOR = re.compile(r"[;&|\r\n]+")
# These run more than the words an allow pattern reads; any `$` but $NAME counts, as `${p@P}` runs a substitution.
_COMMAND_NESTING = re.compile(r"[`<>(){}]|\$[^\w\s]")

DENIED_MESSAGE = 'This tool call was blocked by the tool rule "{name}", so nothing ran.'
UNANSWERABLE_MESSAGE = (
    'The tool rule "{name}" needs your approval for this call, and this request can\'t show an '
    "approval card, so nothing ran."
)
# Their call is itself a card the user answers, so an ask rule adds nothing; deny still applies.
SELF_ASKING_TOOLS = frozenset({"ask_user", "connect_app"})
UNREADABLE_RULE_NAME = "tool rules could not be read"


@dataclass(frozen = True)
class HookVerdict:
    action: str
    rule_id: str
    rule_name: str


@dataclass(frozen = True)
class _Rule:
    id: str
    name: str
    tool: tuple[str, ...]
    field: str
    pattern: Any
    action: str
    project_id: str


_lock = threading.Lock()
_write_lock = threading.RLock()
_cache: Optional[tuple[_Rule, ...]] = None
# Whether this request can show an approval card; None when no route said, so confirm_tool_calls decides.
_card_channel: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "tool_hooks_card_channel", default = None
)


def set_card_channel(available: bool) -> None:
    _card_channel.set(bool(available))


def _text(
    value: Any,
    label: str,
    number: int,
    *,
    strip: bool = True,
) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"Rule {number}: {label} must be text.")
    if strip:
        value = value.strip()
    if len(value) > MAX_TEXT:
        raise ValueError(f"Rule {number}: {label} is longer than {MAX_TEXT} characters.")
    return value


def _choice(value: Any, options: tuple[str, ...], label: str, number: int, default: str) -> str:
    if value is None or value == "":
        return default
    if not isinstance(value, str) or value.strip().lower() not in options:
        raise ValueError(f"Rule {number}: {label} must be one of {', '.join(options)}.")
    return value.strip().lower()


def _compile_pattern(pattern: str) -> Any:
    return (_engine or re).compile(pattern, re.IGNORECASE)


def normalize_rules(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("Tool rules must be a list.")
    if len(value) > MAX_RULES:
        raise ValueError(f"At most {MAX_RULES} tool rules.")
    rules: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Rule {number} must be an object.")
        rule_id = _text(item.get("id"), "id", number) or uuid.uuid4().hex[:12]
        if rule_id in seen:
            rule_id = uuid.uuid4().hex[:12]
        seen.add(rule_id)
        tool = _text(item.get("tool"), "tool", number) or "*"
        pattern = _text(item.get("pattern"), "pattern", number, strip = False)
        if not pattern.strip():
            pattern = ""
        if pattern:
            try:
                _compile_pattern(pattern)
            except (re.error, getattr(_engine, "error", re.error)) as exc:
                raise ValueError(
                    f"Rule {number}: pattern is not a valid regular expression ({exc})."
                ) from None
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Rule {number}: enabled must be true or false.")
        rules.append(
            {
                "id": rule_id,
                "name": _text(item.get("name"), "name", number),
                "enabled": enabled,
                "tool": tool,
                "field": _text(item.get("field"), "field", number),
                "pattern": pattern,
                "action": _choice(item.get("action"), ACTIONS, "action", number, "ask"),
                "project_id": _text(item.get("project_id"), "project", number),
            }
        )
    return rules


def get_tool_hooks() -> list[dict[str, Any]]:
    """Raises when the store cannot be read, so the settings page never shows an empty list for it."""
    from storage.studio_db import get_app_setting
    from utils.account_context import OWNER, run_as

    value = run_as(OWNER, get_app_setting, TOOL_HOOKS_SETTING_KEY, None)
    if not isinstance(value, list):
        return []
    try:
        return normalize_rules(value)
    except ValueError:
        kept = []
        for item in value:
            try:
                kept.extend(normalize_rules([item]))
            except ValueError:
                continue
        return kept


def set_tool_hooks(value: Any) -> list[dict[str, Any]]:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    rules = normalize_rules(value)
    global _cache
    with _lock:
        run_as(OWNER, upsert_app_settings, {TOOL_HOOKS_SETTING_KEY: rules})
        _cache = _compile(rules)
    return rules


_RULE_KEY = ("tool", "field", "pattern", "action", "project_id")


def add_rule(rule: Any) -> list[dict[str, Any]]:
    """Appends one rule under a lock; the same rule already there is turned back on instead."""
    with _write_lock:
        current = get_tool_hooks()
        (candidate,) = normalize_rules([rule])
        key = tuple(candidate[field] for field in _RULE_KEY)
        for existing in current:
            if tuple(existing[field] for field in _RULE_KEY) == key:
                if existing["enabled"]:
                    return current
                return set_tool_hooks(
                    [dict(r, enabled = True) if r is existing else r for r in current]
                )
        return set_tool_hooks([*current, candidate])


def invalidate() -> None:
    global _cache
    with _lock:
        _cache = None


def _compile(rules: list[dict[str, Any]]) -> tuple[_Rule, ...]:
    compiled = []
    for rule in rules:
        if not rule["enabled"]:
            continue
        compiled.append(
            _Rule(
                id = rule["id"],
                name = rule["name"] or rule["tool"],
                tool = tuple(part.strip() for part in rule["tool"].split("|") if part.strip())
                or ("*",),
                field = rule["field"],
                pattern = _compile_pattern(rule["pattern"]) if rule["pattern"] else None,
                action = rule["action"],
                project_id = rule["project_id"],
            )
        )
    return tuple(compiled)


def _active_rules() -> Optional[tuple[_Rule, ...]]:
    """None when the store cannot be read, which callers refuse on: a block rule may be in it."""
    global _cache
    # Read under the lock, so a save cannot land between the read and the cache write.
    with _lock:
        if _cache is None:
            try:
                _cache = _compile(get_tool_hooks())
            except Exception:  # noqa: BLE001 - retried on the next call
                logger.warning("tool_hooks.read_failed", exc_info = True)
        return _cache


def _strings(value: Any) -> Iterator[str]:
    # A stack, not recursion: every level is matched, however deep the call nests it.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, bool):
            yield "true" if item else "false"
        elif isinstance(item, (int, float)):
            yield str(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def _tool_matches(rule: _Rule, name: str) -> bool:
    lowered = str(name or "").lower()
    return any(fnmatch.fnmatchcase(lowered, glob.lower()) for glob in rule.tool)


def _run(rule: _Rule, method: str, text: str) -> Any:
    """``search``, ``match`` or ``fullmatch``; a timeout matches for ask and block, never for allow."""
    find = getattr(rule.pattern, method)
    if _engine is None:
        return find(text)
    try:
        return find(text, timeout = MATCH_TIMEOUT_S, concurrent = True)
    except TimeoutError:
        logger.warning("tool_hooks.pattern_timed_out rule=%s", rule.id)
        return rule.action != "allow" or None


def _pattern_matches(rule: _Rule, text: str) -> bool:
    return _run(rule, "search", text) not in (None, False)


def _command_covered(rule: _Rule, command: str) -> bool:
    # From the start to a word boundary: an unanchored "git status" must not allow "rm -rf x git status".
    found = _run(rule, "match", command)
    return found is not None and (found.end() == len(command) or command[found.end()].isspace())


def _allows_command(rule: _Rule, arguments: Any) -> bool:
    """Every command in the line must match, or `^git status` would also allow `git status; rm -rf x`."""
    command = arguments.get("command") if isinstance(arguments, dict) else None
    if not isinstance(command, str):
        return False
    command = _INERT_REDIRECT.sub(" ", command)
    if _COMMAND_NESTING.search(command):
        return False
    parts = [part.strip() for part in _COMMAND_SEPARATOR.split(command) if part.strip()]
    return bool(parts) and all(_command_covered(rule, part) for part in parts)


def allows_terminal_command(pattern: str, command: str) -> bool:
    """Whether an allow rule with ``pattern`` would let this terminal command run unasked."""
    rule = _Rule("", "", ("terminal",), "", _compile_pattern(pattern), "allow", "")
    return _allows_command(rule, {"command": command})


def _allow_matches(rule: _Rule, name: str, arguments: Any) -> bool:
    if (
        rule.pattern is not None
        and str(name).lower() == "terminal"
        and rule.field in ("", "command")
    ):
        return _allows_command(rule, arguments)
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        arguments = arguments[rule.field]
    if rule.pattern is None:
        return True
    # Every value whole: an extra argument could carry what the pattern never saw, and
    # `print\(\d+\)` must not allow `print(1); import os`.
    texts = list(_strings(arguments))
    return bool(texts) and all(_run(rule, "fullmatch", t.strip()) is not None for t in texts)


def _arguments_match(rule: _Rule, name: str, arguments: Any) -> bool:
    if rule.action == "allow":
        return _allow_matches(rule, name, arguments)
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        arguments = arguments[rule.field]
    return rule.pattern is None or any(_pattern_matches(rule, text) for text in _strings(arguments))


def _owner_chat() -> bool:
    from utils.account_context import is_owner_context, via_api_key_context
    try:
        return is_owner_context() and not via_api_key_context()
    except Exception:  # noqa: BLE001 - no account context reads as not the owner
        return False


def _in_scope(rule: _Rule, session_id: Optional[str]) -> bool:
    # A project's chats share the session "project-<id>".
    return not rule.project_id or session_id == f"project-{rule.project_id}"


def evaluate(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
) -> Optional[HookVerdict]:
    rules = _active_rules()
    if rules is None:
        return HookVerdict("deny", "", UNREADABLE_RULE_NAME)
    asked = allowed = None
    for rule in rules:
        if rule.action == "ask" and (asked or name in SELF_ASKING_TOOLS):
            continue
        if rule.action == "allow" and (asked or allowed):
            continue
        if (
            _in_scope(rule, session_id)
            and _tool_matches(rule, name)
            and _arguments_match(rule, name, arguments)
        ):
            verdict = HookVerdict(rule.action, rule.id, rule.name)
            if rule.action == "deny":
                return verdict
            if rule.action == "ask":
                asked = verdict
            else:
                allowed = verdict
    if asked is None and allowed is not None and not _owner_chat():
        # Allow widens what runs unasked: the owner's console only, as with trusted folders.
        return None
    return asked or allowed


def denial(
    name: str,
    arguments: Any,
    *,
    confirm_tool_calls: bool,
    session_id: Optional[str] = None,
) -> Optional[str]:
    """The tool result for a call a rule stops outright, or None to carry on to the approval check."""
    from core.inference.llama_keepwarm import is_unattended

    cards = _card_channel.get()
    can_ask = not is_unattended() and (confirm_tool_calls if cards is None else cards)
    return execution_refusal(name, arguments, session_id = session_id, approved = can_ask)


def denied_message(verdict: HookVerdict) -> str:
    if verdict.rule_name == UNREADABLE_RULE_NAME and not verdict.rule_id:
        return "Studio could not read the tool rules, so nothing ran. Try again."
    return DENIED_MESSAGE.format(name = verdict.rule_name)


def execution_refusal(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
    approved: bool = False,
) -> Optional[str]:
    """Why the call must not run. An ask rule stops it too unless the user ``approved`` this call."""
    verdict = evaluate(name, arguments, session_id = session_id)
    if verdict is None or verdict.action == "allow":
        return None
    if verdict.action == "deny":
        return denied_message(verdict)
    return None if approved else UNANSWERABLE_MESSAGE.format(name = verdict.rule_name)


def may_restrict(name: Optional[str], *, session_id: Optional[str] = None) -> bool:
    """Before the arguments are known: whether a rule could stop a call to ``name``, or to any tool when None."""
    rules = _active_rules()
    return rules is None or any(
        rule.action != "allow"
        and _in_scope(rule, session_id)
        and (name is None or _tool_matches(rule, name))
        for rule in rules
    )


def asking_rule(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
) -> Optional[str]:
    verdict = evaluate(name, arguments, session_id = session_id)
    return verdict.rule_name if verdict is not None and verdict.action == "ask" else None
