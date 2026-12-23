# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-written tool rules: allow, ask or deny a call before it runs, matched on tool name and arguments.

Deny beats ask beats allow. Deny and ask hold under Full access and in every account; allow only lifts
the approval prompt, never the OS sandbox, and only in the owner's own chats.
"""

from __future__ import annotations

import contextvars
import fnmatch
import functools
import json
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

TOOL_HOOKS_SETTING_KEY = "tool_hooks"
EVENTS = ("pre_tool_use",)
ACTIONS = ("allow", "ask", "deny")
SCOPES = ("global", "model", "project", "skill")
MAX_RULES = 200
MAX_TEXT = 1000
# Arguments longer or deeper than this can't be checked: Ask and Block then match, Allow never does.
MAX_SUBJECT_CHARS = 200_000
_MAX_DEPTH = 12
_RANK = {"allow": 0, "ask": 1, "deny": 2}

DENIED_MESSAGE = 'This tool call was blocked by the tool rule "{name}", so nothing ran.'
UNANSWERABLE_MESSAGE = (
    'The tool rule "{name}" needs your approval for this call, and this request can\'t show an '
    "approval card, so nothing ran."
)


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
    pattern: Optional[re.Pattern]
    action: str
    scope: str
    scope_value: str


# Stands in while the rules can't be read: what they would stop is not known, so nothing runs.
_UNREADABLE = _Rule(
    id = "",
    name = "The tool rules could not be read",
    tool = ("*",),
    field = "",
    pattern = None,
    action = "deny",
    scope = "global",
    scope_value = "",
)

_lock = threading.Lock()
_write_lock = threading.RLock()
_cache: Optional[tuple[_Rule, ...]] = None
_generation = 0
# Whether this request's stream can show an approval card; Full access sends confirm_tool_calls=false.
_card_channel: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tool_hooks_card_channel", default = False
)


def set_card_channel(available: bool) -> None:
    """Called by the chat routes once they know whether the client renders approval cards."""
    _card_channel.set(bool(available))


# Skills loaded in this request (read_skill or an @mention); a "skill" rule applies only after its load.
_loaded_skills: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "tool_hooks_loaded_skills", default = None
)
# read_skill calls in the submitted history: unverified, so they widen ask and block, never allow.
_history_skills: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "tool_hooks_history_skills", default = frozenset()
)


def begin_request(card_channel: bool, messages: Any = None) -> None:
    """Called once per chat request: whether cards can show, and the skills earlier turns read."""
    set_card_channel(card_channel)
    read: set[str] = set()
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict) and hasattr(message, "model_dump"):
            message = message.model_dump()
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        for call in calls if isinstance(calls, list) else ():
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or function.get("name") != "read_skill":
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            if isinstance(arguments, dict) and isinstance(arguments.get("name"), str):
                read.add(arguments["name"].strip().lower())
    _history_skills.set(frozenset(read))
    _loaded_skills.set(set())


def note_skill_loaded(name: Any) -> None:
    if not isinstance(name, str) or not name.strip():
        return
    loaded = _loaded_skills.get()
    if loaded is None:
        loaded = set()
        _loaded_skills.set(loaded)
    loaded.add(name.strip().lower())


def _text(
    value: Any,
    label: str,
    number: int,
    *,
    required: bool = False,
) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"Rule {number}: {label} must be text.")
    value = value.strip()
    if len(value) > MAX_TEXT:
        raise ValueError(f"Rule {number}: {label} is longer than {MAX_TEXT} characters.")
    if required and not value:
        raise ValueError(f"Rule {number}: {label} is required.")
    return value


def _choice(value: Any, options: tuple[str, ...], label: str, number: int, default: str) -> str:
    if value is None or value == "":
        return default
    if not isinstance(value, str) or value.strip().lower() not in options:
        raise ValueError(f"Rule {number}: {label} must be one of {', '.join(options)}.")
    return value.strip().lower()


def normalize_rules(value: Any) -> list[dict[str, Any]]:
    """Validates a rule list from the settings page; raises ValueError with a message for the user."""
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
        pattern = _text(item.get("pattern"), "pattern", number)
        if pattern:
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"Rule {number}: pattern is not a valid regular expression ({exc})."
                ) from None
        scope = _choice(item.get("scope"), SCOPES, "scope", number, "global")
        scope_value = _text(
            item.get("scope_value"), "scope value", number, required = scope != "global"
        )
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Rule {number}: enabled must be true or false.")
        rules.append(
            {
                "id": rule_id,
                "name": _text(item.get("name"), "name", number),
                "enabled": enabled,
                "event": _choice(item.get("event"), EVENTS, "event", number, "pre_tool_use"),
                "tool": tool,
                "field": _text(item.get("field"), "field", number),
                "pattern": pattern,
                "action": _choice(item.get("action"), ACTIONS, "action", number, "ask"),
                "scope": scope,
                "scope_value": scope_value if scope != "global" else "",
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
        # A hand-edited store: keep the rules that still read, drop the rest.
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
    with _write_lock:
        run_as(OWNER, upsert_app_settings, {TOOL_HOOKS_SETTING_KEY: rules})
        invalidate()
    return rules


_RULE_KEY = ("tool", "field", "pattern", "action", "scope", "scope_value")


def add_rule(rule: Any) -> list[dict[str, Any]]:
    """Appends one rule under a lock, keeping the list as is when the same rule is already there."""
    with _write_lock:
        current = get_tool_hooks()
        (candidate,) = normalize_rules([rule])
        key = tuple(candidate[field] for field in _RULE_KEY)
        if any(tuple(existing[field] for field in _RULE_KEY) == key for existing in current):
            return current
        return set_tool_hooks([*current, candidate])


def invalidate() -> None:
    global _cache, _generation
    with _lock:
        _cache = None
        _generation += 1


def _compile(rules: list[dict[str, Any]]) -> tuple[_Rule, ...]:
    compiled = []
    for rule in rules:
        if not rule["enabled"] or rule["event"] != "pre_tool_use":
            continue
        compiled.append(
            _Rule(
                id = rule["id"],
                name = rule["name"] or rule["tool"],
                tool = tuple(part.strip() for part in rule["tool"].split("|") if part.strip())
                or ("*",),
                field = rule["field"],
                pattern = re.compile(rule["pattern"], re.IGNORECASE) if rule["pattern"] else None,
                action = rule["action"],
                scope = rule["scope"],
                scope_value = rule["scope_value"],
            )
        )
    return tuple(compiled)


def _active_rules() -> tuple[_Rule, ...]:
    global _cache
    with _lock:
        if _cache is not None:
            return _cache
        generation = _generation
    try:
        rules = _compile(get_tool_hooks())
    except Exception as exc:  # noqa: BLE001 - whatever the reason, the rules are not known
        logger.warning("The tool rules could not be read: %s", exc)
        return (_UNREADABLE,)
    with _lock:
        # A save that landed while this read ran must not be shadowed by the older snapshot.
        if generation == _generation:
            _cache = rules
    return rules


def _texts(value: Any, *, yes_or_no: bool) -> Optional[list[str]]:
    """Every string or number, keys too, or None when the value is too long or too deep to check whole."""
    texts: list[str] = []

    def walk(item: Any, depth: int) -> bool:
        if depth > _MAX_DEPTH:
            return False
        if isinstance(item, str):
            if len(item) > MAX_SUBJECT_CHARS:
                return False
            texts.append(item)
        elif isinstance(item, bool):
            if yes_or_no:
                texts.append("true" if item else "false")
        elif isinstance(item, (int, float)):
            texts.append(str(item))
        elif isinstance(item, dict):
            return all(walk(child, depth + 1) for pair in item.items() for child in pair)
        elif isinstance(item, (list, tuple)):
            return all(walk(child, depth + 1) for child in item)
        return True

    return texts if walk(value, 0) else None


def _readings(text: str, pattern: str) -> set[str]:
    """What a shell and Windows make of it: a line that ends in a backslash goes on, and either slash will do.

    Only the slash the pattern is written with: "all but /my/project/" matches every path in the other one.
    """
    joined = text.replace("\\\r\n", "").replace("\\\n", "")
    slashes = joined.replace("\\\\", "\\").replace("\\", "/")
    if "/" in pattern:
        return {text, joined, slashes}
    if "\\\\" in pattern:
        return {text, joined, slashes.replace("/", "\\")}
    return {text, joined}


def _named_after_server(name: str) -> Optional[str]:
    """An MCP tool as mcp__github__..., where its real name has the server's random id; None if that can't be read."""
    try:
        from core.inference.tools import _mcp_raw_tool_name
        from storage.mcp_servers_db import get_server_for_tool

        server = get_server_for_tool(name.split("__", 2)[1]) or {}
        tool = _mcp_raw_tool_name(name)
    except Exception as exc:  # noqa: BLE001 - whatever the reason, the server is not known
        logger.warning("The server of %s could not be read: %s", name, exc)
        return None
    shown = re.sub(r"\W+", "_", str(server.get("display_name") or "").lower()).strip("_")
    return f"mcp__{shown}__{tool.lower()}"


def _tool_matches(rule: _Rule, name: str, by_server: Callable[[], Optional[str]]) -> bool:
    lowered = name.lower()
    globs = [glob.lower() for glob in rule.tool]
    if any(fnmatch.fnmatchcase(lowered, glob) for glob in globs):
        return True
    globs = [glob for glob in globs if glob.startswith("mcp__")]
    if not globs or not name.startswith("mcp__"):
        return False
    shown = by_server()
    if shown is None:
        # It may be the server in the rule: ask and deny hold, allow does not.
        return rule.action != "allow"
    return any(fnmatch.fnmatchcase(shown, glob) for glob in globs)


def _arguments_match(rule: _Rule, name: str, arguments: Any) -> bool:
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        subject = arguments[rule.field]
    else:
        # Without the names of the arguments themselves.
        subject = list(arguments.values()) if isinstance(arguments, dict) else arguments
    if rule.pattern is None:
        return True
    # true and false count only in a field the rule names: elsewhere they would trip "all but this command".
    texts = _texts(subject, yes_or_no = bool(rule.field))
    if rule.action == "allow":
        # Allow widens what runs unasked, so a stray match must not carry a chained command with it.
        shell = name.lower() in _SHELL_TOOLS
        return bool(texts) and all(_allow_covers(rule.pattern, text, shell) for text in texts)
    return texts is None or any(
        rule.pattern.search(reading)
        for text in texts
        for reading in _readings(text, rule.pattern.pattern)
    )


# A shell allow may cover a command plus its arguments; any other tool's payload must match whole.
_SHELL_TOOLS = frozenset({"terminal"})
# Anything that could chain, substitute or redirect a second command after the allowed one.
_SHELL_CONTROL = re.compile(r"[;&|`$<>\n\r\x00]")


def _allow_covers(pattern: re.Pattern, text: str, shell: bool) -> bool:
    """Shell: the command and its arguments, with no control characters. Otherwise the whole text."""
    if not shell:
        return pattern.fullmatch(text.strip()) is not None
    if _SHELL_CONTROL.search(text):
        return False
    subject = text.strip()
    found = pattern.match(subject)
    return found is not None and (found.end() == len(subject) or subject[found.end()].isspace())


def _model_matches(glob: str, model: str) -> bool:
    """By id or path, or by the name Unsloth shows for it; [ ] are part of a file's name, not a set."""
    from core.inference.model_ids import public_model_id

    names = [name.replace("\\", "/").lower() for name in (model, public_model_id(model))]
    names += [name.rsplit("/", 1)[-1] for name in names]
    glob = glob.replace("\\", "/").lower().replace("[", "[[]")
    return any(fnmatch.fnmatchcase(name, glob) for name in names)


def _scope_matches(
    rule: _Rule, model: Optional[str], session_id: Optional[str], thread_id: Optional[str]
) -> bool:
    if rule.scope == "global":
        return True
    if rule.scope == "model":
        return bool(model) and _model_matches(rule.scope_value, str(model))
    if rule.scope == "skill":
        skill = rule.scope_value.strip().lower()
        if skill in (_loaded_skills.get() or ()):
            return True
        return rule.action != "allow" and skill in _history_skills.get()
    # A project's chats share session_id "project-<id>"; a lone chat's session is its thread.
    wanted = {rule.scope_value, f"project-{rule.scope_value}"}
    return bool(wanted & {session_id or "", thread_id or ""} - {""})


def _owner_chat() -> bool:
    from utils.account_context import is_owner_context, via_api_key_context
    try:
        return is_owner_context() and not via_api_key_context()
    except Exception:  # noqa: BLE001 - no account context reads as not the owner
        return False


def evaluate(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[HookVerdict]:
    """The strongest matching rule's verdict, or None when no rule matches."""
    if not isinstance(name, str) or not name:
        return None
    rules = _active_rules()
    if not rules:
        return None
    by_server = functools.cache(lambda: _named_after_server(name))
    best: Optional[_Rule] = None
    for rule in rules:
        if best is not None and _RANK[rule.action] <= _RANK[best.action]:
            continue
        if (
            _tool_matches(rule, name, by_server)
            and _scope_matches(rule, model, session_id, thread_id)
            and _arguments_match(rule, name, arguments)
        ):
            best = rule
            if rule.action == "deny":
                break
    if best is None:
        return None
    if best.action == "allow" and not _owner_chat():
        # Allow widens what runs unasked: the owner's console only, as with trusted folders.
        return None
    return HookVerdict(best.action, best.id, best.name)


def denial(
    name: str,
    arguments: Any,
    *,
    confirm_tool_calls: bool,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    """The tool result for a call a rule stops outright, or None to carry on to the approval check."""
    verdict = evaluate(name, arguments, model = model, session_id = session_id, thread_id = thread_id)
    if verdict is None:
        return None
    if verdict.action == "deny":
        return DENIED_MESSAGE.format(name = verdict.rule_name)
    if verdict.action == "ask" and not (confirm_tool_calls or _card_channel.get()):
        return UNANSWERABLE_MESSAGE.format(name = verdict.rule_name)
    return None


def may_gate(name: str) -> bool:
    """Before the arguments are known: whether an ask or deny rule could stop a call to ``name``."""
    if not isinstance(name, str) or not name:
        return False
    # Runs on every piece of a streamed call, so it takes the server as not known instead of reading its name.
    return any(
        rule.action != "allow" and _tool_matches(rule, name, lambda: None)
        for rule in _active_rules()
    )


def asking_rule(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    """The name of the ask rule behind an approval card; the client never answers that card from memory."""
    verdict = evaluate(name, arguments, model = model, session_id = session_id, thread_id = thread_id)
    return verdict.rule_name if verdict is not None and verdict.action == "ask" else None
