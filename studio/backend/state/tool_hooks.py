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
import logging
import re
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional
from urllib.parse import unquote

try:
    import regex as _engine
except ImportError:
    _engine = None

logger = logging.getLogger(__name__)

TOOL_HOOKS_SETTING_KEY = "tool_hooks"
EVENTS = ("pre_tool_use",)
ACTIONS = ("allow", "ask", "deny")
SCOPES = ("global", "model", "project", "skill")
MAX_RULES = 200
MAX_TEXT = 1000
# A pattern that backtracks past this counts as matched for ask and deny, and unmatched for allow.
MATCH_TIMEOUT_S = 0.25
_RANK = {"allow": 0, "ask": 1, "deny": 2}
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
    scope: str
    scope_value: str


_lock = threading.Lock()
_write_lock = threading.RLock()
_cache: Optional[tuple[_Rule, ...]] = None
# Whether this request can show an approval card; None when no route said, so confirm_tool_calls decides.
_card_channel: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "tool_hooks_card_channel", default = None
)


@dataclass(frozen = True)
class _CardlessRun:
    model: Optional[str]
    session_id: Optional[str]
    thread_id: Optional[str]


_cardless_run: contextvars.ContextVar[Optional[_CardlessRun]] = contextvars.ContextVar(
    "tool_hooks_cardless_run", default = None
)


@contextmanager
def cardless_run(
    *, model: Optional[str], session_id: Optional[str], thread_id: Optional[str]
) -> Iterator[None]:
    """For a run that calls ``execute_tool`` with no approval step, such as Deep Research."""
    token = _cardless_run.set(_CardlessRun(model, session_id, thread_id))
    try:
        yield
    finally:
        _cardless_run.reset(token)


def set_card_channel(available: bool) -> None:
    _card_channel.set(bool(available))


# Skills loaded in this request (read_skill or an @mention); a "skill" rule applies only after its load.
_loaded_skills: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "tool_hooks_loaded_skills", default = None
)
# read_skill calls in the submitted history: unverified, so they widen ask and block, never allow.
_history_skills: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "tool_hooks_history_skills", default = frozenset()
)


def begin_skills(messages: Any) -> None:
    """Once per chat request: the skills earlier turns read, and none loaded yet in this one."""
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
    if required and not value:
        raise ValueError(f"Rule {number}: {label} is required.")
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
    from storage.studio_db import get_app_settings
    from utils.account_context import OWNER, run_as

    stored = run_as(OWNER, get_app_settings, [TOOL_HOOKS_SETTING_KEY])
    if TOOL_HOOKS_SETTING_KEY not in stored:
        return []
    value = stored[TOOL_HOOKS_SETTING_KEY]
    if not isinstance(value, list):
        # Corrupt JSON reads back as None: refuse rather than run with no rules.
        raise ValueError("The stored tool rules could not be read.")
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
    with _write_lock, _lock:
        run_as(OWNER, upsert_app_settings, {TOOL_HOOKS_SETTING_KEY: rules})
        _cache = _compile(rules)
    return rules


_RULE_KEY = ("tool", "field", "pattern", "action", "scope", "scope_value")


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
        if not rule["enabled"] or rule["event"] != "pre_tool_use":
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
                scope = rule["scope"],
                scope_value = rule["scope_value"],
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
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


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
    except Exception:  # noqa: BLE001 - whatever the reason, the server is not known
        logger.warning("tool_hooks.server_unreadable tool=%s", name, exc_info = True)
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


def _run(rule: _Rule, method: str, text: str) -> Any:
    """``search``, ``match`` or ``fullmatch``; a timeout matches for ask and deny, never for allow."""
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
    rule = _Rule("", "", ("terminal",), "", _compile_pattern(pattern), "allow", "global", "")
    return _allows_command(rule, {"command": command})


def _arguments_match(rule: _Rule, name: str, arguments: Any) -> bool:
    allow = rule.action == "allow" and rule.pattern is not None
    if allow and name.lower() == "terminal" and rule.field in ("", "command"):
        return _allows_command(rule, arguments)
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        subject = arguments[rule.field]
    else:
        # Without the names of the arguments themselves.
        subject = list(arguments.values()) if isinstance(arguments, dict) else arguments
    if rule.pattern is None:
        return True
    if allow:
        # Every value, or an extra argument could carry the match for one the pattern never saw.
        # Whole values: `print\(\d+\)` must not allow `print(1); import os`.
        texts = list(_strings(subject))
        return bool(texts) and all(_run(rule, "fullmatch", t.strip()) is not None for t in texts)
    return any(
        _pattern_matches(rule, reading)
        for text in _strings(subject)
        for reading in _readings(text, rule.pattern.pattern)
    )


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
    if rule.scope == "skill":
        skill = rule.scope_value.strip().lower()
        if skill in (_loaded_skills.get() or ()):
            return True
        return rule.action != "allow" and skill in _history_skills.get()
    if rule.scope == "model":
        return bool(model) and _model_matches(rule.scope_value, str(model))
    # A project's chats share session_id "project-<id>"; a lone chat's session is its thread.
    wanted = {rule.scope_value, f"project-{rule.scope_value}"}
    return bool(wanted & {session_id or "", thread_id or ""} - {""})


def chat_model(thread_id: Optional[str]) -> Optional[str]:
    """The model a saved chat last ran, by the id the tool loops match rules on."""
    if not thread_id:
        return None
    from storage.studio_db import get_chat_thread

    model = str((get_chat_thread(thread_id) or {}).get("modelId") or "")
    if model.startswith("external::"):
        model = unquote(model.split("::", 2)[-1])
    return model or None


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
    if not isinstance(name, str) or not name:
        return None
    rules = _active_rules()
    if rules is None:
        return HookVerdict("deny", "", UNREADABLE_RULE_NAME)
    if not rules:
        return None
    by_server = functools.cache(lambda: _named_after_server(name))
    best: Optional[_Rule] = None
    for rule in rules:
        if rule.action == "ask" and name in SELF_ASKING_TOOLS:
            continue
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
    if verdict is None or verdict.action == "allow":
        return None
    if verdict.action == "deny":
        return denied_message(verdict)
    from core.inference.llama_keepwarm import is_unattended

    cards = _card_channel.get()
    if is_unattended() or not (confirm_tool_calls if cards is None else cards):
        return UNANSWERABLE_MESSAGE.format(name = verdict.rule_name)
    return None


def denied_message(verdict: HookVerdict) -> str:
    if verdict.rule_name == UNREADABLE_RULE_NAME and not verdict.rule_id:
        return "Studio could not read the tool rules, so nothing ran. Try again."
    return DENIED_MESSAGE.format(name = verdict.rule_name)


def execution_refusal(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    """``execute_tool``'s last check. The tool loops settle ask before they get here; a cardless run cannot."""
    run = _cardless_run.get()
    verdict = evaluate(
        name,
        arguments,
        model = model or (run.model if run else None),
        session_id = session_id or (run.session_id if run else None),
        thread_id = thread_id or (run.thread_id if run else None),
    )
    if verdict is None or verdict.action == "allow":
        return None
    if verdict.action == "deny":
        return denied_message(verdict)
    return UNANSWERABLE_MESSAGE.format(name = verdict.rule_name) if run else None


def may_gate(name: str) -> bool:
    """Before the arguments are known: whether an ask or deny rule could stop a call to ``name``."""
    if not isinstance(name, str) or not name:
        return False
    rules = _active_rules()
    # Runs on every piece of a streamed call, so it takes the server as not known instead of reading its name.
    return rules is None or any(
        rule.action != "allow" and _tool_matches(rule, name, lambda: None) for rule in rules
    )


def held_without_card(
    name: str, *, model: Optional[str], session_id: Optional[str], thread_id: Optional[str]
) -> bool:
    """``may_gate`` in one chat, for calls Unsloth cannot stop: automatic document search, provider-run tools."""
    rules = _active_rules()
    by_server = functools.cache(lambda: _named_after_server(name))
    return rules is None or any(
        rule.action != "allow"
        and _tool_matches(rule, name, by_server)
        and _scope_matches(rule, model, session_id, thread_id)
        for rule in rules
    )


def restricts_chat(
    *, model: Optional[str], session_id: Optional[str], thread_id: Optional[str]
) -> bool:
    """Whether any ask or deny rule applies in this chat, for a caller that would run its tools elsewhere."""
    rules = _active_rules()
    return rules is None or any(
        rule.action != "allow" and _scope_matches(rule, model, session_id, thread_id)
        for rule in rules
    )


def asking_rule(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    verdict = evaluate(name, arguments, model = model, session_id = session_id, thread_id = thread_id)
    return verdict.rule_name if verdict is not None and verdict.action == "ask" else None
