# SPDX-License-Identifier: AGPL-3.0-only
"""What a terminal command does to its project, and which commands a project always allows."""

from __future__ import annotations

from collections.abc import Iterator
import fnmatch
import os
import re
import threading
from typing import Literal, NamedTuple, TypedDict

from core.inference.tools import _command_references_sensitive

Effect = Literal["read_only", "runs_tests", "writes", "deletes"]
_RANK: tuple[Effect, ...] = ("read_only", "runs_tests", "writes", "deletes")


class CommandPolicy(TypedDict):
    effect: Effect | None
    outside_project: bool | None
    always_allow: str | None


# The longest key that starts a command decides its effect and is its "Always allow" prefix.
_TABLE: dict[Effect, tuple[str, ...]] = {
    "read_only": (
        "cat",
        "ls",
        "head",
        "tail",
        "wc",
        "grep",
        "rg",
        "find",
        "pwd",
        "echo",
        "printf",
        "diff",
        "stat",
        "du",
        "which",
        "cd",
        "git status",
        "git diff",
        "git log",
        "git show",
        "git blame",
        "git ls-files",
        "git rev-parse",
    ),
    "runs_tests": (
        "pytest",
        "python -m pytest",
        "python3 -m pytest",
        "python -m unittest",
        "python3 -m unittest",
        "uv run pytest",
        "npm test",
        "npm run test",
        "pnpm test",
        "yarn test",
        "bun test",
        "cargo test",
        "go test",
        "make test",
    ),
    "writes": (
        "mkdir",
        "touch",
        "cp",
        "mv",
        "ln",
        "tee",
        "git add",
        "git commit",
        "git fetch",
        "git pull",
        "git merge",
        "git mv",
        "npm install",
        "npm ci",
        "pnpm install",
        "yarn install",
        "bun install",
        "pip install",
        "uv sync",
        "uv add",
        "cargo build",
        "go build",
    ),
    "deletes": (
        "rm",
        "rmdir",
        "unlink",
        "shred",
        "git clean",
        "git rm",
        "git reset --hard",
        "git checkout --",
        "git checkout .",
    ),
}
_EFFECTS = {
    tuple(prefix.split()): effect for effect, prefixes in _TABLE.items() for prefix in prefixes
}
_DELETERS = {key[0] for key, effect in _EFFECTS.items() if effect == "deletes" and len(key) == 1}
# Options that make a listed command write a file or run another program.
_UNSURE = {
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-fls",
    "--output",
    "--pre",
    "--upload-pack",
}
_FIND_RUNS = {"-exec", "-execdir", "-ok", "-okdir"}
# Options whose argument find matches names against, rather than a file it reads.
_FIND_PATTERNS = {
    "-name",
    "-iname",
    "-path",
    "-ipath",
    "-wholename",
    "-iwholename",
    "-regex",
    "-iregex",
    "-lname",
    "-ilname",
}
# Programs that run a program named in their arguments.
_RUNNERS = {"sudo", "doas", "env", "xargs", "nice", "nohup", "timeout", "exec", "watch"}
_SHELLS = {"sh", "bash", "zsh", "dash"}
_PROGRAMS = {key[0] for key in _EFFECTS} | _RUNNERS | _SHELLS
_KEYWORDS = {
    "if",
    "then",
    "elif",
    "else",
    "fi",
    "while",
    "until",
    "do",
    "done",
    "!",
    "{",
    "}",
    "time",
}
_REDIRECTIONS = ("&>>", "&>", "<<<", "<<", ">>", ">|", ">&", "<&", "<>", ">", "<")
_OPERATORS = (*_REDIRECTIONS, "&&", "||", ";;", "|&", ";", "&", "|", "(", ")", "\n")
_WORD_END = frozenset(" \t\n;&|()<>")
_NOT_SIMPLE = frozenset(";&|()$`<>{}\\#\n\r")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
_BRACE_EXPANSION = re.compile(r"\{[^}]*(,|\.\.)[^}]*\}")
_SHELL_COMMAND = re.compile(r"-[a-z]*c")
# `2>&1` and `1>&2` point one descriptor at another and write no file.
_FD_DUPLICATION = re.compile(r"(?<!\S)\d*[<>]&\d+(?!\S)")


class _Unreadable(Exception):
    pass


class _Part(NamedTuple):
    """One simple command. None stands for a word an expansion decides."""

    words: list[str | None]
    # Redirection targets and the values of leading VAR=value assignments.
    paths: list[str | None]
    # Those of the redirection targets that the command writes to.
    writes: list[str | None]
    assigns: bool


def _expansion(text: str, i: int, nested: list, quoted: bool) -> int:
    if text[i] == "`":
        end = i + 1
        while end < len(text) and text[end] != "`":
            end += 2 if text[end] == "\\" else 1
        if end >= len(text):
            raise _Unreadable
        nested.append(_scan(text[i + 1 : end], 0, nested, False)[0])
        return end + 1
    if text.startswith(("$(", "<(", ">("), i):
        tokens, end = _scan(text, i + 2, nested, True)
        nested.append(tokens)
        return end
    if text.startswith("${", i):
        end = text.find("}", i)
        if end < 0 or "$(" in text[i:end] or "`" in text[i:end]:
            raise _Unreadable
        return end + 1
    if text.startswith("$'", i) and not quoted:
        end = i + 2
        while end < len(text) and text[end] != "'":
            end += 2 if text[end] == "\\" else 1
        if end >= len(text):
            raise _Unreadable
        return end + 1
    return i + 1


def _word(text: str, i: int, nested: list) -> tuple[str | None, int]:
    start, chars, known = i, [], True
    while i < len(text) and (text[i] not in _WORD_END or text.startswith(("<(", ">("), i)):
        ch = text[i]
        if ch == "\\":
            if i + 1 == len(text):
                raise _Unreadable
            chars.append(text[i + 1] if text[i + 1] != "\n" else "")
            i += 2
        elif ch == "'":
            end = text.find("'", i + 1)
            if end < 0:
                raise _Unreadable
            chars.append(text[i + 1 : end])
            i = end + 1
        elif ch == '"':
            i += 1
            while True:
                if i >= len(text):
                    raise _Unreadable
                if text[i] == '"':
                    break
                if text[i] in "$`":
                    known = False
                    i = _expansion(text, i, nested, True)
                elif text[i] == "\\" and text[i + 1 : i + 2] in ("$", "`", '"', "\\", "\n"):
                    chars.append(text[i + 1] if text[i + 1] != "\n" else "")
                    i += 2
                else:
                    chars.append(text[i])
                    i += 1
            i += 1
        elif ch in "$`<>":
            known = False
            i = _expansion(text, i, nested, False)
        else:
            chars.append(ch)
            i += 1
    # `{a,b}` and `{1..3}` expand to several words, so the text names none of them.
    if _BRACE_EXPANSION.search(text, start, i):
        known = False
    return ("".join(chars) if known else None), i


def _scan(
    text: str, i: int, nested: list, closes: bool
) -> tuple[list[tuple[bool, str | None]], int]:
    """(is_operator, text) tokens up to the end, or past the `)` that closes a substitution."""
    tokens: list[tuple[bool, str | None]] = []
    depth = 0
    while True:
        while i < len(text) and text[i] in " \t":
            i += 1
        if i == len(text):
            if closes:
                raise _Unreadable
            return tokens, i
        if text[i] == "#":
            end = text.find("\n", i)
            i = end if end >= 0 else len(text)
            continue
        if text[i] == ")" and closes and not depth:
            return tokens, i + 1
        op = (
            None
            if text.startswith(("<(", ">("), i)
            else next((op for op in _OPERATORS if text.startswith(op, i)), None)
        )
        if op == "<<":
            raise _Unreadable
        if op:
            depth += (op == "(") - (op == ")")
            tokens.append((True, op))
            i += len(op)
            continue
        word, i = _word(text, i, nested)
        # The digits of `2>file` name a descriptor, not an argument.
        if not (word and word.isdigit() and text.startswith(("<", ">"), i)):
            tokens.append((False, word))


def _group(tokens: list[tuple[bool, str | None]]) -> list[_Part]:
    parts = []
    part = _Part([], [], [], False)
    stream = iter(tokens)
    for is_operator, value in stream:
        if not is_operator:
            if not part.words and value is not None and _ASSIGNMENT.match(value):
                part.paths.append(value.partition("=")[2])
                part = part._replace(assigns = True)
            else:
                part.words.append(value)
        elif value in _REDIRECTIONS:
            is_operator, target = next(stream, (True, None))
            if is_operator:
                raise _Unreadable
            if value in (">&", "<&") and target is not None and (target.isdigit() or target == "-"):
                continue
            if value != "<<<":
                part.paths.append(target)
                if ">" in value and target != "/dev/null":
                    part.writes.append(target)
        else:
            if part.words or part.paths:
                parts.append(part)
            part = _Part([], [], [], False)
    if part.words or part.paths:
        parts.append(part)
    return parts


def _parse(command: str) -> list[_Part] | None:
    nested: list = []
    try:
        tokens, _ = _scan(command, 0, nested, False)
        return [part for found in (tokens, *nested) for part in _group(found)]
    except _Unreadable:
        return None


def _key(words: list[str | None]) -> tuple[str, ...] | None:
    return next((key for n in (3, 2, 1) if (key := tuple(words[:n])) in _EFFECTS), None)


def _name(word: str | None) -> str | None:
    return word and word.rsplit("/", 1)[-1]


def _command(words: list[str | None]) -> list[str | None]:
    """The command these words run, past keywords such as `then` and runners such as `timeout`."""
    while words and words[0] in _KEYWORDS:
        words = words[1:]
    if words and _name(words[0]) in _RUNNERS:
        # The first word naming a known program is the one this runner runs.
        inner = next((i for i, word in enumerate(words[1:], 1) if _name(word) in _PROGRAMS), None)
        return words if inner is None else _command(words[inner:])
    return words


def _script(words: list[str | None]) -> str | None:
    """The script in `bash -c <script>` or `eval <script>`."""
    words = _command(words)
    program = _name(words[0]) if words else None
    if program == "eval" and None not in words:
        return " ".join(words[1:])
    if program in _SHELLS:
        for i, word in enumerate(words[1:-1], 1):
            if _SHELL_COMMAND.fullmatch(word or ""):
                return words[i + 1]
            # Past the options, `pipefail` in `-o pipefail` included, comes a script file.
            if not word or word[0] not in "-+" and words[i - 1][-1] not in "oO":
                break
    return None


def _with_scripts(parts: list[_Part]) -> Iterator[_Part]:
    """These commands, each followed by the ones in the script it runs. A program named by its path is one of the paths."""
    for part in parts:
        program = part.words[0] if part.words else None
        if program and "/" in program and not program.startswith(("/bin/", "/sbin/", "/usr/")):
            part = part._replace(paths = [*part.paths, program])
        script = _script(part.words)
        if script is None:
            yield part
            continue
        yield part._replace(words = [word for word in part.words if word != script])
        inner = _parse(script)
        # A script that can't be read is a word nobody knows.
        yield from [_Part(["", None], [], [], False)] if inner is None else _with_scripts(inner)


def _deletes(words: list[str | None]) -> bool:
    """Whether this command certainly deletes, whatever its unknown words turn out to be."""
    words = _command(words)
    program = _name(words[0]) if words else None
    if program in _DELETERS:
        return True
    if program == "find":
        return "-delete" in words or any(
            _deletes(words[i + 1 :]) for i, word in enumerate(words[:-1]) if word in _FIND_RUNS
        )
    script = _script(words)
    if script is not None:
        return any(_deletes(part.words) for part in _parse(script) or () if part.words)
    key = _key(words)
    return key is not None and _EFFECTS[key] == "deletes"


def _effect(part: _Part) -> Effect | None:
    words = part.words
    while words and words[0] in _KEYWORDS:
        words = words[1:]
    if words and _deletes(words):
        return "deletes"
    # A leading assignment such as LD_PRELOAD or GIT_EXTERNAL_DIFF can make any program do anything.
    if part.assigns or None in words or any(word.split("=", 1)[0] in _UNSURE for word in words):
        return None
    if not words:
        return "writes" if part.writes else "read_only"
    key = _key(words)
    if key is None:
        return None
    return max(_EFFECTS[key], "writes" if part.writes else "read_only", key = _RANK.index)


def _reads_credentials(part: _Part) -> bool:
    words = part.words
    find = _name(words[0]) == "find" if words else False
    named = [
        word for i, word in enumerate(words[1:], 1) if not (find and words[i - 1] in _FIND_PATTERNS)
    ]
    return any(map(_command_references_sensitive, filter(None, named + part.paths)))


def _escapes(path: str, cwd: str) -> bool:
    if path.startswith("~"):
        return True
    if path == "/dev/null":
        return False
    # A glob such as `.*` can match `..`.
    names = [
        ".." if name[:1] == "." and fnmatch.fnmatchcase("..", name) else name
        for name in path.split("/")
    ]
    resolved = os.path.normcase(os.path.normpath(os.path.join(cwd, "/".join(names))))
    root = os.path.normcase(cwd)
    return resolved != root and not resolved.startswith(root.rstrip(os.sep) + os.sep)


def _outside(parts: list[_Part], cwd: str) -> bool | None:
    unknown = False
    for part in _with_scripts(parts):
        if part.words[:1] == ["cd"] and (len(part.words) == 1 or "-" in part.words):
            return True
        for word in part.words[1:] + part.paths:
            if word is None:
                unknown = True
                continue
            # The value of `--opt=value` and of a short option written as `-o/tmp/x` is a path too.
            values = (
                word,
                word.partition("=")[2],
                word[2:] if word[:1] == "-" and word[1:2] != "-" else "",
            )
            if any(_escapes(value, cwd) for value in values):
                return True
    return None if unknown else False


def outside_paths(command: str, cwd: str) -> list[tuple[str, bool]]:
    """The paths outside the project that a command names, each with whether the command writes there."""
    found: dict[str, bool] = {}
    folder = cwd
    try:
        parts = list(_with_scripts(_parse(command) or []))
    except RecursionError:
        return []
    for part in parts:
        operands, writes = part.words[1:], part.writes + _targets(part.words)
        named = [
            word.partition("=")[2] or (word[2:] if "/" in word else "")
            if word and word[0] == "-"
            else word
            for word in operands
        ]
        for word in named + part.paths + writes:
            if not word:
                continue
            path = os.path.normpath(os.path.join(folder, os.path.expanduser(word)))
            if not (_escapes(path, cwd) or _escapes(os.path.realpath(path), os.path.realpath(cwd))):
                continue
            found[path] = found.get(path, False) or word in writes
        if _command(part.words)[:1] == ["cd"] and operands and operands[-1]:
            folder = os.path.join(folder, os.path.expanduser(operands[-1]))
    return list(found.items())


# These write every path they name, and the others only the last.
_MAKES = {"mv", "mkdir", "touch", "tee"}
_COPIES = {"cp", "ln", "install", "rsync"}
_TARGET_OPTION = re.compile(r"(?:-[A-Za-z]*?t|--target(?:-directory)?=?)(.*)")
_IN_PLACE = re.compile(r"-[A-Za-z]*i.*|--in-place.*")


def _targets(words: list[str | None]) -> list[str | None]:
    """The paths this command writes to, as far as its words tell."""
    words = _command(words)
    program, operands = _name(words[0]) if words else None, words[1:]
    named = [word for word in operands if not word or word[0] != "-"]
    into = [
        found[1] or after
        for word, after in zip(operands, [*operands[1:], None])
        if program in {"cp", "ln", "install", "mv"}
        and (found := _TARGET_OPTION.fullmatch(word or ""))
    ]
    if program in _MAKES or program == "install" and {"-d", "--directory"} & set(operands):
        return named + into
    if (
        program in _COPIES
        or program == "sed"
        and any(_IN_PLACE.fullmatch(w or "") for w in operands)
    ):
        return into or named[1:][-1:]
    return []


def classify(command: str, cwd: str) -> CommandPolicy:
    """Judge a shell command run from the project folder cwd. None means it cannot tell."""
    unknown: CommandPolicy = {"effect": None, "outside_project": None, "always_allow": None}
    try:
        parts = _parse(command)
        if not parts:
            return unknown
        effects = [_effect(part) for part in parts]
        outside = _outside(parts, os.path.normpath(cwd))
    except RecursionError:
        return unknown
    effect = (
        "deletes"
        if "deletes" in effects
        else None
        if None in effects
        else max(effects, key = _RANK.index)
    )
    # Reading a credential is never safe to run unasked, so it gets no safe tag.
    if (
        effect in ("read_only", "runs_tests")
        and outside is False
        and any(map(_reads_credentials, parts))
    ):
        effect = None
    first = parts[0]
    simple = (
        len(parts) == 1
        and not first.paths
        and not first.assigns
        and not _NOT_SIMPLE & set(_FD_DUPLICATION.sub(" ", command))
    )
    key = (
        _key(first.words)
        if simple and effect not in (None, "deletes") and outside is False
        else None
    )
    return {
        "effect": effect,
        "outside_project": outside,
        "always_allow": " ".join(key) if key else None,
    }


def reads_only_inside(command: str, cwd: str) -> bool:
    """Whether the command certainly only reads inside the project, so no mode that may skip asking asks about it."""
    policy = classify(command, cwd)
    return policy["effect"] == "read_only" and policy["outside_project"] is False


# Mimir runs PowerShell on Windows, where Studio's risk check only knows POSIX and cmd names.
_PS_COMMAND = re.compile(
    r"(?:^|[;|&({\n]|\$[\w:]+\s*=)\s*(?:[.&]\s+)?([a-z_%?][\w.\\:-]*)", re.IGNORECASE
)
_PS_RISKY_VERBS = set(
    "add clear copy disable dismount enable export import install invoke mount move new register "
    "remove rename reset restart set start stop suspend uninstall unregister update".split()
)
_PS_SAFE = set(
    "clear-host import-csv invoke-restmethod invoke-webrequest set-location set-strictmode start-sleep".split()
)
# These change files, which the agent may do inside the project without asking.
_PS_WRITES = set(
    "add-content copy-item export-csv move-item new-item out-file rename-item set-content tee-object "
    "ac copy cp cpi md mi mkdir move mv ni ren rni sc tee".split()
)
_PS_RISKY = set(
    "bitsadmin certutil clc cmd cscript del diskpart erase format format-volume icacls icm iex kill "
    "mshta net netsh powershell pwsh rd reg regsvr32 ri rm rmdir rundll32 runas saps sc.exe schtasks "
    "shutdown spps spsv start sudo takeown taskkill winget wmic wscript".split()
)
# A drive, a parent, the home folder, a registry or environment path, or a value only known when it runs.
_PS_ELSEWHERE = re.compile(r"(?:^|[\s'\"=,(])(?:[a-z]+:|[\\/~]|\.\.)|\$", re.IGNORECASE)
# A call through a string or variable and a .NET member hide what runs.
_PS_HIDDEN = re.compile(r"(?:^|[\s;|&({])[&.]\s*['\"$(]|::")


def powershell_is_risky(command: str) -> bool:
    """Whether PowerShell may delete, run something hidden, write outside the project or change the system."""
    if _PS_HIDDEN.search(command):
        return True
    for word in _PS_COMMAND.findall(command):
        name = word.lower().rsplit("\\", 1)[-1]
        if name in _PS_WRITES:
            if _PS_ELSEWHERE.search(command):
                return True
        elif name in _PS_RISKY or name.removesuffix(".exe") in _PS_RISKY:
            return True
        elif name not in _PS_SAFE and "-" in name and name.split("-", 1)[0] in _PS_RISKY_VERBS:
            return True
    return False


def allows(command: str, cwd: str, prefixes: list[str]) -> bool:
    """Whether a stored prefix covers this command, which is still one simple command that may be always allowed."""
    return classify(command, cwd)["always_allow"] in prefixes


_ALLOWLIST = "coding.command-allowlist"
_writing = threading.Lock()


def allowlists() -> dict[str, list[str]]:
    """Each resolved project folder's sorted always-allowed prefixes."""
    from storage.studio_db import get_app_setting
    return get_app_setting(_ALLOWLIST, {})


def set_allowed(project: str, prefix: str, allowed: bool) -> list[str]:
    from storage.studio_db import upsert_app_settings
    with _writing:
        stored = allowlists()
        prefixes = set(stored.pop(project, ()))
        if allowed:
            prefixes.add(prefix)
        else:
            prefixes.discard(prefix)
        if prefixes:
            stored[project] = sorted(prefixes)
        upsert_app_settings({_ALLOWLIST: stored}, read_back = False)
    return sorted(prefixes)
