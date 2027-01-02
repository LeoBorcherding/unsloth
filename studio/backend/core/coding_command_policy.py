# SPDX-License-Identifier: AGPL-3.0-only
"""What a terminal command does to its project, and which commands a project always allows."""

from __future__ import annotations

import fnmatch
import glob
import os
import re
import shlex
import threading
from typing import Iterator, Literal, NamedTuple, TypedDict

from core.inference.tool_path_approval import _segment_path_operands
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
    # The subshells it runs in, outermost first. A `cd` holds only inside its own.
    shells: tuple = ()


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
                if text.startswith("$?", i):
                    chars.append("0")
                    i += 2
                elif text[i] in "$`":
                    known = False
                    i = _expansion(text, i, nested, True)
                elif text[i] == "\\" and text[i + 1 : i + 2] in ("$", "`", '"', "\\", "\n"):
                    chars.append(text[i + 1] if text[i + 1] != "\n" else "")
                    i += 2
                else:
                    chars.append(text[i])
                    i += 1
            i += 1
        elif text.startswith("$?", i):
            chars.append("0")
            i += 2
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


def _heredoc(text: str, i: int, nested: list, end: str, tabs: bool, expands: bool) -> int:
    """Skip the text a `<<` gives a command, which runs only the substitutions in it."""
    start = i
    while i < len(text):
        line = text[i : (text.find("\n", i) + 1) or len(text)]
        after = i + len(line)
        if (line.lstrip("\t") if tabs else line).removesuffix("\n") == end:
            break
        i = after
    else:
        raise _Unreadable
    while expands and start < i:
        if text[start] in "$`":
            start = _expansion(text, start, nested, True)
        else:
            start += 2 if text[start] == "\\" else 1
    return after


def _scan(
    text: str, i: int, nested: list, closes: bool
) -> tuple[list[tuple[bool, str | None]], int]:
    """(is_operator, text) tokens up to the end, or past the `)` that closes a substitution."""
    tokens: list[tuple[bool, str | None]] = []
    heredocs: list[tuple[str, bool, bool]] = []
    depth = 0
    while True:
        while i < len(text) and text[i] in " \t":
            i += 1
        if i == len(text):
            if closes or heredocs:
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
        if op:
            depth += (op == "(") - (op == ")")
            tokens.append((True, op))
            i += len(op)
            if op == "\n":
                for heredoc in heredocs:
                    i = _heredoc(text, i, nested, *heredoc)
                heredocs = []
            elif op == "<<":
                tabs = text.startswith("-", i)
                start = i + tabs
                while text[start : start + 1] in (" ", "\t"):
                    start += 1
                end, i = _word(text, start, nested)
                if not end:
                    raise _Unreadable
                tokens.append((False, end))
                heredocs.append((end, tabs, end == text[start:i]))
            continue
        word, i = _word(text, i, nested)
        # The digits of `2>file` name a descriptor, not an argument.
        if not (word and word.isdigit() and text.startswith(("<", ">"), i)):
            tokens.append((False, word))


def _group(tokens: list[tuple[bool, str | None]], heredocs: bool) -> list[_Part]:
    parts, shells, opened = [], (), 0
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
            if is_operator or (value == "<<" and not heredocs):
                raise _Unreadable
            if value in (">&", "<&") and target is not None and (target.isdigit() or target == "-"):
                continue
            if value not in ("<<", "<<<"):
                part.paths.append(target)
                if ">" in value and target != "/dev/null":
                    part.writes.append(target)
        else:
            if part.words or part.paths:
                parts.append(part)
            if value == "(":
                opened += 1
                shells = (*shells, opened)
            elif value == ")":
                shells = shells[:-1]
            part = _Part([], [], [], False, shells)
    if part.words or part.paths:
        parts.append(part)
    return parts


def _parse(command: str, heredocs: bool = False) -> list[_Part] | None:
    nested: list = []
    try:
        tokens, _ = _scan(command, 0, nested, False)
        return [
            part._replace(shells = (f"$({n}", *part.shells)) if n else part
            for n, found in enumerate((tokens, *nested))
            for part in _group(found, heredocs)
        ]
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
        return next(
            (
                script
                for option, script in zip(words[1:], words[2:])
                if _SHELL_COMMAND.fullmatch(option or "")
            ),
            None,
        )
    return None


def _with_scripts(parts: list[_Part]) -> Iterator[_Part]:
    """These commands, each followed by the ones in the script it runs."""
    for n, part in enumerate(parts):
        script = _script(part.words)
        if script is None:
            yield part
            continue
        yield part._replace(words = [word for word in part.words if word != script])
        inner = _parse(script)
        # A script that can't be read is a word nobody knows.
        if inner is None:
            yield _Part(["", None], [], [], False)
            continue
        # `eval` runs in this shell, and `bash -c` in one of its own.
        own = part.shells if _name(_command(part.words)[0]) == "eval" else (*part.shells, f"-c{n}")
        for run in _with_scripts(inner):
            yield run._replace(shells = (*own, *run.shells))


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


_MAX_NAMES = 2000


def _escapes(
    path: str,
    cwd: str,
    root: str | None = None,
) -> bool | None:
    """Whether a path leads out of the project. None means it cannot tell."""
    root = root or cwd
    if path.startswith("~"):
        return True
    if path == "/dev/null":
        return False
    # A glob such as `.*` can match `..`.
    path = "/".join(
        ".." if name[:1] == "." and fnmatch.fnmatchcase("..", name) else name
        for name in path.split("/")
    )
    if not _within(os.path.normpath(os.path.join(cwd, path)), root):
        return True
    # Also where it really leads: a link inside the project can point anywhere.
    places = _matches(path, cwd)
    if places is None:
        return None
    try:
        return not all(_within(os.path.realpath(place), os.path.realpath(root)) for place in places)
    except ValueError:
        # A null character.
        return True


def _matches(
    path: str,
    cwd: str,
    hidden: bool = True,
) -> list[str] | None:
    """The paths a pattern may name, or None if finding them means reading too many folder entries."""
    drive, rest = os.path.splitdrive(path)
    places, left = [drive + os.sep if rest[:1] == "/" else cwd], _MAX_NAMES
    for name in rest.split("/"):
        if "**" in name:
            # zsh also looks in every folder below.
            return None
        # The pattern itself stays, for a program that is given it as text.
        found = [os.path.join(place, name) for place in places]
        if glob.has_magic(name):
            for place in places:
                try:
                    entries = os.listdir(place)
                except (OSError, ValueError):
                    continue
                left -= 1 + len(entries)
                if left < 0:
                    return None
                # On Windows this ignores case, as PowerShell does.
                matching = fnmatch.filter(entries, name.replace("[^", "[!"))
                found += [
                    os.path.join(place, entry)
                    for entry in matching
                    if hidden or name[:1] == "." or entry[:1] != "."
                ]
        places = found
    return places


def _within(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _with_folders(parts: list[_Part], cwd: str) -> Iterator[tuple[_Part, list[str]]]:
    """Each command with every folder it may start in, since a `cd` can fail or sit in a subshell."""
    folders = [cwd]
    for part in parts:
        yield part, folders
        if part.words[:1] == ["cd"]:
            targets = [word for word in part.words[1:] if word and word[:1] != "-"]
            folders = folders + [os.path.join(old, new) for old in folders for new in targets]


# These reach files the command doesn't name: links found in a folder can lead anywhere, and so can a list of files.
_OPENS_UNNAMED = {
    "cp": re.compile(r"-\w*[RrLH]|--((?i:r)|der)"),
    "diff": re.compile(r"-\w*r|--rec"),
    "du": re.compile(r"-\w*L|--(der|fil)"),
    "file": re.compile(r"-\w*f|--f"),
    "find": re.compile(r"-\w*L|-follow|-files0"),
    "grep": re.compile(r"-\w*[RS]|--der"),
    # Its programs can load files and print the environment, which holds secrets.
    "jq": re.compile(r"-\w*f|--fr|.*((?<![.\w\"])(import|include|env)\b|\$ENV)", re.DOTALL),
    "ls": re.compile(r"-\w*L|--der|--(?i:fol)"),
    "md5sum": re.compile(r"-\w*c|--c"),
    "rg": re.compile(r"-\w*L|--follow|--in0?(=|$)|--hostname-bin"),
    "sha256sum": re.compile(r"-\w*c|--c"),
    "shasum": re.compile(r"-\w*c|--c"),
    "sort": re.compile("--(fil|co)"),
    "tree": re.compile(r"-\w*l"),
    "wc": re.compile("--f"),
}


def _opens_unnamed(words: list[str | None]) -> bool:
    opens = _OPENS_UNNAMED.get(_name(words[0])) if words else None
    return bool(opens) and any(map(opens.match, filter(None, words[1:])))


def _values(word: str) -> tuple[str, ...]:
    # The value of `--opt=value` and of a short option written as `-o/tmp/x` is a path too.
    short = word[2:] if word[:1] == "-" and word[1:2] != "-" else ""
    return word, word.partition("=")[2], short


def _outside(parts: list[_Part], cwd: str) -> bool | None:
    parts = list(_with_scripts(parts))
    unknown = any(_opens_unnamed(part.words) for part in parts)
    for part, folders in _with_folders(parts, cwd):
        if part.words[:1] == ["cd"] and (len(part.words) == 1 or "-" in part.words):
            return True
        if len(folders) > 16:
            return None
        for word in part.words[1:] + part.paths:
            if word is None:
                unknown = True
                continue
            found = {_escapes(value, folder, cwd) for value in _values(word) for folder in folders}
            if True in found:
                return True
            unknown |= None in found
    return None if unknown else False


# An option that carries its value: `--data=/x`, `-t../x`, `-I/x`.
_VALUED = re.compile(r"(-[^=]*=|-\w*?(?=(?:\.\.|~)(?:/|$))|-\w(?=.*/))(.*)", re.DOTALL)


def _written(words: list[str | None]) -> set[str]:
    """The absolute paths among these words that the command writes to, by the rules Chat uses."""
    # What `$()` still holds here is quoted text, and no path of this command.
    words = _command([word if word and not re.search(r"[$`]", word) else "_" for word in words])
    if words and _name(words[0]) == "ln":
        # Chat counts a link's source as written, since the link can write there. Here it stays read-only.
        words = ["cp", *words[1:]]
    operands = _segment_path_operands(words, False, lambda: False)
    return {path for path, written in operands if written}


def outside_paths(command: str, cwd: str) -> tuple[list[tuple[str, bool]], bool]:
    """The paths outside the project that a command names, each with whether the command writes there.

    Also whether any of them depends on the folder the command starts in, which this takes to be cwd.
    """
    found: dict[str, bool] = {}
    folders, relative = {(): ""}, False
    try:
        parts = list(_with_scripts(_parse(command) or []))
    except RecursionError:
        return [], False
    for part in parts:
        inside = (part.shells[:n] for n in range(len(part.shells), -1, -1))
        folder = next(folders[shells] for shells in inside if shells in folders)
        words, named, program = [], [], part.words[:1]
        for word in part.words + part.paths:
            option, value = "", word
            if word and word[0] == "-":
                valued = _VALUED.fullmatch(word)
                option, value = valued.groups() if valued else (word, "")
            named_from = os.path.join(folder, os.path.expanduser(value or ""))
            path = os.path.normpath(os.path.join(cwd, named_from))
            if words or not program:
                outside = bool(value) and _escapes(path, cwd)
            else:
                # Not by where a link leads: a virtual environment's python is one.
                outside = "/" in (value or "") and not _within(path, cwd)
            if outside:
                named.append(path)
                relative = relative or not os.path.isabs(named_from)
            words.append(option + path if outside else word)
        written = _written(words[: len(part.words)])
        written |= {
            path for path, word in zip(words[len(part.words) :], part.paths) if word in part.writes
        }
        for path in named:
            found[path] = found.get(path, False) or path in written
        operands = part.words[1:]
        if _command(part.words)[:1] == ["cd"] and operands and operands[-1]:
            folders[part.shells] = os.path.join(folder, os.path.expanduser(operands[-1]))
    return list(found.items()), relative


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


# Without a sandbox, a command runs unasked only when all of it is in _TABLE or below and names project paths.
_HARMLESS = set(
    "basename cmp cut date dirname exit false file jq md5sum nl realpath seq sha256sum shasum sleep sort "
    "test tr tree true uname uniq whoami [".split()
)
# These run the project's own code, as its tests and Git hooks do. No check can tell what that code does.
_PROJECT_RUNS = {
    tuple(prefix.split())
    for prefix in (
        "npm run,npm start,pnpm run,pnpm build,yarn run,yarn build,bun run,make,cargo run,cargo check,"
        "cargo clippy,cargo fmt,go vet,go fmt,ruff,mypy,pyright,black,isort,flake8,tsc,eslint,prettier,"
        "git branch,git switch,git checkout,git stash,git init,git describe,git remote -v,node --test"
    ).split(",")
}
_SHOWS_VERSION = {prefix[0] for prefix in _PROJECT_RUNS} | set(
    "bash clang cmake deno docker dotnet g++ gcc gh java javac jest php pip pip3 pytest ruby rustc uv zsh".split()
)
_PROJECT_ARGUMENT = re.compile(r"[\w@%+=:,./-]+")
_RUN_PREFIXES = {("uv", "run"), ("poetry", "run"), ("pipenv", "run")}
_PROJECT_PROGRAM = re.compile(r"(?:\./)?(?:\.?venv/(?:bin|scripts)|node_modules/\.bin)/([\w.-]+)")
# Packages come from the internet and can run their own code while they install.
_INSTALLS = {
    key
    for key, effect in _EFFECTS.items()
    if effect == "writes" and key[0] in ("bun", "npm", "pip", "pnpm", "uv", "yarn")
}
# Options that make a build or test run start another program.
_STARTS_ANOTHER = re.compile(
    r"cargo --config.*|\S+ --?(exec|toolexec|vettool|script-shell)(=.*)?", re.DOTALL
)
_PYTHON = re.compile(r"python(\d(\.\d+)?)?|py")
_SED_PRINT = re.compile(r"(\d+|\$)(,(\d+|\$))?p")


def _runs_project(part: _Part) -> bool:
    """Whether this runs the project's tests or tools."""
    program, *rest = part.words
    if _PYTHON.fullmatch(program):
        # Any other run can load a project file, whose name may even be that of a built-in module.
        return rest[:2] in (["-m", "pytest"], ["-m", "unittest"])
    return _effect(part) == "runs_tests" or (
        any(tuple(part.words[:n]) in _PROJECT_RUNS for n in (1, 2, 3))
        and all(map(_PROJECT_ARGUMENT.fullmatch, part.words))
    )


def _is_known(part: _Part) -> bool:
    if part.assigns or None in part.words or _key(part.words) in _INSTALLS:
        return False
    if any(_STARTS_ANOTHER.fullmatch(f"{part.words[0]} {word}") for word in part.words[1:]):
        return False
    if _effect(part) in ("read_only", "runs_tests", "writes"):
        return True
    program, *rest = part.words
    # The project decides what these start, whatever the name, so only its tests and tools run unasked.
    # A venv's python is itself a link out of the project, and could do no more than a conftest.py can.
    if found := _PROJECT_PROGRAM.fullmatch(program):
        return _runs_project(part._replace(words = [found[1], *rest]))
    if (program, *rest[:1]) in _RUN_PREFIXES and len(rest) > 1:
        return _runs_project(part._replace(words = rest[1:]))
    if program == "sed":
        options = [word for word in rest if word[:1] == "-"]
        return options == ["-n"] == rest[:1] and bool(_SED_PRINT.fullmatch("".join(rest[1:2])))
    if program in _HARMLESS:
        return True
    if rest == ["--version"] and (program in _SHOWS_VERSION or _PYTHON.fullmatch(program)):
        return True
    return _runs_project(part)


def known_inside(command: str, cwd: str, powershell: bool) -> str | None:
    """The command as POSIX for Studio's risk check, or None unless every part is known and stays in the project."""
    try:
        parts = _parse_powershell(command, cwd) if powershell else _parse(command)
        if (
            not parts
            or _outside(parts, os.path.normpath(cwd)) is not False
            or any(map(_reads_credentials, parts))
            or not all(map(_is_known, parts))
        ):
            return None
    except (OSError, RecursionError):
        return None
    return " ; ".join(shlex.join(part.words) for part in parts) if powershell else command


# Any program may write in the `.git` folder, except Git and these, which only read what they name.
_READERS = (
    {key[0] for key, effect in _EFFECTS.items() if effect == "read_only" and len(key) == 1}
    | (_HARMLESS - {"sort", "tree", "uniq"})
    | {"[[", "case", "export", "for"}
)
_NAMES_GIT_FOLDER = re.compile(r"(?<!\w)\.git(?![\w-])", re.IGNORECASE)
# Also when an option or the `w` command of `sed` is glued to it.
_LEADS_TO_GIT = re.compile(r"(?:(?<!\w)|^-\w*|(?:^|[/\d;{])[a-z]?w)\.git(?![\w-])", re.IGNORECASE)
_SED_WRITES = re.compile(r"^-[a-zA-Z]*[iI]|^--i|[wW](\s|\S*\.git)")
_EXCLUDED = re.compile(r"--exclude(-dir)?(=|\s+)\S+")
_ADDRESS = re.compile(r"[a-z][\w+.-]*://", re.IGNORECASE)
_COPY_FLAGS = re.compile(r"-[bfHiLnpTuvx]+")


def _in_git_folder(path: str, folder: str, root: str) -> bool:
    # A shell's `*` leaves out hidden names.
    places = _matches(path, folder, hidden = False) or [os.path.join(folder, path)]
    return any(
        ".git" in os.path.relpath(place, root).casefold().split(os.sep)
        for found in places
        # A link or a Windows short name can lead there too.
        for place in (os.path.normpath(found), os.path.realpath(found))
    )


def _only_reads(words: list[str | None]) -> bool:
    if words[0] == "sed":
        return not any(word and _SED_WRITES.search(word) for word in words[1:])
    return (
        words[0] in _READERS
        and not _deletes(words)
        and not any(word and word.split("=", 1)[0] in _UNSURE for word in words)
    )


def _may_change(words: list[str | None]) -> list[str]:
    """The words that may name something this command writes."""
    program, *rest = words
    named = [
        word
        for before, word in zip(words, rest)
        if word
        and ("--" in words or before not in ("--exclude", "--exclude-dir"))
        and not _EXCLUDED.fullmatch(word)
        and not _ADDRESS.match(word)
    ]
    # Copying a file out of the folder is common, and only the last word of a plain `cp` is written.
    # With `-P`, `-R` or `-a` the copy can be a link back into the folder.
    if program == "cp" and all(word[0] != "-" or _COPY_FLAGS.fullmatch(word) for word in named):
        named = [word for word in named if word[0] != "-"][-1:]
    return named


def writes_git_folder(command: str, cwd: str, powershell: bool) -> bool:
    """Whether the command itself may write in a `.git` folder, which a review of the changes doesn't show."""
    try:
        parts = _parse_powershell(command, cwd) if powershell else _parse(command, heredocs = True)
        names_it = bool(_NAMES_GIT_FOLDER.search(_EXCLUDED.sub("", command)))
        if parts is None:
            return names_it
        for part, folders in _with_folders(parts, cwd):
            words = part.words
            while words and words[0] in _KEYWORDS:
                words = words[1:]
            named = list(part.writes)
            # Git keeps its own files in order.
            if words and words[0] != "git" and not _only_reads(words):
                if any(_in_git_folder(".", folder, cwd) for folder in folders):
                    return True
                if None in words:
                    named.append(None)
                # In PowerShell the value of `-Path:x` is only there.
                named += _may_change(words) + (part.paths if powershell else [])
            if (None in named and names_it) or any(
                _LEADS_TO_GIT.search(word) or _in_git_folder(value, folder, cwd)
                for word in filter(None, named)
                for value in filter(None, _values(word))
                for folder in folders
            ):
                return True
    except (OSError, RecursionError, ValueError):
        # The other checks judge a path that can't be read.
        pass
    return False


# The PowerShell commands that may run unasked, by the name _TABLE has for what each does.
_PS_COMMANDS = {
    name: known
    for known, names in {
        "ls": "get-childitem gci ls dir get-item gi resolve-path rvpa test-path",
        "cat": "get-content gc cat type get-filehash",
        "grep": "select-string sls",
        "cd": "set-location cd chdir sl push-location pushd",
        # None of these opens a path it is given.
        "echo": "write-output write-host echo write out-string out-null out-host get-location gl pwd "
        "pop-location popd select-object select sort-object sort measure-object measure group-object "
        "group where-object where ? format-table ft format-list fl compare-object compare diff "
        "convertfrom-json convertto-json get-command gcm get-date split-path start-sleep sleep "
        "clear-host exit",
        "cp": "copy-item copy cp cpi",
        "mv": "move-item move mv mi rename-item ren rni",
        "touch": "new-item ni mkdir md set-content sc add-content ac out-file tee-object tee export-csv",
    }.items()
    for name in names.split()
}
_PS_OPERATOR = re.compile(r"\r?\n|;|&&|\|\|?|[\d*]?>&\d|[\d*]?>>?")
# An escape, a .NET member, and the typographic quotes and dashes PowerShell reads as plain ones.
_PS_UNREADABLE = re.compile("[`\x00\u2013-\u2015\u2018-\u201e]|--%|::|\r(?!\n)")
_PS_VARIABLE = re.compile(
    r"\$(?:(?:null|true|false|lastexitcode)\b|\?)(?![\w:.\[(])", re.IGNORECASE
)
_PS_EXPANDS = re.compile(r"\$[\w({:?^$]")
_PS_WORD_END = " \t\r\n;|>"
# A drive, the registry, the environment, a share or the home folder. Programs know only the one-letter drives.
_PS_ELSEWHERE = re.compile(r"[^/]*:(?!\s)|[/~]")
_PS_PROGRAM_ELSEWHERE = re.compile(r"[a-z]:|[/~]", re.IGNORECASE)
_PS_SWITCH = re.compile(r"/[a-z]", re.IGNORECASE)
# cmd.exe reads these again in the arguments of an npm.cmd.
_BATCH_SYNTAX = re.compile('[&|<>^%"]')
# Windows installs these as .cmd files. Any other .cmd is a script this knows nothing about.
_CMD_PROGRAMS = {"npm", "pnpm", "yarn", "tsc", "eslint", "prettier"}
_NOT_BATCH = {"git", "python", "py", "cargo", "go", "rg", "grep"}


def _ps_tokens(text: str) -> list[tuple[str, str]]:
    """("op" | "word" | "quoted", text) for PowerShell whose words are all literal."""
    if _PS_UNREADABLE.search(text):
        raise _Unreadable
    tokens, i = [], 0
    while i < len(text):
        if text[i] in " \t,":
            i += 1
            continue
        if found := _PS_OPERATOR.match(text, i):
            tokens.append(("op", found[0]))
            i = found.end()
            continue
        if text[i] in "#@":
            raise _Unreadable
        kind, chars = "quoted" if text[i] in "'\"" else "word", []
        while i < len(text) and text[i] not in _PS_WORD_END:
            ch = text[i]
            if ch in "'\"":
                end = text.find(ch, i + 1)
                inside = text[i + 1 : end]
                if end < 0 or ch == '"' and _PS_EXPANDS.search(_PS_VARIABLE.sub("", inside)):
                    raise _Unreadable
                i = end + 1
                chars.append(inside)
                if text[i : i + 1] == ch:
                    # A doubled quote stands for one, and its second half opens the rest.
                    chars.append(ch)
                elif kind == "quoted":
                    if text[i : i + 1] not in _PS_WORD_END + ",":
                        raise _Unreadable
                    break
            elif found := _PS_VARIABLE.match(text, i):
                chars.append(found[0])
                i = found.end()
            elif ch in "$&(){}<" or not ch.isprintable() or ch.isspace():
                raise _Unreadable
            else:
                chars.append(ch)
                i += 1
        tokens.append((kind, "".join(chars)))
    return tokens


def _ps_path(word: str, root: str) -> str:
    """The word with `/` between names, relative if it starts with the project folder."""
    path, root = word.replace("\\", "/"), root.replace("\\", "/").rstrip("/")
    inside = (path + "/").casefold().startswith(root.casefold() + "/")
    return "." + path[len(root) :] if inside else path


def _parse_powershell(command: str, cwd: str) -> list[_Part] | None:
    """The commands of simple PowerShell, named as in _TABLE. None if anything in it is hidden or leads elsewhere."""
    try:
        stream = iter(_ps_tokens(command))
    except _Unreadable:
        return None
    parts: list[_Part] = []
    part, cmdlet, piped, listed = _Part([], [], [], False), False, False, False
    for kind, text in stream:
        if kind == "op" and ">" not in text:
            if part.words or part.paths:
                parts.append(part)
            piped = text == "|"
            listed = piped and (listed or part.words[:1] == ["ls"])
            part = _Part([], [], [], False)
        elif kind == "op" and "&" in text:
            continue
        elif kind == "op":
            kind, target = next(stream, ("op", ""))
            target = _ps_path(target, cwd)
            if kind == "op" or _PS_ELSEWHERE.match(target):
                return None
            if target.lower() != "$null":
                part.paths.append(target)
                part.writes.append(target)
        elif not part.words:
            name = _ps_path(text, cwd).lower()
            # A value on its own is printed.
            value = kind == "quoted" or _PS_VARIABLE.fullmatch(text)
            cmdlet = bool(value) or name in _PS_COMMANDS
            plain = name.removesuffix(".exe")
            if name.removesuffix(".cmd") in _CMD_PROGRAMS:
                plain = name.removesuffix(".cmd")
            known = "echo" if value else _PS_COMMANDS.get(name, plain)
            # What is piped to these names the paths they open, and a listed one can be a link that leads elsewhere.
            if cmdlet and (
                piped and known in ("ls", "cat", "cd", "cp", "mv") or listed and known == "grep"
            ):
                return None
            part.words.append(known)
        elif part.words != ["echo"] or not cmdlet:
            for word in [text] if kind == "quoted" else text.split(","):
                path = _ps_path(word, cwd)
                # cmd's `dir /s /b`: PowerShell only says that it finds no such folder, unless the drive has one.
                if part.words[0] in ("ls", "tree") and _PS_SWITCH.fullmatch(path):
                    if os.path.lexists(os.path.join(cwd, path)):
                        return None
                    continue
                value = re.split("[:=]", path, maxsplit = 1)[-1] if path[:1] == "-" else path
                if (_PS_ELSEWHERE if cmdlet else _PS_PROGRAM_ELSEWHERE).match(value):
                    return None
                if not cmdlet and part.words[0] not in _NOT_BATCH and _BATCH_SYNTAX.search(path):
                    return None
                # A cmdlet's options are whole words, unlike the letters of `-rf`.
                part.words.append("-" + path if cmdlet and path[:1] == "-" else path)
                if value != path:
                    part.paths.append(value)
    if part.words or part.paths:
        parts.append(part)
    return parts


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
