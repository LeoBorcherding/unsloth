# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Mimir's stderr in a log of its own, without anything a person or a model wrote."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

from core.inference.managed_engine_log import ManagedEngineLog
from utils.log_redaction import REDACTED, redact_log_text

LOG_FAMILY = "mimir"
_MAX_LINE_BYTES = 16 * 1024
MAX_SETUP_BYTES = 256 * 1024
# Mimir's own messages, then the system loader's when a library is missing.
_KNOWN = re.compile(
    r"Error: |Plugin warning: |Session configuration warning: "
    r"|The server is still loading its model\."
    r"|missing field `[\w-]+`$"
    r"|fatal runtime error: |memory allocation of \d+ bytes failed"
    r"|thread '[^']*'(?: \(\d+\))? has overflowed its stack"
    r"|dyld\[\d+\]: |  Referenced from: |  Reason: "
    r"|.+: (?:error while loading shared libraries|symbol lookup error): "
    r"|.+: version `[\w.]+' not found \(required by "
)
_PANIC = re.compile(r"thread '[^']*'(?: \(\d+\))? panicked at .+:\d+:\d+:$")
_KEY_NAME = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD)$", re.IGNORECASE)
# Rust quotes the value it failed on, which can be part of a prompt, a file or a setting.
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*(?:"|$)|(?<=\bof )`.*|(?<=\bvariant )`[^`]*(?:`|$)')
# From the start of the first full path to the last slash: a folder's name can hold anything, and
# it names the user or their project. A quote mark in it has already hidden the rest of the path.
_FOLDERS = re.compile(
    r"(?<![\w.~/\\-])(?:~[\\/]|file:/|[A-Za-z]:[\\/]|\\\\|/(?![/\s]))(?:.*[\\/])?(?:[^:]*(?=<not shown>))?"
)

_failures: set[tuple] = set()
_failures_before: set[tuple] = set()


def keys_in(environment: Mapping[str, str]) -> list[str]:
    """The keys Mimir can read there. A short value is more likely an ordinary word."""
    return [
        value for name, value in environment.items() if len(value) >= 8 and _KEY_NAME.search(name)
    ]


def command(executable: str, *args: str) -> str:
    return " ".join(Path(part).name for part in (executable, "plugin", *args))


def _without_folders(line: str) -> str:
    home = [part for part in re.split(r"[\\/]+", os.path.expanduser("~")) if part]
    if home:
        # Matched as a whole, since a user name can hold anything.
        folder = r"[\\/]*" + r"[\\/]+".join(map(re.escape, home)) + r"(?![\w.-])"
        line = re.sub(folder, "~", line, flags = re.IGNORECASE)
    return _FOLDERS.sub("…/", line)


class CodingLog:
    def __init__(
        self,
        file: ManagedEngineLog | None,
        hidden: Iterable[str] = (),
    ):
        self._file = file
        # Longest first, since one key can be the start of another.
        self._hidden = sorted(filter(None, hidden), key = len, reverse = True)
        self._pending = b""
        self._oversized = False
        self._panicked = False
        self._left_out = 0

    @classmethod
    def open(
        cls,
        command: str,
        hidden: Iterable[str] = (),
    ) -> CodingLog:
        log = cls(ManagedEngineLog.open(LOG_FAMILY), hidden)
        log.write(command)
        return log

    def feed(self, data: bytes) -> None:
        *lines, rest = (self._pending + data).split(b"\n")
        for line in lines:
            self._line(line)
        # The rest of a cut line could be the rest of a credential, so a long one goes as a whole.
        self._oversized = self._oversized or len(rest) > _MAX_LINE_BYTES
        self._pending = b"" if self._oversized else rest

    def finish(self, last_line: str) -> None:
        if self._pending or self._oversized:
            self._line(self._pending)
        self._count_left_out()
        self.write(last_line)
        if self._file is not None:
            self._file.close()

    def _line(self, raw: bytes) -> None:
        oversized, self._oversized = self._oversized or len(raw) > _MAX_LINE_BYTES, False
        line = raw.decode("utf-8", "replace").rstrip()
        if not line:
            return
        # A panic's message can hold anything and nothing marks its end, so only places follow one.
        panic = _PANIC.match(line) is not None
        self._panicked = self._panicked or panic
        if oversized or not (panic or (_KNOWN.match(line) and not self._panicked)):
            self._left_out += 1
            return
        self._count_left_out()
        self.write(_QUOTED.sub("<not shown>", line))

    def _count_left_out(self) -> None:
        count, self._left_out = self._left_out, 0
        if count:
            self.write(f"({count} more line{'' if count == 1 else 's'} not shown)")

    def write(self, line: str) -> None:
        if self._file is None:
            return
        for text in self._hidden:
            line = line.replace(text, REDACTED)
        try:
            # Folders last: cutting one could leave half a key behind.
            line = _without_folders(redact_log_text(line))
        except Exception:  # noqa: BLE001 -- never the raw line, and never stop reading Mimir
            return
        self._file.write_redacted(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}")


async def keep_last_lines(stream: asyncio.StreamReader, kept: bytearray) -> None:
    """Read all of a setup step's stderr, but keep only its end: that's where the reason is."""
    while data := await stream.read(8192):
        kept += data
        if len(kept) > 2 * MAX_SETUP_BYTES:
            # Up to a whole line: the rest of a cut one could be the rest of a credential.
            del kept[: kept.find(b"\n", len(kept) - MAX_SETUP_BYTES) + 1 or -MAX_SETUP_BYTES]


def next_attempt() -> None:
    """A setup begins, or Mimir has started: only the failures since the last time count as repeats."""
    global _failures, _failures_before
    _failures_before, _failures = _failures, set()


def record_failure(
    command: str,
    output: bytes,
    last_line: str,
    hidden: Iterable[str] = (),
) -> None:
    """A step that failed before Code was running. Its page asks again and again, so a repeat is skipped."""
    failure = (command, output, last_line)
    if failure in _failures or failure in _failures_before:
        _failures.add(failure)
        return
    log = CodingLog.open(command, hidden)
    if log._file is not None:
        _failures.add(failure)
    log.feed(output)
    log.finish(last_line)
