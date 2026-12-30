# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""stable-diffusion.cpp's own output: a file of its own, and warnings and errors in Studio's log at once."""

from __future__ import annotations

import re
import time
from typing import Any, Iterable, Optional

from loggers import get_logger
from utils.log_redaction import redact_log_text

from .managed_engine_log import ManagedEngineLog

logger = get_logger(__name__)

LOG_FAMILY = "stable-diffusion.cpp"
_LEVEL = re.compile(r"\[(E|ERROR|W|WARN|I|INFO|D|DEBUG|V|VERBOSE) *\] ")
_ORIGIN_AT_START = re.compile(r"\[\w+ *\] \S+:\d+ +- ")
_ORIGIN_AT_END = re.compile(r" --- \S+:\d+$")
_PRIVATE = re.compile(r"parse '|split prompt|json parse failed|to metadata:|prompt\"?\s*[:=]", re.I)
_FATAL = re.compile(
    r"GGML_ASSERT|terminate called|what\(\):|\b(?:error|failed|out of memory)\b", re.I
)
# Lines without a level that never belong to a message, so never hold a prompt.
_STANDALONE = re.compile(r"\s*\|[=> ]*\| *\d+/\d+ - |\S+:\d+: GGML_ASSERT\(|ggml_\w+: ")
_MAX_WARNINGS = 200


class EngineLog:
    """One per engine process; ``feed`` takes its output line by line."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._texts: tuple[str, ...] = ()
        self._warned: set[str] = set()
        self._open: Optional[str] = None
        self._origin_first = False
        self._file: Optional[ManagedEngineLog] = None

    def open_file(self, command: Iterable[str]) -> None:
        """Call once the process runs, with the command already redacted."""
        self._file = ManagedEngineLog.open(LOG_FAMILY, rolls = True)
        self._write(f"{self._name}: {' '.join(command)}")

    def close_file(self, last_line: str) -> None:
        self._write(last_line)
        if self._file is not None:
            self._file.close()

    def _write(self, line: str) -> None:
        if self._file is None:
            return
        try:
            line = redact_log_text(line)
        except Exception:  # noqa: BLE001 -- never the raw line, and never stop the engine's reader
            return
        self._file.write_redacted(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}")

    def hide(self, texts: Iterable[Any]) -> None:
        lines = (
            line.strip() for text in texts if isinstance(text, str) for line in text.split("\n")
        )
        self._texts = tuple(line for line in lines if len(line) > 3)

    def feed(self, line: str) -> None:
        level = self._level_of(line)
        if level is None or _PRIVATE.search(line) or any(text in line for text in self._texts):
            return
        # The engine prints the prompt at debug level, in more shapes than the checks above know.
        if level != "debug":
            self._write(line)
        if level in ("info", "debug"):
            logger.debug("[%s] %s", self._name, line)
        elif line not in self._warned and len(self._warned) < _MAX_WARNINGS:
            self._warned.add(line)
            (logger.error if level == "error" else logger.warning)("[%s] %s", self._name, line)

    def _level_of(self, line: str) -> Optional[str]:
        """None for a further line of a message: those can hold the prompt."""
        head = _LEVEL.match(line)
        ends = _ORIGIN_AT_END.search(line) is not None
        if head is None:
            standalone = _STANDALONE.match(line) is not None
            if not standalone and (self._open is not None or self._origin_first):
                level = self._open
                if ends:
                    self._open = None
                return level or None
            return "warning" if _FATAL.search(line) else "info"
        self._origin_first = _ORIGIN_AT_START.match(line) is not None
        level = {"E": "error", "W": "warning", "I": "info"}.get(head[1][0], "debug")
        self._open = None
        if not ends and not self._origin_first:
            private = level in ("info", "debug") or _PRIVATE.search(line)
            self._open = "" if private else level
        return level
