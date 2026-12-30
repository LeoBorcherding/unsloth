# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Best-effort host-side file for one managed engine process launch."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import TextIO

from loggers import get_logger
from utils.debug_log_sources import MANAGED_ENGINE_LOG_FAMILIES
from utils.log_retention import OPEN_LOGS, prune_log_dir


_LOG_LIMIT_BYTES = 16 * 1024 * 1024
_OUTPUT_TAIL_BYTES = 256 * 1024


class ManagedEngineLog:
    _output_start = 0

    def __init__(self, path: Path, stream: TextIO):
        self.path = str(path)
        self._stream = stream
        self._lock = threading.Lock()
        self._bytes = 0

    @classmethod
    def open(cls, engine: str) -> ManagedEngineLog | None:
        from utils.paths import studio_root

        subdirectory, pattern = MANAGED_ENGINE_LOG_FAMILIES[engine]
        try:
            directory = studio_root() / subdirectory
            directory.mkdir(mode = 0o700, parents = True, exist_ok = True)
            stream = tempfile.NamedTemporaryFile(
                mode = "w",
                encoding = "utf-8",
                newline = "\n",
                buffering = 1,
                prefix = f"{engine}-{time.time_ns()}-",
                suffix = ".log",
                dir = directory,
                delete = False,
            )
        except (OSError, ValueError, RuntimeError):
            get_logger(__name__).warning("Could not open the managed %s log", engine)
            return None

        path = Path(stream.name)
        OPEN_LOGS.add(str(path))
        log = cls(path, stream)
        if not log.write_redacted("Starting managed engine."):
            try:
                path.unlink(missing_ok = True)
            except OSError:
                pass
            return None
        prune_log_dir(directory, pattern, protect = path)
        return log

    def write_redacted(self, line: str) -> bool:
        """The caller supplies sanitized output. Internal lifecycle messages contain no user data."""
        with self._lock:
            if self._stream.closed or self._bytes >= _LOG_LIMIT_BYTES:
                return False
            try:
                line = line.rstrip("\r\n") + "\n"
                size = len(line.encode("utf-8"))
                if self._bytes + size + 64 > _LOG_LIMIT_BYTES:
                    self._stream.write("Managed engine log size limit reached.\n")
                    self._bytes = _LOG_LIMIT_BYTES
                else:
                    self._stream.write(line)
                    self._bytes += size
                return True
            except (OSError, ValueError):
                self._close()
                get_logger(__name__).warning("Could not write the managed engine log")
                return False

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        OPEN_LOGS.discard(self.path)
        try:
            self._stream.close()
        except OSError:
            pass

    def hand_over(self) -> TextIO | int:
        """The stdout of a child that prints no user text: it writes here itself, so finish() trims it."""
        self._output_start = self._bytes
        # Closed by a failed write, such as on a full disk: the child must start all the same.
        return subprocess.DEVNULL if self._stream.closed else self._stream

    def output(self) -> bytes:
        """The end of what the child printed after hand_over."""
        try:
            with open(self.path, "rb") as file:
                file.seek(max(self._output_start, file.seek(0, os.SEEK_END) - _OUTPUT_TAIL_BYTES))
                return file.read()
        except OSError:
            return b""

    def finish(self, returncode: int | None) -> None:
        last = "Still running." if returncode is None else f"Exited with code {returncode}."
        # A child that died in the middle of a line left it open.
        self.write_redacted(last if self.output()[-1:] in (b"", b"\n") else f"\n{last}")
        self.close()
        if returncode is not None:
            self._trim()

    def _trim(self) -> None:
        """Cuts the middle out of a log past the size limit."""
        # Room for the marker, so a second finish() leaves the file alone.
        half = (_LOG_LIMIT_BYTES - 200) // 2
        try:
            with open(self.path, "r+b") as file:
                if file.seek(0, os.SEEK_END) <= _LOG_LIMIT_BYTES:
                    return
                file.seek(-half, os.SEEK_END)
                end = file.read()
                file.seek(0)
                # Whole lines only: a cut inside a character makes the export call the line unreadable.
                file.seek(file.read(half).rfind(b"\n") + 1)
                file.write(b"Managed engine log size limit reached: the middle was left out.\n")
                file.write(end.partition(b"\n")[2])
                file.truncate()
        except OSError:
            get_logger(__name__).warning("Could not trim the managed engine log")
