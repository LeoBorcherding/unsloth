# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Best-effort host-side file for one managed engine process launch."""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO, Iterator, TextIO

from loggers import get_logger
from utils.log_redaction import redact_log_text
from utils.debug_log_export import MAX_RECORD_BYTES, OVERSIZED_MARKER, UNREADABLE_MARKER
from utils.debug_log_sources import MANAGED_ENGINE_LOG_FAMILIES
from utils.log_retention import OPEN_LOGS, prune_log_dir


_LOG_LIMIT_BYTES = 16 * 1024 * 1024
_OUTPUT_TAIL_BYTES = 256 * 1024
# Masking takes about 0.2 s per MB, and callers hold locks: more than this goes to a thread.
_MASK_AT_ONCE_BYTES = 256 * 1024
_FOLLOW_SECONDS = 1.0
_CUT_LINE = "Managed engine log size limit reached: the middle was left out.\n"


class ManagedEngineLog:
    _output_start = 0
    # What output() returned last, once finished.
    _final: bytes | None = None

    def __init__(self, path: Path, stream: TextIO):
        self.path = str(path)
        self._stream = stream
        self._lock = threading.Lock()
        self._finishing = threading.Lock()
        self._bytes = 0

    @classmethod
    def open(cls, engine: str) -> ManagedEngineLog | None:
        from utils.paths import studio_root

        subdirectory, pattern = MANAGED_ENGINE_LOG_FAMILIES[engine]
        try:
            directory = studio_root() / subdirectory
            directory.mkdir(mode = 0o700, parents = True, exist_ok = True)
            prune_log_dir(directory, f"{engine}-*.tmp", keep = 1)  # left by a crash while masking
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
        """The stdout of a child that prints no user text: it writes here itself. Call follow() with it."""
        self._output_start = self._bytes
        # Closed by a failed write, such as on a full disk: the child must start all the same.
        return subprocess.DEVNULL if self._stream.closed else self._stream

    def output(self) -> bytes:
        """The end of what the child printed after hand_over."""
        if self._final is not None:
            return self._final
        try:
            with open(self.path, "rb") as file:
                file.seek(max(self._output_start, file.seek(0, os.SEEK_END) - _OUTPUT_TAIL_BYTES))
                return file.read()
        except OSError:
            return b""

    def follow(self, process: subprocess.Popen) -> None:
        """Keeps a running child's log within the limit, and finishes it if the owner does not."""

        def wait() -> None:
            while (code := process.poll()) is None:
                time.sleep(_FOLLOW_SECONDS)
                self._cut()
            self.finish(code)

        with suppress(RuntimeError):  # no new thread once Python is exiting
            threading.Thread(target = wait, name = "engine-log-follow", daemon = True).start()

    def _cut(self) -> None:
        with self._lock, suppress(OSError, ValueError):
            if os.path.getsize(self.path) <= _LOG_LIMIT_BYTES:
                return
            with open(self.path, "rb") as file:
                start = file.read(_LOG_LIMIT_BYTES // 2).rfind(b"\n") + 1
            # The child has this same open file, so it goes on writing from here too.
            os.lseek(self._stream.fileno(), start, os.SEEK_SET)
            os.ftruncate(self._stream.fileno(), start)
            self._stream.write(_CUT_LINE)

    def finish(self, returncode: int | None) -> None:
        """Masks and trims the log. None, a child still running, leaves that to follow()."""
        with self._finishing:
            if returncode is not None and self._final is None:
                self._final = self.output()
                self._finish(returncode)

    def _finish(self, returncode: int) -> None:
        last = f"Exited with code {returncode}."
        # A child that died in the middle of a line left it open.
        self.write_redacted(last if self._final[-1:] in (b"", b"\n") else f"\n{last}")
        OPEN_LOGS.add(self.path)  # not pruned while it is rewritten
        with self._lock, suppress(OSError):
            self._stream.close()
        with suppress(OSError, RuntimeError):  # no new thread once Python is exiting
            if os.path.getsize(self.path) > _MASK_AT_ONCE_BYTES:
                threading.Thread(target = self._mask, name = "engine-log-mask").start()
                return
        self._mask()

    def _mask(self) -> None:
        """Rewrites the log without credentials, and without its middle past the size limit."""
        copy = f"{self.path}.tmp"
        OPEN_LOGS.add(copy)
        try:
            with (
                open(self.path, "rb") as file,
                open(copy, "xb", opener = lambda path, flags: os.open(path, flags, 0o600)) as out,
            ):
                out.writelines(_masked(line) for line in _kept_lines(file))
            _replace(copy, self.path)
        except Exception as exc:  # noqa: BLE001 -- the old file stays, and the engine's owner goes on
            get_logger(__name__).warning(
                "Could not mask the managed engine log: %s", type(exc).__name__
            )
        finally:
            with suppress(OSError):  # already in place, unless something failed
                os.unlink(copy)
            OPEN_LOGS.difference_update((self.path, copy))


def _kept_lines(file: BinaryIO) -> Iterator[bytes]:
    size = file.seek(0, os.SEEK_END)
    file.seek(0)
    if size <= _LOG_LIMIT_BYTES:
        yield from file
        return
    # Room for the marker, so a second finish() leaves the file alone.
    half = (_LOG_LIMIT_BYTES - 200) // 2
    # Whole lines only: the rest of a cut line could be the rest of a credential.
    yield from io.BytesIO(file.read(half).rpartition(b"\n")[0])
    yield _CUT_LINE.encode()
    file.seek(-half, os.SEEK_END)
    yield from io.BytesIO(file.read().partition(b"\n")[2])


def _masked(line: bytes) -> bytes:
    """The export's rules, but a byte that is not UTF-8 costs only itself."""
    # A child that writes during a cut leaves a gap of zeros.
    line = line.strip(b"\r\n\x00")
    if len(line) > MAX_RECORD_BYTES:
        text = OVERSIZED_MARKER
    elif b"\x00" in line:
        text = UNREADABLE_MARKER
    else:
        try:
            text = redact_log_text(line.decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001 -- never the raw line, and never stop at it
            text = UNREADABLE_MARKER
    return text.encode("utf-8", "replace") + b"\n"


def _replace(source: str, target: str) -> None:
    # Someone reading the log on Windows briefly denies this.
    deadline = time.monotonic() + 1.0
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
