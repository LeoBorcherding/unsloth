# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from pathlib import Path
from typing import Optional

DEFAULT_KEEP = 20
# Logs still being written. An idle server's log is the oldest, but it is not finished.
OPEN_LOGS: set[str] = set()


def prune_log_dir(
    log_dir: Path,
    pattern: str,
    keep: int = DEFAULT_KEEP,
    protect: Optional[Path] = None,
) -> None:
    """Protected log counts toward keep; open it before pruning."""
    if keep < 0:
        return

    protected = None
    if protect is not None:
        try:
            protected = Path(protect).resolve()
        except OSError:
            protected = Path(protect)

    entries = []
    kept = 0
    try:
        candidates = list(log_dir.glob(pattern))
    except OSError:
        return
    for path in candidates:
        try:
            stat = path.stat()
            if not path.is_file():
                continue
            if str(path) in OPEN_LOGS or (protected is not None and path.resolve() == protected):
                kept += 1
                continue
        except OSError:
            continue
        entries.append((stat.st_mtime, path))

    # Protected files occupy `keep` slots. With no slot left, every other file is deleted.
    room = keep - kept
    entries.sort(key = lambda item: item[0])
    if room > 0:
        entries = entries[:-room]
    for _mtime, old in entries:
        try:
            old.unlink(missing_ok = True)
        except OSError:
            pass
