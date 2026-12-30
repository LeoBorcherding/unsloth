# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Made-up credentials an engine prints, and the check that its log shows none of them."""

import zipfile
from pathlib import Path

from utils import debug_log_export, debug_log_reader, debug_log_sources

_KEY = "Zq3vX9_madeUpKey" * 3
_SECRETS = {
    "download failed for hf_" + "EfGh" * 9: "EfGhEfGh",
    "Authorization: Bearer " + _KEY: _KEY,
    "GET https://leo:hunter2pass@example.com/x": "hunter2pass",
    "llama-server --api-key " + _KEY + " --port 1": _KEY,
}
LINES = [*_SECRETS, "the last line"]
# Python for a child process.
PRINT = f"print({chr(10).join(LINES)!r}, flush=True)\n"


def assert_none_shown(family: str) -> None:
    (source,) = [s for s in debug_log_sources.list_sources() if s.family == family]
    path = Path(source.realpath)
    with zipfile.ZipFile(debug_log_export.build_log_archive()) as archive:
        exported = [archive.read(n).decode() for n in archive.namelist() if n.startswith(family)]
    shown = {
        "disk": path.read_text(encoding = "utf-8"),
        "screen": "\n".join(debug_log_reader.read_tail(path).lines),
        "export": "\n".join(exported),
    }
    for where, text in shown.items():
        assert "the last line" in text and text.count("<redacted>") >= len(_SECRETS), where
        assert [line for line, secret in _SECRETS.items() if secret in text] == [], where
