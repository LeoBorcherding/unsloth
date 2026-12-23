# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On PYTHONPATH with unsloth uninstalled: every lookup of `unsloth` that finds nothing is written to
$ZOO_UNSLOTH_LOOKUPS with the zoo test file behind it. Child processes inherit both variables, so theirs count too."""

import os
import re
import sys
from importlib.machinery import ModuleSpec

_LOG = os.environ.get("ZOO_UNSLOTH_LOOKUPS")
_TEST_FILE = re.compile(r"(?:^|/)tests/((?:\w+/)*test_\w+\.py)")


class _Recorder:
    @staticmethod
    def find_spec(name, path = None, target = None):
        if name != "unsloth":
            return None
        frame, asker, test = sys._getframe(1), None, None
        while frame is not None:
            file = frame.f_code.co_filename.replace("\\", "/")
            if asker is None and "importlib" not in file and not file.startswith("<frozen"):
                asker = file
            test = test or _TEST_FILE.search(file)
            frame = frame.f_back
        # Every zoo test makes these two lookups. unsloth_zoo raises without unsloth, so its check is told yes; the
        # conftest ignores a failed import.
        if asker and asker.endswith("/unsloth_zoo/__init__.py"):
            return ModuleSpec(name, None)
        if asker and asker.endswith("/tests/conftest.py"):
            return None
        test = test or _TEST_FILE.search(os.environ.get("PYTEST_CURRENT_TEST", ""))
        with open(_LOG, "a", encoding = "utf-8") as log:
            log.write(f"{test.group(1) if test else '?'}\t{asker}\n")
        return None


if _LOG:
    # Last: it is asked only once every real finder has failed.
    sys.meta_path.append(_Recorder)
