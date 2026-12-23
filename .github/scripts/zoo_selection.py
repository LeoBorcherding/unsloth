# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which unsloth_zoo tests a change to this repo has to run (Core, consolidated-tests-ci.yml).

    zoo_selection.py scope < changed-files     none | selected | full
    zoo_selection.py select TESTS_DIR          the zoo test files that use this checkout, one per line
    zoo_selection.py failed JUNIT_XML          the test files with a failure in a junit_family=xunit1 report
    zoo_selection.py check LOOKUPS WITHOUT_XML WITH_XML
                                               the daily check, see below

`selected` is every zoo test file that names the unsloth package in an import or a lookup, plus REACHES: files that
get to it through unsloth_zoo or only pass with the patches `import unsloth` applies. The scheduled run runs the rest
with unsloth uninstalled (zoo_without_unsloth/), so a new zoo test that belongs in REACHES fails `check` there."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# What the test environment is built from, and the modules that patch transformers / trl / peft / torch as the zoo
# conftest imports unsloth, before any zoo test: every zoo test runs on top of these.
FULL = (
    "pyproject.toml",
    ".github/actions/core-cpu-setup/",
    ".github/scripts/pytest_file_shard.py",
    ".github/scripts/zoo_selection.py",
    ".github/scripts/zoo_without_unsloth/",
    ".github/workflows/consolidated-tests-ci.yml",
    "studio/backend/requirements/studio.txt",
    "unsloth/__init__.py",
    "unsloth/_gpu_init.py",
    "unsloth/import_fixes.py",
)
# The rest of what a zoo test can load from this checkout.
SELECTED = (
    "unsloth/",
    "studio/backend/vendor/laya/",
    "tests/conftest.py",
    "tests/_zoo_aggressive_cuda_spoof.py",
)

REACHES: dict[str, str] = {}

_NAMES_UNSLOTH = re.compile(
    r"\b(?:from|import)\s+unsloth(?![\w-])"
    r"|\b(?:find_spec|importorskip|import_module|__import__)\(\s*f?[\"']unsloth(?![\w-])"
)


def _under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path.startswith(root) if root.endswith("/") else path == root for root in roots)


def scope(changed: list[str]) -> str:
    if not changed or any(_under(path, FULL) for path in changed):
        return "full"
    return "selected" if any(_under(path, SELECTED) for path in changed) else "none"


def _files(tests: Path) -> dict[str, Path]:
    return {p.relative_to(tests).as_posix(): p for p in sorted(tests.rglob("test_*.py"))}


def select(tests: Path) -> list[str]:
    return [
        name
        for name, path in _files(tests).items()
        if name in REACHES or _NAMES_UNSLOTH.search(path.read_text(encoding = "utf-8"))
    ]


def _outcomes(junit: str) -> dict[tuple[str, str], bool]:
    """(file, test) -> failed. A file that cannot be collected has no test name of its own."""
    return {
        (case.get("file") or case.get("name", ""), f"{case.get('classname')}::{case.get('name')}"): any(
            child.tag in ("failure", "error") for child in case
        )
        for case in ET.parse(junit).iter("testcase")
    }


def failed(junit: str) -> list[str]:
    return sorted({file for (file, _), bad in _outcomes(junit).items() if bad})


def check(lookups: str, without: str, with_unsloth: str) -> list[str]:
    """Files outside the selection that looked unsloth up, or that fail without it and pass with it."""
    looked = {line.split("\t")[0] for line in Path(lookups).read_text(encoding = "utf-8").splitlines()}
    problems = [f"{name} looks up unsloth" for name in sorted(looked)]
    passes = {file for file, _ in _outcomes(with_unsloth)} - set(failed(with_unsloth))
    problems += [f"{file} passes only with unsloth installed" for file in failed(without) if file in passes]
    return problems


def main(argv: list[str]) -> int:
    command, args = argv[0] if argv else "", argv[1:]
    if command == "scope" and not args:
        print(scope([line.strip() for line in sys.stdin if line.strip()]))
    elif command == "select" and len(args) == 1:
        tests = Path(args[0])
        chosen = select(tests)
        if not chosen:
            print(f"no zoo test under {tests} uses unsloth: wrong directory?", file = sys.stderr)
            return 1
        for name in sorted(set(REACHES) - set(_files(tests))):
            print(f"::warning::zoo_selection.py lists {name}, gone from unsloth_zoo", file = sys.stderr)
        print("\n".join(f"{args[0].rstrip('/')}/{name}" for name in chosen))
    elif command == "failed" and len(args) == 1:
        print("\n".join(failed(args[0])))
    elif command == "check" and len(args) == 3:
        problems = check(*args)
        for problem in problems:
            print(f"::error::{problem}: add it to REACHES in .github/scripts/zoo_selection.py")
        return bool(problems)
    else:
        print(__doc__, file = sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
