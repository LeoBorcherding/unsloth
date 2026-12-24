#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only

"""Build studio.tool-rules and stage its package (manifest and plugin.wasm)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--output", type = Path, required = True)
    parser.add_argument("--target-dir", type = Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repo = source.parent.parent
    target = (args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR", repo / "target/studio-tool-rules-build"))).resolve()
    subprocess.run([
        "cargo", "rustc", "--locked", "--release", "--target", "wasm32-wasip2", "--lib", "--crate-type", "cdylib",
        "--manifest-path", str(source / "Cargo.toml"), "--target-dir", str(target),
    ], cwd = repo, check = True, timeout = 900)
    output = args.output.resolve()
    output.mkdir(parents = True, exist_ok = True)
    shutil.copyfile(source / "mimir-plugin.toml", output / "mimir-plugin.toml")
    shutil.copyfile(target / "wasm32-wasip2/release/studio_tool_rules.wasm", output / "plugin.wasm")
    print(output)


if __name__ == "__main__":
    main()
