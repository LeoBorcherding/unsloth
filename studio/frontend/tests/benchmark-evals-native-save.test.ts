// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (p: string) =>
  readFileSync(
    new URL(`../src/features/benchmark/${p}`, import.meta.url),
    "utf8",
  );

// A detached <a download> does nothing in Unsloth Desktop; downloadFile goes through the native save.
test("Export JSON and Download chart save through downloadFile", () => {
  for (const file of [
    "api/benchmark-api.ts",
    "components/benchmark-graph-dialog.tsx",
  ]) {
    const src = read(file);
    assert.match(
      src,
      /import \{[^}]*\bdownloadFile\b[^}]*\} from "@\/lib\/native-files"/,
      file,
    );
    assert.doesNotMatch(src, /\.download = /, file);
    assert.doesNotMatch(src, /document\.createElement\("a"\)/, file);
  }
  assert.match(
    read("api/benchmark-api.ts"),
    /await downloadFile\(blob, "benchmark-export\.json"/,
  );
  assert.match(
    read("components/benchmark-graph-dialog.tsx"),
    /await downloadFile\(preview\.blob, "benchmark-chart\.png"/,
  );
});

test("a cancelled native save is not reported as an export failure", () => {
  const panel = read("components/benchmark-history-panel.tsx");
  assert.match(panel, /if \(isDownloadCancelled\(err\)\) return;/);
});
