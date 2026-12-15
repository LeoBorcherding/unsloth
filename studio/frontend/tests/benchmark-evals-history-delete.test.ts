// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const panel = readFileSync(
  new URL("../src/features/benchmark/components/benchmark-history-panel.tsx", import.meta.url),
  "utf8",
);

test("delete drops only the runs the server deleted and reports the rest", () => {
  assert.doesNotMatch(panel, /deleteBenchmarkRun\([^)]*\);\s*(\S.*\s*)?\} catch \{/, "no swallowed delete errors");
  assert.doesNotMatch(panel, /setRuns\(\(prev\) => prev\.filter\(\(r\) => !selectedIds\.has\(r\.id\)\)\)/);
  assert.match(panel, /setRuns\(\(prev\) => prev\.filter\(\(r\) => !deleted\.has\(r\.id\)\)\)/);
  assert.match(panel, /toast\.error\(t\("benchmark\.history\.deleteError"\)/);
});

test("a deleted run leaves the selection, single delete included", () => {
  assert.match(panel, /for \(const id of deleted\) next\.delete\(id\);/);
  assert.match(panel, /const handleDelete = useCallback\(\s*\(runId: string\) => deleteRuns\(\[runId\]\)/);
});

test("a delete tells the scoreboard to refetch", () => {
  const board = readFileSync(
    new URL("../src/features/benchmark/components/eval-scoreboard.tsx", import.meta.url),
    "utf8",
  );
  assert.match(panel, /if \(deleted\.size > 0\) \{\s*useBenchmarkRuntimeStore\.getState\(\)\.historyChanged\(\);/);
  assert.match(board, /\}, \[running, historyRevision\]\);/);
});
