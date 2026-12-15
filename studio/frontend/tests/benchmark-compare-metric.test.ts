// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (f: string) =>
  readFileSync(
    new URL(`../src/features/benchmark/components/${f}`, import.meta.url),
    "utf8",
  );

test("history cards and the graph run list lead with the run's own headline metric", () => {
  const history = read("benchmark-history-panel.tsx");
  assert.match(
    history,
    /run\.metrics\.find\(\(x\) => x\.name === run\.default_metric\)/,
  );
  assert.match(history, /const metric = getDefaultMetric\(run\);/);
  const graph = read("benchmark-graph-dialog.tsx");
  assert.match(
    graph,
    /run\.metrics\.find\(\(m\) => m\.name === run\.default_metric\)/,
  );
  assert.match(graph, /<RunScore metric=\{getDefaultMetric\(run\)\} \/>/);
});
