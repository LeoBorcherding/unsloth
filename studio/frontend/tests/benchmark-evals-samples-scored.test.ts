// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const panel = readFileSync(
  new URL("../src/features/benchmark/components/benchmark-history-panel.tsx", import.meta.url),
  "utf8",
);
const api = readFileSync(
  new URL("../src/features/benchmark/api/benchmark-api.ts", import.meta.url),
  "utf8",
);

test("the run detail says whether its samples are scored right or wrong", () => {
  assert.match(api, /samples_scored\?: boolean;/);
});

test("a perplexity run shows no accuracy tile, ratio bar or per-sample verdict", () => {
  // Both the single-run view and each compare column read the flag.
  assert.equal(panel.match(/samples_scored !== false/g)?.length, 2);
  assert.equal(
    panel.match(/\{scored && \(\s*<div[^>]*>\s*<div[^>]*>\s*\{t\("benchmark\.history\.accuracy"\)\}/g)?.length,
    2,
  );
  assert.equal(panel.match(/\{scored && \(\s*<Progress/g)?.length, 2);
  assert.equal(panel.match(/<SampleRow key=\{s\.doc_id\} sample=\{s\} scored=\{scored\} \/>/g)?.length, 2);
  assert.match(panel, /\{!scored \? null : sample\.correct \? \(/);
});
