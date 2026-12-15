// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as metrics from "../src/features/benchmark/lib/compare-metrics.ts";

const panel = readFileSync(
  new URL("../src/features/benchmark/components/benchmark-history-panel.tsx", import.meta.url),
  "utf8",
);

test("a lower-is-better metric ranks below a better (smaller) score", () => {
  const { metricGoodness } = metrics as Record<string, (m: { name: string; score: number }) => number>;
  assert.equal(typeof metricGoodness, "function");
  const ppl = (score: number) => ({ name: "word_perplexity,none", score });
  assert.ok(metricGoodness(ppl(9.8)) > metricGoodness(ppl(12.3)));
  const acc = (score: number) => ({ name: "acc,none", score });
  assert.ok(metricGoodness(acc(0.4)) > metricGoodness(acc(0.2)));
});

test("only higher-is-better ratios get a good/fair/poor tone", () => {
  const { metricTone } = metrics as Record<string, (m: { name: string; score: number }) => string | null>;
  assert.equal(typeof metricTone, "function");
  assert.equal(metricTone({ name: "acc,none", score: 0.8 }), "good");
  assert.equal(metricTone({ name: "acc,none", score: 0.6 }), "fair");
  assert.equal(metricTone({ name: "acc,none", score: 0.2 }), "poor");
  assert.equal(metricTone({ name: "word_perplexity,none", score: 12.3 }), null);
  assert.equal(metricTone({ name: "bits_per_byte,none", score: 0.71 }), null);
  assert.equal(metricTone({ name: "bleu,none", score: 34.5 }), null);
});

test("the run card headline, sort and colour use the unit-aware helpers", () => {
  assert.doesNotMatch(panel, /\(score \* 100\)\.toFixed\(1\)/);
  assert.doesNotMatch(panel, /function getDefaultScore/);
  assert.match(panel, /metricGoodness\(/);
  assert.match(panel, /scoreColor\(metricTone\(/);
  assert.doesNotMatch(panel, /scoreColor\(m\.score\)/);
});
