// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import type { BenchmarkRunSummary } from "../src/features/benchmark/api/benchmark-api.ts";
import {
  formatMetricWithUnit,
  formatStderr,
  isRatioScore,
  metricGoodness,
} from "../src/features/benchmark/lib/metric-units.ts";
import { latestScores, metricValue } from "../src/features/benchmark/lib/score-bars.ts";

const bpb = { name: "bits_per_byte,none", score: 0.7, stderr: "0.01" };
const acc = { name: "acc_norm,none", score: 0.5429, stderr: "0.0102" };

test("only accuracy-like 0-1 scores read as percent", () => {
  assert.equal(isRatioScore(acc), true);
  assert.equal(isRatioScore(bpb), false);
  assert.equal(isRatioScore({ name: "exact_match,strict-match", score: 0.4 }), true);
  assert.equal(isRatioScore({ name: "word_perplexity,none", score: 0.9 }), false);
  assert.equal(formatMetricWithUnit(acc), "54.3%");
  assert.equal(formatMetricWithUnit(bpb), "0.7000");
  assert.equal(formatStderr(acc), "1.0");
  assert.equal(formatStderr(bpb), "0.01");
});

test("lower-is-better metrics rank the right way round", () => {
  const ranked = [12.3, 9.8, 15].map((score) => ({ name: "word_perplexity,none", score }));
  ranked.sort((a, b) => metricGoodness(b) - metricGoodness(a));
  assert.deepEqual(ranked.map((m) => m.score), [9.8, 12.3, 15]);
  const ter = [{ name: "ter,none", score: 40 }, { name: "ter,none", score: 30 }];
  ter.sort((a, b) => metricGoodness(b) - metricGoodness(a));
  assert.equal(ter[0].score, 30);
});

function run(id: string, metric: { name: string; score: number; stderr: string }): BenchmarkRunSummary {
  return {
    id,
    task: "wikitext",
    model: "unsloth/m-GGUF:Q4_K_M",
    metrics: [metric],
    default_metric: metric.name,
    n_samples: 62,
    num_fewshot: 0,
    created_at: "2026-12-16T00:00:00Z",
    output_path: "",
  } as BenchmarkRunSummary;
}

test("a bits_per_byte run is neither a percent bar nor on the 0-100 scoreboard", () => {
  assert.deepEqual(metricValue(run("a", bpb), bpb.name), { value: 0.7, stderr: 0.01, ratio: false });
  assert.equal(latestScores([run("a", bpb)], 8).groups.length, 0);
  assert.equal(latestScores([run("b", acc)], 8).groups.length, 1);
});

test("the history panel and chart dialog take units from the shared rule", () => {
  for (const file of ["benchmark-history-panel.tsx", "benchmark-graph-dialog.tsx"]) {
    const src = readFileSync(
      new URL(`../src/features/benchmark/components/${file}`, import.meta.url),
      "utf8",
    );
    assert.match(src, /from "\.\.\/lib\/metric-units"/);
    assert.doesNotMatch(src, /m\.score >= 0 && m\.score <= 1/);
  }
});
