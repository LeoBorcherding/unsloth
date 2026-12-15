// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  formatMetricWithUnit,
  metricGoodness,
} from "../src/features/benchmark/lib/compare-metrics.ts";

const read = (f: string) =>
  readFileSync(
    new URL(`../src/features/benchmark/components/${f}`, import.meta.url),
    "utf8",
  );

test("non-ratio metrics keep their own units", () => {
  assert.equal(
    formatMetricWithUnit({ name: "acc,none", score: 0.25 }),
    "25.0%",
  );
  assert.equal(
    formatMetricWithUnit({ name: "word_perplexity,none", score: 12.3 }),
    "12.3",
  );
  assert.equal(
    formatMetricWithUnit({ name: "bleu,none", score: 34.5 }),
    "34.5",
  );
  assert.equal(
    formatMetricWithUnit({ name: "bits_per_byte,none", score: 0.7123 }),
    "0.7123",
  );
});

test("lower-is-better metrics rank the smaller score best", () => {
  const best = (name: string, scores: number[]) =>
    scores.reduce((a, b) =>
      metricGoodness({ name, score: b }) > metricGoodness({ name, score: a })
        ? b
        : a,
    );
  assert.equal(best("word_perplexity,none", [12.3, 9.8]), 9.8);
  assert.equal(best("ter,none", [40, 30]), 30);
  assert.equal(best("acc,none", [0.2, 0.4]), 0.4);
});

test("history and graph run list use the shared unit-aware formatter", () => {
  const graph = read("benchmark-graph-dialog.tsx");
  assert.doesNotMatch(graph, /function formatMetricValue/);
  assert.match(graph, /formatMetricWithUnit\(metric\)/);
  const history = read("benchmark-history-panel.tsx");
  assert.doesNotMatch(history, /function formatMetricValue/);
  assert.doesNotMatch(history, /m\.score >= 0 && m\.score <= 1 \? "%"/);
  assert.doesNotMatch(history, /\(score \* 100\)\.toFixed/);
  // Detail view and Compare columns: every metric badge pairs the value with its own unit.
  assert.equal(
    (
      history.match(
        /\{formatMetricValue\(m\)\}\s*\{isRatioScore\(m\) \? "%" : ""\}/g,
      ) ?? []
    ).length,
    3,
  );
  assert.match(
    history,
    /\{formatMetricValue\(metric\)\}\s*\{isRatioScore\(metric\) && \(/,
  );
});

test("history and graph share the one isDisplayMetric", () => {
  for (const f of [
    "benchmark-history-panel.tsx",
    "benchmark-graph-dialog.tsx",
  ]) {
    const src = read(f);
    assert.doesNotMatch(src, /function isDisplayMetric/, f);
    assert.match(
      src,
      /import \{[^}]*\bisDisplayMetric\b[^}]*\} from "\.\.\/lib\/compare-metrics"/,
      f,
    );
  }
});
