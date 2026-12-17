// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Same two patterns as the backend chart (core/benchmark/parse.py), so the PNG and the page agree.
const RATIO_NAME_RE = /acc|exact|match|strict|flexible|f1|score|(^|[^a-z])em([^a-z]|$)/i;
const LOWER_IS_BETTER_RE = /perplexity|bits_per_byte|loss|(^|[^a-z])ter([^a-z]|$)/i;

type Metric = { name: string; score: number };

/** A 0-1 score with an accuracy-like name, shown as a percent; bits_per_byte 0.7 is not 70%. */
export function isRatioScore(m: Metric): boolean {
  return (
    RATIO_NAME_RE.test(m.name) && !isLowerBetter(m.name) && m.score >= 0 && m.score <= 1
  );
}

export function isLowerBetter(name: string): boolean {
  return LOWER_IS_BETTER_RE.test(name);
}

/** Bigger is always better, so perplexity-style metrics sort the right way round. */
export function metricGoodness(m: Metric): number {
  return isLowerBetter(m.name) ? -m.score : m.score;
}

/** The number alone; a ratio is scaled to percent and the caller adds the "%". */
export function formatMetricValue(m: Metric): string {
  if (isRatioScore(m)) return (m.score * 100).toFixed(1);
  if (Number.isInteger(m.score)) return String(m.score);
  return m.score.toFixed(Math.abs(m.score) < 1 ? 4 : 1);
}

export function formatMetricWithUnit(m: Metric): string {
  return `${formatMetricValue(m)}${isRatioScore(m) ? "%" : ""}`;
}

/** In the score's own units: points on a percent, else 4 significant digits. */
export function formatStderr(m: Metric & { stderr?: string | null }): string | null {
  const err = m.stderr != null ? Number.parseFloat(m.stderr) : Number.NaN;
  if (!Number.isFinite(err)) return null;
  return isRatioScore(m) ? (err * 100).toFixed(1) : String(Number(err.toPrecision(4)));
}

const NON_METRIC = new Set([
  "sample_len",
  "num_samples",
  "n_samples",
  "effective_samples",
  "alias",
  "name",
  "bootstrap_iters",
]);

export function isDisplayMetric(m: { name: string }): boolean {
  const lower = m.name.toLowerCase().trim();
  return !NON_METRIC.has(lower) && !lower.startsWith("sample_len");
}
