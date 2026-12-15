// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { BenchmarkRunSummary } from "../api/benchmark-api";
import { isLowerBetter, isRatioScore } from "./compare-metrics";

export interface ScoreboardBar {
  model: string;
  score: number;
  stderr: number | null;
  run: BenchmarkRunSummary;
}

// Bars are drawn on a 0-100% track, so only higher-is-better ratios belong on it.
function ratioScore(
  run: BenchmarkRunSummary,
): { score: number; stderr: number | null } | null {
  const m = run.metrics.find((x) => x.name === run.default_metric);
  if (!m || !isRatioScore(m) || isLowerBetter(m.name)) return null;
  const err = m.stderr != null ? Number.parseFloat(m.stderr) : Number.NaN;
  return { score: m.score, stderr: Number.isFinite(err) ? err : null };
}

export function scoreboardData(
  runs: BenchmarkRunSummary[],
  maxModels: number,
): {
  groups: { task: string; bars: ScoreboardBar[] }[];
  models: string[];
  best: ScoreboardBar | undefined;
} {
  const newestFirst = [...runs].sort((a, b) =>
    b.created_at.localeCompare(a.created_at),
  );
  const recent: string[] = [];
  for (const r of newestFirst) {
    if (recent.length >= maxModels) break;
    if (ratioScore(r) && !recent.includes(r.model)) recent.push(r.model);
  }
  // Ordered by first appearance so a model keeps its colour until it drops off.
  const models = recent.reverse();
  const byTask = new Map<string, ScoreboardBar[]>();
  for (const run of newestFirst) {
    const s = ratioScore(run);
    if (!s || !models.includes(run.model)) continue;
    const bars = byTask.get(run.task) ?? [];
    if (bars.some((b) => b.model === run.model)) continue;
    bars.push({ model: run.model, ...s, run });
    byTask.set(run.task, bars);
  }
  const groups = [...byTask.entries()].map(([task, bars]) => ({
    task,
    bars: bars.sort((a, b) => b.score - a.score),
  }));
  const best = groups
    .flatMap((g) => g.bars)
    .sort((a, b) => b.score - a.score)[0];
  return { groups, models, best };
}
