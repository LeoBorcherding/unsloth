// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CPT_EMBEDDING_MODULES } from "@/config/training";
import type { TrainingConfigState } from "../types/config";

/** One per-module override: a PEFT rank_pattern / alpha_pattern key and its values. */
export interface LoraPatternRow {
  pattern: string;
  rank: number | null;
  alpha: number | null;
}

// Same ceilings as the backend's lora_r / lora_alpha.
export const MAX_PATTERN_RANK = 16_384;
export const MAX_PATTERN_ALPHA = 32_768;

export type LoraPatternRowError =
  | "empty"
  | "invalidRegex"
  | "duplicate"
  | "noValue"
  | "rankRange"
  | "alphaRange";

function inRange(value: number | null, max: number): boolean {
  return value === null || (Number.isInteger(value) && value >= 1 && value <= max);
}

export function loraPatternRowError(
  row: LoraPatternRow,
  rows: readonly LoraPatternRow[],
): LoraPatternRowError | null {
  const pattern = row.pattern.trim();
  // A blank row (just added) sends nothing, so it blocks nothing.
  if (!pattern && row.rank === null && row.alpha === null) return null;
  if (!pattern) return "empty";
  try {
    new RegExp(pattern);
  } catch {
    return "invalidRegex";
  }
  if (rows.filter((other) => other.pattern.trim() === pattern).length > 1) {
    return "duplicate";
  }
  if (row.rank === null && row.alpha === null) return "noValue";
  if (!inRange(row.rank, MAX_PATTERN_RANK)) return "rankRange";
  if (!inRange(row.alpha, MAX_PATTERN_ALPHA)) return "alphaRange";
  return null;
}

/** The request's rank_pattern / alpha_pattern, null when no row sets one. */
export function loraPatternsFromRows(
  rows: readonly LoraPatternRow[] | undefined,
): {
  rank_pattern: Record<string, number> | null;
  alpha_pattern: Record<string, number> | null;
} {
  const rank: Record<string, number> = {};
  const alpha: Record<string, number> = {};
  // A config saved before per-module ranks existed has no rows.
  for (const row of rows ?? []) {
    const pattern = row.pattern.trim();
    if (!pattern) continue;
    if (row.rank !== null) rank[pattern] = row.rank;
    if (row.alpha !== null) alpha[pattern] = row.alpha;
  }
  return {
    rank_pattern: Object.keys(rank).length ? rank : null,
    alpha_pattern: Object.keys(alpha).length ? alpha : null,
  };
}

function numericEntries(value: unknown): [string, number][] {
  if (value == null || typeof value !== "object" || Array.isArray(value)) {
    return [];
  }
  return Object.entries(value as Record<string, unknown>).flatMap(
    ([key, raw]) => {
      const n = typeof raw === "string" ? Number(raw) : raw;
      return typeof n === "number" && Number.isFinite(n)
        ? [[key, n] as [string, number]]
        : [];
    },
  );
}

/** Rows from a YAML or saved config's rank_pattern / alpha_pattern, keyed by pattern in first-seen order. */
export function loraPatternRowsFrom(
  rankPattern: unknown,
  alphaPattern: unknown,
): LoraPatternRow[] {
  const rows = new Map<string, LoraPatternRow>();
  for (const [pattern, rank] of numericEntries(rankPattern)) {
    rows.set(pattern, { pattern, rank, alpha: null });
  }
  for (const [pattern, alpha] of numericEntries(alphaPattern)) {
    const row = rows.get(pattern) ?? { pattern, rank: null, alpha: null };
    rows.set(pattern, { ...row, alpha });
  }
  return [...rows.values()];
}

/** Whether a LoRA run's target list trains embed_tokens or lm_head in full. */
export function targetsTrainEmbeddings(
  targetModules: readonly string[],
): boolean {
  return targetModules.some((module) =>
    CPT_EMBEDDING_MODULES.some(
      (embedding) => module.split(".").pop() === embedding,
    ),
  );
}

/** A LoRA / QLoRA SFT run that trains embed_tokens or lm_head in full, so its embedding learning rate applies. */
export function lorasTrainEmbeddings(
  config: Pick<
    TrainingConfigState,
    "trainingMethod" | "isEmbeddingModel" | "modelType" | "targetModules"
  >,
): boolean {
  return (
    (config.trainingMethod === "lora" || config.trainingMethod === "qlora") &&
    !config.isEmbeddingModel &&
    config.modelType !== "embeddings" &&
    config.modelType !== "decision" &&
    targetsTrainEmbeddings(config.targetModules)
  );
}
