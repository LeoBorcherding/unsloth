// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RlSampleItem } from "../../../training/types/runtime";
import type { TranslationKey } from "../../../../i18n";

const DUPLICATE_SUFFIX = /_\d+$/;
const REWARD_NAME_KEYS: Record<string, TranslationKey> = {
  exact_match: "studio.params.grpoRewardExactMatch",
  numeric_match: "studio.params.grpoRewardNumericMatch",
  regex_match: "studio.params.grpoRewardRegexMatch",
  length_penalty: "studio.params.grpoRewardLengthPenalty",
  xml_format: "studio.params.grpoRewardXmlFormat",
};

/** The reward's display name; a second reward of a type (`xml_format_2`) keeps its number. */
export function rlRewardLabel(
  name: string,
  t: (key: TranslationKey) => string,
): string {
  const base = name.replace(DUPLICATE_SUFFIX, "");
  const key = REWARD_NAME_KEYS[base];
  const suffix = name.slice(base.length).replace("_", " ");
  return key ? `${t(key)}${suffix}` : name;
}

export interface RankedSampleItem extends RlSampleItem {
  /** Position in the generated group, so equal totals keep their order and React keys stay stable. */
  index: number;
  best: boolean;
}

/** Best total first; every item sharing the top total is marked best, unless all of them tie. */
export function rankSampleItems(
  items: readonly RlSampleItem[],
): RankedSampleItem[] {
  const ranked = items
    .map((item, index) => ({ ...item, index, best: false }))
    .sort((a, b) => b.total - a.total || a.index - b.index);
  const top = ranked[0]?.total;
  const allTie = ranked.every((item) => item.total === top);
  for (const item of ranked) {
    item.best = !allTie && item.total === top;
  }
  return ranked;
}

export function formatSampleScore(value: number | null): string {
  if (value === null) {
    return "–";
  }
  const rounded = Number(value.toFixed(2));
  return `${rounded > 0 ? "+" : ""}${rounded}`;
}

export type ScoreTone = "positive" | "negative" | "neutral";

export function sampleScoreTone(value: number | null): ScoreTone {
  if (value === null || value === 0) {
    return "neutral";
  }
  return value > 0 ? "positive" : "negative";
}
