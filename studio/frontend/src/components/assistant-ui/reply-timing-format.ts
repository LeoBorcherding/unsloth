// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useT } from "@/i18n";

type Translate = ReturnType<typeof useT>;

export const formatTimingMs = (ms: number | undefined): string => {
  if (ms === undefined) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
};

export const formatNumber = (n: number): string => {
  return n.toLocaleString();
};

/** A user stop wins over the stream's last finish_reason. */
export function stopReasonLabel(
  t: Translate,
  finishReason: unknown,
  incompleteReason?: unknown,
): string | null {
  if (incompleteReason === "cancelled") return t("generationStats.timing.stoppedByYou");
  switch (finishReason) {
    case "stop":
      return t("generationStats.timing.endOfTurn");
    case "length":
      return t("generationStats.timing.lengthLimit");
    case "tool_calls":
    case "function_call":
      return t("generationStats.timing.toolCall");
    case "content_filter":
      return t("generationStats.timing.contentFilter");
    default:
      return typeof finishReason === "string" && finishReason ? finishReason : null;
  }
}

export const tokens = (t: Translate, n: number): string =>
  t(n === 1 ? "generationStats.tokensOne" : "generationStats.tokens", { count: formatNumber(n) });

export const formatRate = (r: number | undefined): string => {
  if (r === undefined || !Number.isFinite(r)) return "—";
  return `${Math.round(r).toLocaleString()} tok/s`;
};
