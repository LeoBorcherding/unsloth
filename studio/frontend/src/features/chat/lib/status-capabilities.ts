// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What a loaded model's status says it can do, as chat adopts it. Shared with Benchmarks, which
// builds chat's request for a model chat hasn't loaded.

import type { ReasoningEffort, ReasoningStyle } from "../stores/chat-runtime-store";

export interface StatusCapabilityFields {
  supports_reasoning?: boolean;
  reasoning_always_on?: boolean;
  reasoning_style?: ReasoningStyle;
  reasoning_effort_levels?: string[];
  reasoning_effort_default?: string | null;
  supports_preserve_thinking?: boolean;
  supports_tools?: boolean;
}

export interface StatusCapabilities {
  supportsReasoning: boolean;
  reasoningAlwaysOn: boolean;
  reasoningStyle: ReasoningStyle;
  supportsReasoningOff: boolean;
  reasoningEffortLevels: readonly ReasoningEffort[];
  reasoningEffortDefault: ReasoningEffort | null;
  supportsPreserveThinking: boolean;
  supportsTools: boolean;
}

export function statusCapabilities(status: StatusCapabilityFields): StatusCapabilities {
  const reasoningStyle = status.reasoning_style ?? "enable_thinking";
  return {
    supportsReasoning: status.supports_reasoning ?? false,
    reasoningAlwaysOn: status.reasoning_always_on ?? false,
    reasoningStyle,
    supportsReasoningOff: reasoningStyle !== "reasoning_effort",
    reasoningEffortLevels:
      status.reasoning_effort_levels && status.reasoning_effort_levels.length > 0
        ? (status.reasoning_effort_levels as ReasoningEffort[])
        : (["low", "medium", "high"] as const),
    reasoningEffortDefault: (status.reasoning_effort_default ?? null) as ReasoningEffort | null,
    supportsPreserveThinking: status.supports_preserve_thinking ?? false,
    supportsTools: status.supports_tools ?? false,
  };
}

/** Chat's thinking switch after a load: effort-only templates always think, a model's pin wins
 *  on a fresh load (pass null otherwise), a model without reasoning reads as on. */
export function reasoningEnabledOnLoad(
  caps: Pick<StatusCapabilities, "supportsReasoning" | "reasoningStyle">,
  pinned: boolean | null,
  current: boolean,
): boolean {
  if (!caps.supportsReasoning) return true;
  if (caps.reasoningStyle === "reasoning_effort") return true;
  return pinned ?? current;
}

/** A fresh load's thinking default: on, except Qwen3.5/3.6 models of 9B or under. Mirrors llama_cpp.py. */
export function reasoningDefaultOnLoad(modelId: string, supportsReasoning: boolean): boolean {
  if (!supportsReasoning) return false;
  const mid = modelId.toLowerCase();
  if (!mid.includes("qwen3.5") && !mid.includes("qwen3.6")) return true;
  // Anchored so "qwen3.5" itself does not match; scanned right to left, the trailing boundary stops "8bit".
  const sizeRe = /(?:^|[-_.])(\d+\.?\d*)\s*([bm])(?:$|[-_.])/;
  const sizeMatch = mid
    .replace(/\\/g, "/")
    .split("/")
    .reduceRight<RegExpMatchArray | null>((found, seg) => found ?? seg.match(sizeRe), null);
  if (!sizeMatch) return true;
  const size = Number.parseFloat(sizeMatch[1]);
  return (sizeMatch[2] === "m" ? size / 1000 : size) > 9;
}
