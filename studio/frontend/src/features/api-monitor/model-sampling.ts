// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  SAMPLING_FIELDS,
  SAMPLING_RANGES,
  type SamplingField,
  type SavedSampling,
} from "@/features/chat/lib/sampling-memory";
import { snapToStep } from "@/features/model-picker/components/snap-to-step";
import { extraArgFlagName } from "@/features/model-picker/model-config/llama-extra-args";

/** Chat's slider labels. */
export const SAMPLING_LABELS: Record<SamplingField, string> = {
  temperature: "Temperature",
  topP: "Top P",
  topK: "Top K",
  minP: "Min P",
  repetitionPenalty: "Repetition Penalty",
  presencePenalty: "Presence Penalty",
};

export function describeSampling(sampling: SavedSampling): string[] {
  return SAMPLING_FIELDS.flatMap((field) => {
    const value = sampling[field];
    return value === undefined ? [] : [`${SAMPLING_LABELS[field]} ${value}`];
  });
}

// The server reads these back as this model's default for API requests (inference_config.py).
const SAMPLING_FLAGS: ReadonlySet<string> = new Set([
  "--temp",
  "--temperature",
  "--top-p",
  "--top-k",
  "--min-p",
  "--repeat-penalty",
  "--presence-penalty",
]);

/** Extra Arguments' sampling flags, once each, spelled as llama.cpp reads them (`--top_k` is `--top-k`). */
export function overriddenSamplingFlags(args: readonly string[]): string[] {
  const flags = args
    .map(extraArgFlagName)
    .filter((flag): flag is string => flag !== null && SAMPLING_FLAGS.has(flag));
  return [...new Set(flags)];
}

export function samplingFlagsNote(flags: readonly string[]): string | null {
  if (flags.length === 0) {
    return null;
  }
  const listed =
    flags.length === 1
      ? flags[0]
      : `${flags.slice(0, -1).join(", ")} and ${flags.at(-1)}`;
  return `${listed} ${flags.length === 1 ? "is" : "are"} this model's sampling default for API requests. Saved sampling, values a request sends and any UNSLOTH_SAMPLING_* pin win over ${flags.length === 1 ? "it" : "them"}.`;
}

/** One text per field; blank follows the model's recommendation. */
export type SamplingDraft = Record<SamplingField, string>;

export function samplingDraft(saved: SavedSampling | null): SamplingDraft {
  const draft = {} as SamplingDraft;
  for (const field of SAMPLING_FIELDS) {
    const value = saved?.[field];
    draft[field] = value === undefined ? "" : String(value);
  }
  return draft;
}

/** null for a blank field, undefined for one that is not a number; else clamped as Chat's slider does. */
export function readSamplingField(
  field: SamplingField,
  text: string,
): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed === "") {
    return null;
  }
  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    return undefined;
  }
  const { min, max, step } = SAMPLING_RANGES[field];
  return snapToStep(value, step, min, max);
}

/** null while any field is unreadable. */
export function parseSamplingDraft(draft: SamplingDraft): SavedSampling | null {
  const sampling: SavedSampling = {};
  for (const field of SAMPLING_FIELDS) {
    const value = readSamplingField(field, draft[field]);
    if (value === undefined) {
      return null;
    }
    if (value !== null) {
      sampling[field] = value;
    }
  }
  return sampling;
}

/** What `previous` saved that `next` leaves blank. */
export function forgottenSampling(
  previous: SavedSampling | null,
  next: SavedSampling,
): SavedSampling {
  const forgotten: SavedSampling = {};
  for (const field of SAMPLING_FIELDS) {
    const value = previous?.[field];
    if (value !== undefined && next[field] === undefined) {
      forgotten[field] = value;
    }
  }
  return forgotten;
}

export type SaveModelSamplingDeps = {
  write: (modelId: string, sampling: SavedSampling | null) => Promise<void>;
  beginForget: (modelId: string, keys: readonly string[]) => void;
  hydrate: () => Promise<void>;
  forget: (modelId: string, forgotten: SavedSampling) => void;
  remember: (
    modelId: string,
    patch: SavedSampling & { minPMode?: "custom" },
  ) => void;
  returnToRecommendation: (
    modelId: string,
    forgotten: SavedSampling,
  ) => Promise<void>;
};

/** Same writes as Chat's Sampling footer, so new chats start from what the API now fills in. */
export async function saveModelSampling(
  modelId: string,
  next: SavedSampling,
  previous: SavedSampling | null,
  deps: SaveModelSamplingDeps,
): Promise<void> {
  const forgotten = forgottenSampling(previous, next);
  const forgets = Object.keys(forgotten).length > 0;
  const keeps = Object.keys(next).length > 0;
  // Before the write, as the footer does, so a slider moved meanwhile is kept.
  if (forgets) {
    // Min P takes its mode with it.
    const keys = Object.keys(forgotten);
    deps.beginForget(
      modelId,
      "minP" in forgotten ? [...keys, "minPMode"] : keys,
    );
  }
  await deps.write(modelId, keeps ? next : null);
  if (forgets) {
    // The moved-value check needs this account's model memory loaded.
    await deps.hydrate().catch(() => undefined);
    deps.forget(modelId, forgotten);
  }
  if (keeps) {
    // A saved Min P is a hand-set one: the footer only saves it in Custom mode.
    deps.remember(
      modelId,
      next.minP === undefined ? next : { ...next, minPMode: "custom" },
    );
  }
  if (forgets) {
    // Only moves the open model's sliders; the save already landed, so a failed read changes nothing.
    await deps
      .returnToRecommendation(modelId, forgotten)
      .catch(() => undefined);
  }
}
