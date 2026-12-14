// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../i18n/en/surfaces.ts";
import {
  SAMPLING_FIELDS,
  SAMPLING_RANGES,
  type SamplingField,
  type SavedSampling,
} from "@/features/chat/lib/sampling-memory";
import { snapToStep } from "@/features/model-picker/components/snap-to-step";
import type { TranslationKey } from "@/i18n";

/** Chat's slider labels. */
export const SAMPLING_LABEL_KEYS: Record<SamplingField, TranslationKey> = {
  temperature: "runSettings.sampling.temperature",
  topP: "runSettings.sampling.topP",
  topK: "runSettings.sampling.topK",
  minP: "runSettings.sampling.minP",
  repetitionPenalty: "runSettings.sampling.repetitionPenalty",
  presencePenalty: "runSettings.sampling.presencePenalty",
};

export function describeSampling(
  sampling: SavedSampling,
  t: (key: TranslationKey) => string,
): string[] {
  return SAMPLING_FIELDS.flatMap((field) => {
    const value = sampling[field];
    return value === undefined ? [] : [`${t(SAMPLING_LABEL_KEYS[field])} ${value}`];
  });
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
