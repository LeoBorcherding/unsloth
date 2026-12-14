// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Per-model sampling the server fills into /v1 requests; Chat's Sampling footer and the API page share it.

import "@/i18n/en/surfaces";
import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  type SavedSampling,
  fromApiSampling,
  recommendedSampling,
  toApiSampling,
} from "../lib/sampling-memory";
import type { InferenceStatusResponse } from "../types/api";
import type { InferenceParams } from "../types/runtime";
import type { resolveQwenThinkingParams } from "../utils/qwen-sampling-table";

const DEFAULTS_URL = "/api/settings/model-sampling-defaults";

export async function readSavedSampling(
  modelId: string,
  signal?: AbortSignal,
): Promise<SavedSampling | null> {
  const query = new URLSearchParams();
  query.set("model_id", modelId);
  const res = await authFetch(`${DEFAULTS_URL}?${query}`, { signal });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.readFailed"),
      ),
    );
  }
  const body = (await res.json()) as {
    resolved?: Record<string, unknown> | null;
  };
  return fromApiSampling(body.resolved);
}

/** Every model with saved sampling, keyed as the server stores it. */
export async function readAllSavedSampling(
  signal?: AbortSignal,
): Promise<Record<string, SavedSampling>> {
  const res = await authFetch(DEFAULTS_URL, { signal });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.readFailed"),
      ),
    );
  }
  const body = (await res.json()) as {
    defaults?: Record<string, Record<string, unknown>> | null;
  };
  const all: Record<string, SavedSampling> = {};
  for (const [modelId, entry] of Object.entries(body.defaults ?? {})) {
    const sampling = fromApiSampling(entry);
    if (sampling) {
      all[modelId] = sampling;
    }
  }
  return all;
}

export async function writeSavedSampling(
  modelId: string,
  /** null forgets the model. */
  sampling: SavedSampling | null,
): Promise<void> {
  const res = await authFetch(DEFAULTS_URL, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      // biome-ignore lint/style/useNamingConvention: API schema
      model_id: modelId,
      sampling: toApiSampling(sampling),
    }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.saveFailed"),
      ),
    );
  }
}

export type RecommendedSampling = {
  status: InferenceStatusResponse;
  recommendFor: (reasoningEnabled: boolean) => Partial<InferenceParams>;
};

/** Defaults and the Qwen table are passed in: importing them splits shared modules out of the startup bundle. */
export async function readRecommendedSampling(
  modelId: string,
  defaults: InferenceParams,
  qwenThinking: typeof resolveQwenThinkingParams,
): Promise<RecommendedSampling> {
  const res = await authFetch(
    `/api/inference/status?${new URLSearchParams({ model: modelId })}`,
  );
  if (!res.ok) {
    throw new Error(
      await readFastApiError(
        res,
        translate("chatExtras.samplingFooter.recommendedFailed"),
      ),
    );
  }
  const status = (await res.json()) as InferenceStatusResponse;
  const base = recommendedSampling(
    status.inference as Record<string, unknown> | undefined,
    defaults,
  );
  // Qwen3's recommendation depends on the thinking mode, layered on as the load paths do.
  const recommendFor = (reasoningEnabled: boolean) => {
    const qwen = status.supports_reasoning
      ? qwenThinking(
          modelId,
          status.reasoning_always_on === true || reasoningEnabled,
          status.gguf_variant,
        )
      : null;
    return { ...base, ...qwen };
  };
  return { status, recommendFor };
}
