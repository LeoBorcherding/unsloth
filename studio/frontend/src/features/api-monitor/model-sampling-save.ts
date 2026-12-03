// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  readRecommendedSampling,
  writeSavedSampling,
} from "@/features/chat/api/model-sampling-defaults-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { DEFAULT_INFERENCE_PARAMS } from "@/features/chat/types/runtime";
import { resolveQwenThinkingParams } from "@/features/chat/utils/qwen-sampling-table";
import type { SaveModelSamplingDeps } from "./model-sampling";

export const MODEL_SAMPLING_SAVE_DEPS: SaveModelSamplingDeps = {
  write: writeSavedSampling,
  beginForget: (modelId, keys) =>
    useChatRuntimeStore.getState().beginForgetRememberedSampling(modelId, keys),
  hydrate: () => useChatRuntimeStore.getState().hydratePersistedSettings(),
  forget: (modelId, forgotten) =>
    useChatRuntimeStore
      .getState()
      .forgetRememberedSamplingForModel(modelId, forgotten),
  remember: (modelId, patch) =>
    useChatRuntimeStore.getState().setRememberedParamsForModel(modelId, patch),
  returnToRecommendation: async (modelId, forgotten) => {
    if (useChatRuntimeStore.getState().params.checkpoint !== modelId) {
      return;
    }
    const read = await readRecommendedSampling(
      modelId,
      DEFAULT_INFERENCE_PARAMS,
      resolveQwenThinkingParams,
    );
    // Mid-switch the status still describes the outgoing model.
    if (
      read.status.active_model === modelId ||
      read.status.model_identifier === modelId
    ) {
      await useChatRuntimeStore
        .getState()
        .returnForgottenSamplingToModel(modelId, forgotten, read.recommendFor);
    }
  },
};
