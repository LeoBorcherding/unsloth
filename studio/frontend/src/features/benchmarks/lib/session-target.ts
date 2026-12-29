// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A sweep can measure a model chat hasn't loaded. Its session turns are built from chat's state with
// that model in it: the capabilities its status reports and the switches chat would turn on when it
// loaded it, so a reasoning or tool model isn't benchmarked with a text-only chat model's switches off.

import { type StatusCapabilityFields, statusCapabilities } from "../../chat/lib/status-capabilities.ts";
import {
  reasoningDefaultOnLoad,
  resolveReasoningEnabledOnLoad,
} from "../../model-picker/components/model-selector/reasoning-enabled-pin.ts";

export interface TargetStatus extends StatusCapabilityFields {
  active_model?: string | null;
  gguf_variant?: string | null;
  is_gguf?: boolean | null;
  is_vision?: boolean;
  is_audio?: boolean;
  has_audio_input?: boolean;
  has_video_input?: boolean;
  audio_type?: string | null;
  engine?: string | null;
}

interface ModelRowLike {
  id: string;
  isVision?: boolean;
  isGguf?: boolean;
  isMlx?: boolean;
  isAudio?: boolean;
  hasAudioInput?: boolean;
  hasVideoInput?: boolean;
}

export interface TargetChatBase {
  models: readonly ModelRowLike[];
  params: { checkpoint: string };
  reasoningEnabled: boolean;
}

/** What chat's own load path decides for a fresh load of the target (its tool pills, effort, preserve). */
export interface TargetOnLoad {
  tools: { toolsEnabled: boolean; codeToolsEnabled: boolean; deepResearchEnabled: boolean };
  /** The model's remembered thinking switch, null when it has none. */
  pinnedThinking: boolean | null;
  reasoningEffort: string;
  preserveThinking: boolean;
}

export function targetChatState<S extends TargetChatBase>(
  chat: S,
  status: TargetStatus,
  onLoad: TargetOnLoad,
): S {
  const id = status.active_model ?? chat.params.checkpoint;
  const caps = statusCapabilities(status);
  const row = chat.models.find((m) => m.id === id);
  const target = {
    ...(row ?? { id }),
    id,
    isGguf: status.is_gguf !== false,
    isMlx: false,
    isVision: Boolean(status.is_vision),
    isAudio: row?.isAudio ?? Boolean(status.is_audio),
    hasAudioInput: row?.hasAudioInput ?? Boolean(status.has_audio_input),
    hasVideoInput: row?.hasVideoInput ?? Boolean(status.has_video_input),
  };
  return {
    ...chat,
    ...caps,
    ...onLoad.tools,
    // Chat's fresh-load rule: always-on thinks, then the model's pin, then its own default.
    reasoningEnabled: resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: caps.reasoningAlwaysOn,
      supportsReasoning: caps.supportsReasoning,
      supportsReasoningOff: caps.supportsReasoningOff,
      pinned: onLoad.pinnedThinking,
      reloadingSameModel: false,
      previousEnabled: chat.reasoningEnabled,
      reasoningDefault: reasoningDefaultOnLoad(id, caps.supportsReasoning),
    }),
    reasoningEffort: onLoad.reasoningEffort,
    preserveThinking: onLoad.preserveThinking,
    params: { ...chat.params, checkpoint: id },
    // Chat's status poll may not have seen this load yet, and auto-injection sizes itself by it.
    residentCheckpoint: id,
    models: [...chat.models.filter((m) => m.id !== id), target],
    loadedIsGguf: status.is_gguf !== false,
    loadedIsMlx: false,
    loadedIsMultimodal: Boolean(
      status.is_vision || status.is_audio || status.has_audio_input || status.audio_type === "audio_vlm",
    ),
    activeGgufVariant: status.gguf_variant ?? null,
    activeNativePathToken: null,
    loadedEngine: status.engine ?? "auto",
  };
}
