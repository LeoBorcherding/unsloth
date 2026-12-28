// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A Benchmarks chat-session turn is built by chat's own builders: the system prompt and history replay,
// the tool, MCP and RAG flags and the reasoning fields chat would send for a local model. It goes to
// /v1/chat/completions with chat's event channel, so the backend runs its own prompt injection and
// tool loop. No thread id is sent, so nothing lands in chat's history, memory or search.

import type { ThreadMessage } from "@assistant-ui/react";
import {
  type CarriedPart,
  type InferenceStatusResponse,
  appendRecoveredDelta,
  createGenerationToolRecovery,
  requestParsesThinkTags,
  restoreCarriedPartsFromRaw,
  useChatRuntimeStore,
} from "@/features/chat";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the model-picker index pulls in chat.
import { localReasoningEffort, pinnedReasoningEnabled } from "@/features/model-picker/components/model-selector/reasoning-enabled-pin";
import { clampLocalReasoningEffort } from "@/features/chat/lib/apply-inference-status-to-store";
import { reasoningEffortOnLoad } from "@/features/chat/provider-capabilities";
import {
  resolvePreserveThinkingOnLoad,
  resolveToolsEnabledOnLoad,
} from "@/features/chat/stores/chat-runtime-store";
import { statusCapabilities } from "@/features/chat/lib/status-capabilities";
import { getImageInputUnavailableReason } from "@/features/chat/utils/image-input-support";
import { modelReadsSamplingSeed } from "@/features/chat/types/runtime";
import { type ChatFeatures, chatFeatures, sessionRequestBody } from "../lib/bench-math";
import { targetChatState } from "../lib/session-target";

type ChatState = ReturnType<typeof useChatRuntimeStore.getState>;

/** A user turn, with a picture attached the way chat's composer attaches one. */
export function userMessage(id: string, text: string, image?: string): ThreadMessage {
  return {
    id,
    role: "user",
    createdAt: new Date(0),
    content: [{ type: "text", text }],
    attachments: image
      ? [
          {
            id: `${id}-image`,
            type: "image",
            name: "image.png",
            contentType: "image/png",
            status: { type: "complete" },
            content: [{ type: "image", image }],
          },
        ]
      : [],
    metadata: { custom: {} },
  } as unknown as ThreadMessage;
}

/** Chat's state as it would stand with the sweep's model loaded in it, for a model chat hasn't loaded. */
export function sessionTargetState(status: InferenceStatusResponse): ChatState {
  const chat = useChatRuntimeStore.getState();
  const id = status.active_model ?? chat.params.checkpoint;
  const caps = statusCapabilities(status);
  const effortStyle =
    caps.reasoningStyle === "enable_thinking_effort" || caps.reasoningStyle === "reasoning_effort";
  return targetChatState(chat, status, {
    tools: resolveToolsEnabledOnLoad(caps.supportsTools, id),
    pinnedThinking: pinnedReasoningEnabled(id),
    reasoningEffort: effortStyle
      ? (localReasoningEffort([id], caps.reasoningEffortLevels, status.reasoning_effort_default) ??
        reasoningEffortOnLoad(
          chat.reasoningEffort,
          caps.reasoningEffortLevels,
          status.reasoning_effort_default,
          true,
        ))
      : clampLocalReasoningEffort(chat.reasoningEffort),
    preserveThinking: resolvePreserveThinkingOnLoad(status),
  }) as ChatState;
}

/** Chat's own refusal for an image to this served model, or null when it reads images. */
export function sessionImageBlock(served: InferenceStatusResponse, state: ChatState): string | null {
  return getImageInputUnavailableReason({
    activeModel: state.models.find((m) => m.id === (served.active_model ?? state.params.checkpoint)),
    isExternalModel: false,
    loadedIsMultimodal: Boolean(served.is_vision),
    modelLoaded: Boolean(served.active_model),
    visionDisabledByUser: served.vision_disabled_by_user ?? null,
    mmprojFallbackReason: served.mmproj_fallback_reason ?? null,
  });
}

export function assistantMessage(id: string, content: readonly unknown[]): ThreadMessage {
  return {
    id,
    role: "assistant",
    createdAt: new Date(0),
    status: { type: "complete", reason: "stop" },
    metadata: { custom: {} },
    content,
  } as unknown as ThreadMessage;
}

let replies = 0;

/** Folds a reply's stream into the message parts chat saves, with chat's own code for rebuilding a
 *  reply from its events: tool calls, results, thinking and text come out as chat would replay them. */
export function createReplyRecorder(fields: Record<string, unknown> = {}) {
  const carried: CarriedPart[] = [];
  const tools = createGenerationToolRecovery(carried, `bench-${++replies}`);
  let reply = {
    raw: "",
    reasoningOpen: false,
    parseThink: requestParsesThinkTags(fields),
    splitReasoningSeen: false,
  };
  let seq = 0;
  return {
    add(chunk: Record<string, unknown>): void {
      tools.apply(chunk, reply.raw.length, ++seq);
      const choices = chunk.choices as { delta?: unknown }[] | undefined;
      if (choices?.[0]) reply = appendRecoveredDelta(reply, choices[0].delta);
    },
    content: () =>
      restoreCarriedPartsFromRaw(reply.reasoningOpen ? `${reply.raw}</think>` : reply.raw, carried, {
        parseThink: reply.parseThink,
      }),
    toolNames: () =>
      carried.flatMap(({ part }) => {
        const { type, toolName } = part as { type?: string; toolName?: string };
        return type === "tool-call" && toolName ? [toolName] : [];
      }),
  };
}

export type ReplyRecorder = ReturnType<typeof createReplyRecorder>;

export interface ChatTurnSnapshot {
  state: ChatState;
  fields: Record<string, unknown>;
  system: unknown;
  features: ChatFeatures;
}

/** Everything chat would send besides the conversation, read once per sweep: a project opened or a
 *  setting changed while it runs must not change what later rows measure. Minus what would tie it to a
 *  chat (thread id) or to chat's own Max Tokens, which the sweep sets. */
export async function snapshotChatTurn(
  first: { text: string; image?: string },
  state: ChatState = useChatRuntimeStore.getState(),
): Promise<ChatTurnSnapshot> {
  const chat = await import("@/features/chat/api/chat-adapter");
  const replay = await chat.buildLocalTokenCountHistory(
    [userMessage("snapshot", first.text, first.image)] as unknown as Parameters<
      typeof chat.buildLocalTokenCountHistory
    >[0],
    undefined,
    state,
  );
  const extras = await chat.buildLocalTokenCountExtras(
    undefined,
    [{ role: "user", content: first.text }],
    replay.rolling,
    state,
  );
  const activeModel = state.models.find((m) => m.id === state.params.checkpoint);
  const seed = modelReadsSamplingSeed(activeModel, state.loadedEngine) ? state.params.seed : null;
  const fields = sessionRequestBody({
    replay,
    extras,
    reasoning: chat.buildLocalTokenCountReasoning(state),
    permissionMode: state.permissionMode,
    seed,
  });
  const system = replay.messages[0]?.role === "system" ? replay.messages[0] : null;
  return { state, fields, system, features: chatFeatures(fields, system !== null) };
}

/** One turn: the snapshot plus this conversation. `sandboxId` keeps its tools' files apart from other
 *  conversations and out of the open project's folder. */
export async function sessionTurnFields(
  snapshot: ChatTurnSnapshot,
  history: readonly ThreadMessage[],
  sandboxId: string,
): Promise<Record<string, unknown>> {
  const chat = await import("@/features/chat/api/chat-adapter");
  const { messages, rolling: _rolling, ...replay } = await chat.buildLocalTokenCountHistory(
    history as unknown as Parameters<typeof chat.buildLocalTokenCountHistory>[0],
    undefined,
    snapshot.state,
  );
  const turns = messages.filter((m) => m.role !== "system");
  // Chat sends the newest turn's picture on its own too; local backends read it from there.
  const latest = history.at(-1);
  const image =
    latest?.role === "user" && latest.attachments?.length
      ? chat.findLatestUserImageBase64([latest] as unknown as Parameters<
          typeof chat.findLatestUserImageBase64
        >[0])
      : undefined;
  return {
    ...snapshot.fields,
    ...replay,
    ...(snapshot.fields.enable_tools === true ? { session_id: sandboxId } : {}),
    ...(image ? { image_base64: image } : {}),
    messages: snapshot.system ? [snapshot.system, ...turns] : turns,
  };
}
