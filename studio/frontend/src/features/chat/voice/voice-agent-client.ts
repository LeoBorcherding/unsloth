// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getHfToken, hfApiToken } from "@/features/hub";
import { useVoiceSettingsStore } from "@/features/settings";
import { completeChat, getInferenceStatus, loadModel } from "../api/chat-api";
import type { OpenAIChatCompletionsRequest, OpenAIChatMessage } from "../types/api";
import {
  FRONT_END_PROMPT,
  INTERJECT_PROMPT,
  SAY_PROMPT,
  SUMMARY_PROMPT,
  type FrontEndDecision,
  type InterjectDecision,
  lastUserText,
  noteAgentRun,
  parseFrontEnd,
  setVoiceAgentReady,
  parseInterject,
  summaryInput,
  takeAgentTurn,
  voiceHistory,
  withAgentNote,
  withLastUserText,
} from "./voice-agent";
import { voiceIdServes } from "./voice-models";
import { voiceTrace } from "./voice-trace";

export function voiceAgentOn(): boolean {
  return useVoiceSettingsStore.getState().voiceAgent;
}

export function voiceAgentModel(): string {
  return useVoiceSettingsStore.getState().voiceAgentModel;
}

export async function voiceAgentServing(signal?: AbortSignal): Promise<boolean> {
  const status = await getInferenceStatus(signal);
  const id = voiceAgentModel();
  return (status.serving ?? status.loaded ?? []).some((s) => voiceIdServes(s, id));
}

let loading: Promise<boolean> | null = null;

/** Kept beside the chat model as a voice slot, so it survives multi-model being off. */
export function ensureVoiceAgentLoaded(): Promise<boolean> {
  loading ??= (async () => {
    try {
      if (await voiceAgentServing()) {
        setVoiceAgentReady(true);
        return true;
      }
      await loadModel(
        {
          model_path: voiceAgentModel(),
          hf_token: hfApiToken(getHfToken()) ?? null,
          max_seq_length: 0,
          load_in_4bit: false,
          is_lora: false,
          trust_remote_code: true,
          voice: true,
        },
        { runtime: "chat" },
      );
      setVoiceAgentReady(true);
      return true;
    } catch (error) {
      voiceTrace("agent.loadFailed", { message: String(error) });
      setVoiceAgentReady(false);
      return false;
    } finally {
      loading = null;
    }
  })();
  return loading;
}

async function ask(
  system: string,
  messages: OpenAIChatMessage[],
  signal: AbortSignal | undefined,
  maxTokens: number,
  audio?: string,
): Promise<string> {
  return completeChat(
    {
      model: voiceAgentModel(),
      messages: [{ role: "system", content: system }, ...messages],
      max_tokens: maxTokens,
      temperature: 0.3,
      enable_thinking: false,
      enable_tools: false,
      tool_choice: "none",
      enabled_tools: [],
      ...(audio ? { audio_base64: audio } : {}),
    },
    { signal, failure: "The voice agent did not answer." },
  );
}

const SAY_MAX_TOKENS = 200;

export type VoiceHop = { decision: FrontEndDecision; audio: string; heard: string };

/**
 * Runs before a voice turn goes out: the speech model hears it and either answers it itself
 * or hands the chat model one task line. Null for typed turns, which go to the agent as typed.
 */
export async function decideVoiceTurn(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal | undefined,
): Promise<VoiceHop | null> {
  const heard = lastUserText(payload.messages);
  const audio = takeAgentTurn(heard);
  if (!audio) {
    // Still summarized aloud: in this mode the speech model is the only voice.
    noteAgentRun({ kind: "task", task: heard });
    return null;
  }
  let decision: FrontEndDecision = { kind: "task", text: heard };
  if (await ensureVoiceAgentLoaded()) {
    try {
      const reply = await ask(
        FRONT_END_PROMPT,
        [...voiceHistory(payload.messages.slice(0, -1)), { role: "user", content: heard || "(spoken request)" }],
        signal,
        200,
        audio,
      );
      decision = parseFrontEnd(reply, heard);
    } catch (error) {
      if (signal?.aborted) throw error;
      voiceTrace("agent.frontEndFailed", { message: String(error) });
    }
  }
  voiceTrace("agent.decision", { kind: decision.kind, text: decision.text });
  noteAgentRun({ kind: decision.kind, task: decision.text });
  return { decision, audio, heard };
}

export function applyVoiceHop(
  payload: OpenAIChatCompletionsRequest,
  hop: VoiceHop | null,
): OpenAIChatCompletionsRequest {
  if (!hop) return payload;
  if (hop.decision.kind === "task") {
    return { ...payload, messages: withAgentNote(withLastUserText(payload.messages, hop.decision.text)) };
  }
  // Small talk: the speech model answers in its own words; the agent's tools and context stay out.
  return {
    model: voiceAgentModel(),
    messages: [
      { role: "system", content: SAY_PROMPT },
      ...voiceHistory(payload.messages.slice(0, -1)),
      { role: "user", content: hop.heard || "(spoken request)" },
    ],
    stream: true,
    stream_options: payload.stream_options,
    cancel_id: payload.cancel_id,
    max_tokens: SAY_MAX_TOKENS,
    temperature: 0.6,
    enable_thinking: false,
    enable_tools: false,
    audio_base64: hop.audio,
  };
}

export async function agentInterject(
  task: string,
  heard: string,
  replySoFar: string,
  signal?: AbortSignal,
  audio?: string | null,
): Promise<InterjectDecision> {
  try {
    const progress = replySoFar.trim() ? `\nAgent's progress so far: ${replySoFar.trim().slice(-600)}` : "";
    const reply = await ask(
      `${INTERJECT_PROMPT}\n\nTask: ${task || "(unknown)"}${progress}`,
      [{ role: "user", content: heard }],
      signal,
      120,
      audio ?? undefined,
    );
    return parseInterject(reply, heard);
  } catch (error) {
    voiceTrace("agent.interjectFailed", { message: String(error) });
    return parseInterject("", heard);
  }
}

export async function spokenSummary(task: string, reply: string, signal?: AbortSignal): Promise<string> {
  const text = await ask(SUMMARY_PROMPT, [{ role: "user", content: summaryInput(task, reply) }], signal, 160);
  return text.trim();
}
