// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getHfToken, hfApiToken } from "@/features/hub";
import { isExternalModelId } from "../external-providers";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useVoiceSettingsStore } from "@/features/settings";
import { silentWavBase64 } from "../utils/wav-chunks";
import { completeChat, getInferenceStatus, loadModel } from "../api/chat-api";
import type { OpenAIChatCompletionsRequest, OpenAIChatMessage } from "../types/api";
import { holdsHeardTurn, isHeardTurn, writeHeard } from "./heard-turn";
import {
  BUSY_PROMPT,
  ROUTE_PROMPT,
  SAY_PROMPT,
  SUMMARY_PROMPT,
  type FrontEndDecision,
  type InterjectDecision,
  isChat,
  lastUserText,
  noteAgentRun,
  routeMessages,
  setVoiceAgentReady,
  speakAgentAck,
  summaryInput,
  takeAgentTurn,
  plainTranscript,
  settleAgentTurn,
  withHeardTurns,
  taskAck,
  transcribePrompt,
  voiceHistory,
  wantsStop,
  withAgentNote,
} from "./voice-agent";
import { isBackchannel } from "./turn-complete";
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
let listeningWarm: Promise<void> | null = null;

/** The first clip after a load took 14 s: spend it on silence as voice mode starts, not on the user's words. */
export function warmAgentListening(): Promise<void> {
  listeningWarm ??= (async () => {
    if (!(await ensureVoiceAgentLoaded())) throw new Error("The voice agent is not loaded.");
    await transcribe(silentWavBase64());
  })().catch((error) => {
    listeningWarm = null;
    voiceTrace("agent.warmFailed", { message: String(error) });
  });
  return listeningWarm;
}

/** Kept beside the chat model as a voice slot, so it survives multi-model being off. */
export function ensureVoiceAgentLoaded(): Promise<boolean> {
  loading ??= (async () => {
    try {
      if (await voiceAgentServing()) {
        setVoiceAgentReady(true);
        return true;
      }
      listeningWarm = null;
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
  temperature = 0.3,
  model = voiceAgentModel(),
): Promise<string> {
  return completeChat(
    {
      model,
      messages: [{ role: "system", content: system }, ...messages],
      max_tokens: maxTokens,
      temperature,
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

async function transcribe(audio: string, signal?: AbortSignal): Promise<string> {
  const prompt = transcribePrompt(useVoiceSettingsStore.getState().dictationLanguage);
  return plainTranscript(await ask(prompt, [{ role: "user", content: "" }], signal, 400, audio, 0));
}

/** The user's words: a transcript when one was taken, else the speech model's own. */
export async function wordsOf(heard: string, audio: string | null | undefined, signal?: AbortSignal): Promise<string> {
  if (!isHeardTurn(heard)) return heard.trim();
  return audio ? transcribe(audio, signal) : "";
}

async function isSmallTalk(words: string, signal?: AbortSignal): Promise<boolean> {
  return isChat(await ask(ROUTE_PROMPT, routeMessages(words), signal, 5, undefined, 0));
}

/** `said` is what each clip was heard as, oldest first, for the chat; `words` is all of it. */
export type VoiceHop = { decision: FrontEndDecision; audio: string; heard: string; words: string; said: string[] };

/**
 * Runs before a voice turn goes out: the speech model writes down what it heard, then either answers it
 * itself or hands the chat model the words. Null for typed turns, which go to the chat model as typed.
 */
export async function decideVoiceTurn(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal | undefined,
): Promise<VoiceHop | null> {
  const heard = lastUserText(payload.messages);
  const clips = takeAgentTurn(heard);
  const audio = clips.at(-1);
  if (!audio) {
    if (isHeardTurn(heard)) voiceTrace("agent.noClip", {});
    // Still summarized aloud: in this mode the speech model is the only voice.
    noteAgentRun({ kind: "task", task: heard });
    return null;
  }
  const marked = holdsHeardTurn(heard);
  const said: string[] = [];
  let words = marked ? "" : heard.trim();
  let smallTalk = false;
  if (await ensureVoiceAgentLoaded()) {
    try {
      if (marked) {
        for (const clip of clips) said.push(await transcribe(clip, signal));
        const all = said.filter(Boolean).join(" ");
        words = all && writeHeard(heard, all);
      }
      smallTalk = words !== "" && (await isSmallTalk(words, signal));
    } catch (error) {
      if (signal?.aborted) throw error;
      voiceTrace("agent.frontEndFailed", { message: String(error) });
    }
  }
  settleAgentTurn(clips.length);
  // No words made out: the speech model answers the clip itself. The chat model can't hear it.
  const decision: FrontEndDecision = { kind: !words || smallTalk ? "say" : "task", text: words };
  voiceTrace("agent.decision", { kind: decision.kind, text: decision.text });
  noteAgentRun({ kind: decision.kind, task: decision.text });
  if (decision.kind === "task") speakAgentAck(taskAck());
  return { decision, audio, heard, words, said };
}

export function applyVoiceHop(
  payload: OpenAIChatCompletionsRequest,
  hop: VoiceHop | null,
): OpenAIChatCompletionsRequest {
  if (!hop) return payload;
  if (hop.decision.kind === "task") {
    return { ...payload, messages: withAgentNote(withHeardTurns(payload.messages, hop.said)) };
  }
  // Small talk: the speech model answers in its own words; the agent's tools and context stay out.
  return {
    model: voiceAgentModel(),
    messages: [
      { role: "system", content: SAY_PROMPT },
      ...voiceHistory(withHeardTurns(payload.messages, hop.said).slice(0, -1)),
      { role: "user", content: hop.words || hop.heard || "(spoken request)" },
    ],
    stream: true,
    stream_options: payload.stream_options,
    cancel_id: payload.cancel_id,
    max_tokens: SAY_MAX_TOKENS,
    temperature: 0.6,
    enable_thinking: false,
    enable_tools: false,
    ...(hop.words ? {} : { audio_base64: hop.audio }),
  };
}

/** Speech over a run: only a clear stop stops it, small talk is answered, and anything else waits its turn. */
export async function agentInterject(
  task: string,
  heard: string,
  replySoFar: string,
  signal?: AbortSignal,
  audio?: string | null,
): Promise<InterjectDecision> {
  let words = isHeardTurn(heard) ? "" : heard.trim();
  try {
    words = await wordsOf(heard, audio, signal);
    if (!words) return { kind: "say", text: "Sorry, I didn't catch that." };
    if (isBackchannel(words)) return { kind: "ignore" };
    if (wantsStop(words)) return { kind: "stop" };
    if (!(await isSmallTalk(words, signal))) return { kind: "queue", text: words };
    const progress = replySoFar.trim() ? `\nWhat you have written so far: ${replySoFar.trim().slice(-600)}` : "";
    const said = await ask(
      `${BUSY_PROMPT}\n\nTask: ${task || "(unknown)"}${progress}`,
      [{ role: "user", content: words }],
      signal,
      80,
    );
    return { kind: "say", text: said.trim() || "I'm still working on it." };
  } catch (error) {
    voiceTrace("agent.interjectFailed", { message: String(error) });
    if (!words) return { kind: "say", text: "Sorry, I didn't catch that." };
    return wantsStop(words) ? { kind: "stop" } : { kind: "queue", text: words };
  }
}

/** What to say for a finished reply, in the chat model's words; the speech model writes it when that one is remote. */
export async function spokenSummary(task: string, reply: string, signal?: AbortSignal): Promise<string> {
  const chatModel = useChatRuntimeStore.getState().params.checkpoint;
  const local = Boolean(chatModel) && !isExternalModelId(chatModel);
  const messages: OpenAIChatMessage[] = [{ role: "user", content: summaryInput(task, reply) }];
  const text = await ask(SUMMARY_PROMPT, messages, signal, 160, undefined, 0.3, local ? chatModel : undefined);
  return text.trim();
}
