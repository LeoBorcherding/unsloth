// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getHfToken, hfApiToken } from "@/features/hub";
import { isExternalModelId } from "../external-providers";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useVoiceSettingsStore } from "@/features/settings";
import { silentWavBase64 } from "../utils/wav-chunks";
import { completeChat, getInferenceStatus, loadModel, streamChatCompletions } from "../api/chat-api";
import type { OpenAIChatCompletionsRequest, OpenAIChatMessage } from "../types/api";
import { createEarlyWords } from "./early-words";
import { inventedTranscript, MIN_SPEECH_MS, speechMs, tooManyWords } from "./clip-speech";
import { holdsHeardTurn, isHeardTurn, writeHeard } from "./heard-turn";
import {
  BUSY_PROMPT,
  SAY_PROMPT,
  SUMMARY_PROMPT,
  type FrontEndDecision,
  type InterjectDecision,
  lastUserText,
  messageText,
  noteAgentRun,
  setVoiceAgentReady,
  speakAgentAck,
  summaryInput,
  takeAgentTurn,
  partialTranscript,
  plainTranscript,
  settleAgentTurn,
  withHeardTurns,
  taskAck,
  transcribePrompt,
  voiceAgentReady,
  voiceHistory,
  takeRedirectedTask,
  withAgentNote,
  withoutNotes,
  withRedirectedTask,
} from "./voice-agent";
import { asksUser, isSocial, overWork, wantsAck } from "./voice-turn-rules";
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
const NO_WORDS = "(The user made a sound but no words were made out. Say briefly that you didn't catch that.)";

const WAV_HEADER_BYTES = 44;
// 16 kHz mono 16-bit, as turn-audio writes it.
const clipMs = (audio: string) => Math.round(((audio.length * 3) / 4 - WAV_HEADER_BYTES) / 32);

async function writeDown(audio: string, signal: AbortSignal, onText: (text: string) => void): Promise<string> {
  const at = performance.now();
  let text = "";
  let firstMs: number | null = null;
  // Given a clip with no words, the speech model makes some up ("Please transcribe this audio.").
  const loudMs = speechMs(audio);
  if (loudMs < MIN_SPEECH_MS) {
    voiceTrace("agent.noSpeech", { clipMs: clipMs(audio), loudMs });
    return "";
  }
  // Asking for a model that was unloaded meanwhile could swap the chat model out.
  if (!(await voiceAgentServing(signal))) throw new Error("The voice agent is not loaded.");
  const stream = streamChatCompletions(
    {
      model: voiceAgentModel(),
      messages: [
        { role: "system", content: transcribePrompt(useVoiceSettingsStore.getState().dictationLanguage) },
        { role: "user", content: "" },
      ],
      stream: true,
      max_tokens: 400,
      temperature: 0,
      enable_thinking: false,
      enable_tools: false,
      tool_choice: "none",
      enabled_tools: [],
      audio_base64: audio,
    },
    signal,
  );
  const ms = clipMs(audio);
  for await (const chunk of stream) {
    const more = chunk.choices?.[0]?.delta?.content;
    if (typeof more !== "string" || !more) continue;
    firstMs ??= Math.round(performance.now() - at);
    text += more;
    // Answering instead of writing down: stop before it reaches the chat as the user's words.
    if (tooManyWords(text, ms)) break;
    const shown = partialTranscript(text);
    if (shown && !inventedTranscript(shown, ms)) onText(shown);
  }
  const words = plainTranscript(text);
  const invented = inventedTranscript(words, ms);
  voiceTrace("agent.wroteDown", { clipMs: ms, loudMs, firstMs, ms: Math.round(performance.now() - at), invented });
  return invented ? "" : words;
}

const early = createEarlyWords(writeDown);

/** Called at a pause, before the turn is known to be over; the returned call drops the work. */
export function hearAhead(audio: string): (() => void) | null {
  return voiceAgentReady() ? early.start(audio) : null;
}

async function transcribe(audio: string, signal?: AbortSignal, onText?: (text: string) => void): Promise<string> {
  const ahead = early.has(audio);
  const at = performance.now();
  const words = await early.words(audio, signal, onText);
  voiceTrace("agent.heard", { ahead, waitedMs: Math.round(performance.now() - at), clipMs: clipMs(audio) });
  return words;
}

/** The user's words: a transcript when one was taken, else the speech model's own. */
export async function wordsOf(heard: string, audio: string | null | undefined, signal?: AbortSignal): Promise<string> {
  if (!isHeardTurn(heard)) return heard.trim();
  return audio ? transcribe(audio, signal) : "";
}

/** `said` is what each clip was heard as, oldest first, for the chat; `words` is all of it. */
export type VoiceHop = { decision: FrontEndDecision; audio: string; heard: string; words: string; said: string[]; redirected: string | null };

/**
 * Runs before a voice turn goes out: the speech model writes down what it heard, then either answers it
 * itself or hands the chat model the words. Null for typed turns, which go to the chat model as typed.
 */
export async function decideVoiceTurn(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal | undefined,
  onWords?: (said: string[]) => void,
): Promise<VoiceHop | null> {
  const heard = withoutNotes(lastUserText(payload.messages));
  const clips = takeAgentTurn(heard);
  const redirected = takeRedirectedTask();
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
  if (await ensureVoiceAgentLoaded()) {
    try {
      if (marked) {
        for (const [i, clip] of clips.entries()) {
          const sofar = (text: string) => onWords?.(clips.map((_, n) => said[n] ?? (n === i ? text : "")));
          said.push(await transcribe(clip, signal, sofar));
        }
        const all = said.filter(Boolean).join(" ");
        words = all && writeHeard(heard, all);
      }
    } catch (error) {
      if (signal?.aborted) throw error;
      voiceTrace("agent.frontEndFailed", { message: String(error) });
    }
  }
  settleAgentTurn(clips.length);
  // Thanks after a question may be its answer, so the chat model gets that too.
  const asked = asksUser(messageText(payload.messages.filter((m) => m.role === "assistant").at(-1)?.content));
  // No words made out: the speech model answers the clip itself. The chat model can't hear it.
  const decision: FrontEndDecision = { kind: !words || (isSocial(words) && !asked) ? "say" : "task", text: words };
  voiceTrace("agent.decision", { kind: decision.kind, text: decision.text });
  noteAgentRun({ kind: decision.kind, task: decision.text });
  if (decision.kind === "task" && wantsAck(words)) speakAgentAck(taskAck());
  return { decision, audio, heard, words, said, redirected };
}

export function applyVoiceHop(
  payload: OpenAIChatCompletionsRequest,
  hop: VoiceHop | null,
): OpenAIChatCompletionsRequest {
  if (!hop) return payload;
  if (hop.decision.kind === "task") {
    return { ...payload, messages: withAgentNote(withRedirectedTask(withHeardTurns(payload.messages, hop.said), hop.redirected)) };
  }
  // Small talk: the speech model answers in its own words; the agent's tools and context stay out.
  return {
    model: voiceAgentModel(),
    messages: [
      { role: "system", content: SAY_PROMPT },
      ...voiceHistory(withHeardTurns(payload.messages, hop.said).slice(0, -1)),
      { role: "user", content: hop.words || NO_WORDS },
    ],
    stream: true,
    stream_options: payload.stream_options,
    cancel_id: payload.cancel_id,
    max_tokens: SAY_MAX_TOKENS,
    temperature: 0.6,
    enable_thinking: false,
    enable_tools: false,
  };
}

/** Speech over a run: a bare stop stops it, a correction restarts it, a status question is answered, the rest waits its turn. */
export async function agentInterject(
  task: string,
  heard: string,
  replySoFar: string,
  aloud: string,
  audio?: string | null,
  signal?: AbortSignal,
): Promise<InterjectDecision> {
  let words: string;
  try {
    words = await wordsOf(heard, audio, signal);
  } catch (error) {
    voiceTrace("agent.interjectFailed", { message: String(error) });
    words = "";
  }
  if (!words) return { kind: "say", text: "Sorry, I didn't catch that.", heard: "" };
  const action = overWork(words, aloud);
  if (action === "queue" || action === "redirect") return { kind: action, text: words };
  if (action !== "say") return { kind: action };
  const progress = replySoFar.trim() ? `\nWhat you have written so far: ${replySoFar.trim().slice(-600)}` : "";
  const said = await ask(
    `${BUSY_PROMPT}\n\nTask: ${task || "(unknown)"}${progress}`,
    [{ role: "user", content: words }],
    signal,
    80,
  ).catch(() => "");
  return { kind: "say", text: said.trim() || "I'm still working on it.", heard: words };
}

/** What to say for a finished reply, in the chat model's words; the speech model writes it when that one is remote. */
export async function spokenSummary(task: string, reply: string, signal?: AbortSignal): Promise<string> {
  const chatModel = useChatRuntimeStore.getState().params.checkpoint;
  const local = Boolean(chatModel) && !isExternalModelId(chatModel);
  const messages: OpenAIChatMessage[] = [{ role: "user", content: summaryInput(task, reply) }];
  const text = await ask(SUMMARY_PROMPT, messages, signal, 160, undefined, 0.3, local ? chatModel : undefined);
  return text.trim();
}
