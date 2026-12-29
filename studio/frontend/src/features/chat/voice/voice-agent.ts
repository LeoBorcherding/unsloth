// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Voice agent mode: a speech model (LFM3-Omni) hears the user and talks, the chat model does the work.
// Pure: prompts, the marker parsers and the per-turn hand-off state. Requests live in voice-agent-client.ts.

import { isHeardTurn } from "./heard-turn.ts";

export const VOICE_AGENT_DEFAULT_MODEL = "LiquidAI/LFM3-Omni-2B";

// No transcriber runs in this mode: HEARD is the speech model's own transcript, the fallback when it gives no marker.
export const FRONT_END_PROMPT = [
  "You are the voice front end of a coding agent. You hear the user; the agent reads files, runs code and searches the web.",
  "First write HEARD: <the user's words, as said>. Then answer with exactly one line:",
  "TASK: <the user's request as one clear instruction for the agent>",
  "SAY: <a one or two sentence spoken answer>",
  "Use SAY only for small talk, greetings or a question you can answer without tools. Anything that needs code, files, the web or the earlier work is a TASK.",
].join("\n");

export const INTERJECT_PROMPT = [
  "You are the voice front end of a coding agent that is still working on the task below. The user just spoke.",
  "First write HEARD: <the user's words, as said>. Then answer with exactly one line:",
  "STOP (only if the user wants the agent stopped or cancelled)",
  "QUEUE: <a follow-up instruction for the agent to do after this task>",
  "SAY: <a one sentence spoken reply, such as how the work is going>",
].join("\n");

export const SAY_PROMPT = "You are a friendly voice assistant. Answer in one or two short spoken sentences.";

export const SUMMARY_PROMPT =
  "You are the voice of a coding agent. In one to three short spoken sentences, tell the user what the agent did and what came of it. " +
  "Never read code, commands or long paths aloud; say the answer is in the chat instead.";

// Appended to the chat model's instructions on a handed-off turn.
export const AGENT_NOTE =
  "This request was spoken and relayed by a voice assistant. Do the work with your tools as usual; " +
  "your answer stays in the chat and the assistant summarizes it aloud, so end with a plain one-line result.";

// Set once the speech model answers: until then (or if it won't fit) the picked voice keeps speaking.
let ready = false;

export function setVoiceAgentReady(value: boolean): void {
  ready = value;
}

export function voiceAgentReady(): boolean {
  return ready;
}

export type FrontEndDecision = { kind: "task" | "say"; text: string };
export type InterjectDecision = { kind: "stop" } | { kind: "queue" | "say"; text: string };

const MARKER = /^\s*[*_`>#-]*\s*(TASK|SAY|QUEUE|STOP)\b\s*[*_`]*\s*[:-]?\s*[*_`]*\s*/i;
const STOP_WORDS = /^\s*(?:please\s+)?(?:stop|cancel|abort|halt|never ?mind|forget it)\b/i;

function markedLine(reply: string): { marker: string; text: string } | null {
  for (const line of reply.split(/\r?\n/)) {
    const m = MARKER.exec(line);
    if (m) return { marker: m[1].toUpperCase(), text: line.slice(m[0].length).replace(/[*_`]+$/, "").trim() };
  }
  return null;
}

const HEARD_LINE = /^\s*[*_`>#-]*\s*HEARD\b\s*[*_`]*\s*[:-]?\s*[*_`]*\s*(.*)$/im;

/** The user's words: the transcript when one was taken, else the speech model's own HEARD line. */
export function heardWords(reply: string, heard: string): string {
  if (!isHeardTurn(heard)) return heard.trim();
  return HEARD_LINE.exec(reply)?.[1]?.replace(/[*_`]+$/, "").trim() ?? "";
}

/** A missing or empty marker hands the user's own words to the agent: work is never dropped. */
export function parseFrontEnd(reply: string, heard: string): FrontEndDecision {
  const line = markedLine(reply);
  if (line?.marker === "SAY" && line.text) return { kind: "say", text: line.text };
  if (line?.marker === "TASK" && line.text) return { kind: "task", text: line.text };
  return { kind: "task", text: heardWords(reply, heard) || heard.trim() };
}

/** Barge-in keeps the agent running unless someone clearly says stop. */
export function parseInterject(reply: string, heard: string): InterjectDecision {
  const line = markedLine(reply);
  if (line?.marker === "STOP") return { kind: "stop" };
  if (line?.marker === "SAY" && line.text) return { kind: "say", text: line.text };
  if (line?.marker === "QUEUE" && line.text) return { kind: "queue", text: line.text };
  const words = heardWords(reply, heard);
  if (!words) return { kind: "say", text: "Sorry, I didn't catch that." };
  return STOP_WORDS.test(words) ? { kind: "stop" } : { kind: "queue", text: words };
}

const SUMMARY_REPLY_CHARS = 4000;

export function summaryInput(task: string, reply: string): string {
  const body = reply
    .replace(/```[\s\S]*?(?:```|$)/g, "[code]")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  const clipped = body.length > SUMMARY_REPLY_CHARS ? `${body.slice(0, SUMMARY_REPLY_CHARS)}...` : body;
  return `Task: ${task}\n\nAgent's answer:\n${clipped || "(no answer text)"}`;
}

/** Spoken when the summary request fails: the reply's opening, never its code. */
export function fallbackSummary(reply: string): string {
  const prose = reply.replace(/```[\s\S]*?(?:```|$)/g, " ").replace(/\s+/g, " ").trim();
  const sentences = prose.match(/[^.!?]+[.!?]+/g) ?? (prose ? [prose] : []);
  const said = sentences.slice(0, 2).map((x) => x.trim()).join(" ");
  return said.length > 240 ? `${said.slice(0, 237).trimEnd()}...` : said || "Done. The answer is in the chat.";
}

type Text = { role: string; content: unknown };

export function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((p): p is { type: string; text: string } => p?.type === "text" && typeof p.text === "string")
    .map((p) => p.text)
    .join("\n");
}

export function lastUserText(messages: readonly Text[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "user") return messageText(messages[i].content);
  }
  return "";
}

/** The last user turn says the task instead of the transcript; other parts (files) stay. */
export function withLastUserText<M extends Text>(messages: readonly M[], text: string): M[] {
  const out = [...messages];
  for (let i = out.length - 1; i >= 0; i--) {
    if (out[i].role !== "user") continue;
    const content = out[i].content;
    out[i] = {
      ...out[i],
      content: Array.isArray(content)
        ? [{ type: "text", text }, ...content.filter((p) => p?.type !== "text")]
        : text,
    };
    break;
  }
  return out;
}

export function withAgentNote<M extends Text>(messages: readonly M[]): M[] {
  const out = [...messages];
  const at = out.findIndex((m) => m.role === "system");
  if (at < 0) return [{ role: "system", content: AGENT_NOTE } as M, ...out];
  out[at] = { ...out[at], content: `${messageText(out[at].content)}\n\n${AGENT_NOTE}`.trim() };
  return out;
}

const HISTORY_TURNS = 6;
const HISTORY_CHARS = 600;

/** Text turns only: the speech model's template has no tool roles, and long code would crowd out the audio. */
export function voiceHistory(messages: readonly Text[]): { role: "user" | "assistant"; content: string }[] {
  return messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => ({ role: m.role as "user" | "assistant", content: messageText(m.content).trim() }))
    .filter((m) => m.content)
    .slice(-HISTORY_TURNS)
    .map((m) => ({
      ...m,
      content: m.content.length > HISTORY_CHARS ? `${m.content.slice(0, HISTORY_CHARS)}...` : m.content,
    }));
}

// The engine stashes a voice turn's audio here instead of attaching it: the chat model can't hear it.
const TURN_FRESH_MS = 60_000;
let stashed: { audio: string; text: string; at: number } | null = null;

export function stashAgentTurn(audio: string | null, text: string, now = Date.now()): void {
  stashed = audio ? { audio, text: squash(text), at: now } : null;
}

const squash = (text: string) => text.replace(/\s+/g, " ").trim();

/** The stashed audio, once, and only for the turn it was taken with. */
export function takeAgentTurn(text: string, now = Date.now()): string | null {
  const turn = stashed;
  stashed = null;
  if (!turn || now - turn.at > TURN_FRESH_MS) return null;
  // The sent message can carry more than the box did (a held fragment, a voice note), never less.
  return turn.text && squash(text).includes(turn.text) ? turn.audio : null;
}

export type AgentRun = { kind: "task" | "say"; task: string; ack?: string };
// Voice mode follows one chat at a time, so the latest voice run is the one to answer for.
let latestRun: AgentRun | null = null;

export function noteAgentRun(run: AgentRun | null): void {
  latestRun = run;
}

export function agentRun(): AgentRun | null {
  return latestRun;
}

export function takeAgentRun(): AgentRun | null {
  const run = latestRun;
  latestRun = null;
  return run;
}

/** The agent's reply is summarized, not read: only a handed-off turn is. */
export function summarizesReply(run: AgentRun | null): boolean {
  return run?.kind === "task";
}
