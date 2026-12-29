// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Voice agent mode: a speech model (LFM3-Omni) hears the user and talks, the chat model does the work.
// Pure: prompts, the marker parsers and the per-turn hand-off state. Requests live in voice-agent-client.ts.

export const VOICE_AGENT_DEFAULT_MODEL = "LiquidAI/LFM3-Omni-2B";

// Small single-purpose requests: asked to transcribe, sort and answer at once, LFM3-Omni sorted small talk as
// work and said STOP to anything spoken over a run.

/** LFM3's own transcription instruction (its model card); a free-form one gets answered instead of written down. */
export function transcribePrompt(language: string): string {
  let name: string | undefined;
  try {
    name = language && language !== "auto" ? new Intl.DisplayNames(["en"], { type: "language" }).of(language) : undefined;
  } catch {
    // Not a language tag: let the model tell.
  }
  return name ? `Perform ASR in ${name}.` : "Perform ASR.";
}

export const ROUTE_PROMPT =
  "Decide what the user's message is. Reply with one word. " +
  "WORK: it asks for code, files, a command, the web, or a change to earlier work. " +
  "CHAT: it is a greeting, thanks, small talk, or a simple question.";

const ROUTE_EXAMPLES: readonly [string, "WORK" | "CHAT"][] = [
  ["Hi there!", "CHAT"],
  ["Fix the failing test in utils.py", "WORK"],
  ["Thank you!", "CHAT"],
  ["Search the web for flights to Tokyo", "WORK"],
  ["Make it shorter", "WORK"],
  ["Who wrote Hamlet?", "CHAT"],
];

export function routeMessages(words: string): { role: "user" | "assistant"; content: string }[] {
  return [
    ...ROUTE_EXAMPLES.flatMap(([user, answer]) => [
      { role: "user" as const, content: user },
      { role: "assistant" as const, content: answer },
    ]),
    { role: "user", content: words },
  ];
}

/** Anything but a clear CHAT is work: a request must never be dropped. */
export function isChat(reply: string): boolean {
  return /^\W*CHAT\b/i.test(reply);
}

// One assistant to the user: the voice speaks as the one doing the work, never about "the agent".
export const BUSY_PROMPT =
  "You are a coding assistant, still working on the task below, and the user just spoke to you. " +
  "Answer in one short spoken sentence, in the first person. Never say the work is finished.";

export const SAY_PROMPT =
  "You are a friendly coding assistant talking with the user. Answer in one or two short spoken sentences.";

export const SUMMARY_PROMPT =
  "You are a coding assistant and you just finished the work below. In one to three short spoken sentences, tell the user what you did and what came of it. " +
  "Speak in the first person, as in 'I fixed it'. Never mention an agent. Never read code, commands or long paths aloud; say the answer is in the chat instead.";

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

const STOP_WORDS =
  /^\W*(?:(?:ok(?:ay)?|no|hey|wait|please|just|can you|could you)\b\W*)*(?:stop|cancel|abort|halt|never ?mind|forget it)\b/i;

/** Read from the words, not asked of the model: a wrong answer would throw the work away. */
export function wantsStop(words: string): boolean {
  return STOP_WORDS.test(words);
}

const ACKS = ["Okay, I'm on it.", "Sure, working on that now.", "Got it, give me a moment."] as const;

/** Said as the work starts. Fixed: the speech model's own line claimed the work was already done. */
export function taskAck(random: () => number = Math.random): string {
  return ACKS[Math.floor(random() * ACKS.length) % ACKS.length];
}

const SUMMARY_REPLY_CHARS = 4000;

export function summaryInput(task: string, reply: string): string {
  const body = reply
    .replace(/```[\s\S]*?(?:```|$)/g, "[code]")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  const clipped = body.length > SUMMARY_REPLY_CHARS ? `${body.slice(0, SUMMARY_REPLY_CHARS)}...` : body;
  return `Task: ${task}\n\nYour answer in the chat:\n${clipped || "(no answer text)"}`;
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

let sayAck: ((text: string) => void) | null = null;

export function registerAgentAck(say: ((text: string) => void) | null): void {
  sayAck = say;
}

export function speakAgentAck(text: string): void {
  sayAck?.(text);
}

/** The agent's reply is summarized, not read: only a handed-off turn is. */
export function summarizesReply(run: AgentRun | null): boolean {
  return run?.kind === "task";
}
