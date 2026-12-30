// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { holdsHeardTurn, isHeardTurn } from "./heard-turn.ts";
import { heardByTurn } from "./voice-agent.ts";

// By message, until the engine saves them: the words a spoken turn was heard as, and the line spoken for a reply.
const words = new Map<string, string>();
// Still being written down: shown as they come, never saved or sent.
const writing = new Map<string, string>();
const spoken = new Map<string, string>();
/** Said back and forth while a reply was being written: never messages of their own. */
export type VoiceAside = { heard: string; said: string };
const asides = new Map<string, readonly VoiceAside[]>();
const listeners = new Set<() => void>();
const KEEP = 200;

function note(store: Map<string, string>, messageId: string | undefined, text: string): void {
  const said = text.trim();
  if (!messageId || !said || isHeardTurn(said)) return;
  store.delete(messageId);
  store.set(messageId, said);
  if (store.size > KEEP) store.delete(store.keys().next().value!);
  for (const listener of listeners) listener();
}

export function noteHeardWords(messageId: string | undefined, text: string): void {
  if (messageId) writing.delete(messageId);
  note(words, messageId, text);
}

export function noteSpokenLine(messageId: string | undefined, text: string): void {
  note(spoken, messageId, text);
}

export function heardWordsOf(messageId: string | undefined): string | null {
  return messageId ? (words.get(messageId) ?? null) : null;
}

/** What the chat shows for a spoken turn: its words, or as many as are written down yet. */
export function shownWordsOf(messageId: string | undefined): string | null {
  return heardWordsOf(messageId) ?? ((messageId && writing.get(messageId)) || null);
}

function savedSpokenLine(metadata: unknown): string | null {
  const said = (metadata as { custom?: { voiceSaid?: unknown } } | null | undefined)?.custom?.voiceSaid;
  return typeof said === "string" && said ? said : null;
}

export function spokenLineOf(messageId: string | undefined, metadata: unknown): string | null {
  return (messageId && spoken.get(messageId)) || savedSpokenLine(metadata);
}

const NO_ASIDES: readonly VoiceAside[] = [];

function savedAsides(metadata: unknown): readonly VoiceAside[] {
  const saved = (metadata as { custom?: { voiceAsides?: unknown } } | null | undefined)?.custom?.voiceAsides;
  const ok =
    Array.isArray(saved) && saved.every((a) => typeof a?.heard === "string" && typeof a?.said === "string");
  return ok ? saved : NO_ASIDES;
}

export function noteVoiceAside(messageId: string | undefined, metadata: unknown, aside: VoiceAside): void {
  if (!messageId || !aside.said.trim()) return;
  const all = [...voiceAsidesOf(messageId, metadata), aside];
  asides.delete(messageId);
  asides.set(messageId, all);
  if (asides.size > KEEP) asides.delete(asides.keys().next().value!);
  for (const listener of listeners) listener();
}

export function voiceAsidesOf(messageId: string | undefined, metadata: unknown): readonly VoiceAside[] {
  return (messageId && asides.get(messageId)) || savedAsides(metadata);
}

const quoted = (text: string) => `"${text.replace(/\s+/g, " ").replace(/\[/g, "(").replace(/\]/g, ")").trim()}"`;

/** Tells the chat model what the voice said for its last reply: only the written answer is in the history. */
export function aloudNote(message: MessageLike & { metadata?: unknown }): string | null {
  const said = spokenLineOf(message.id, message.metadata);
  const parts = voiceAsidesOf(message.id, message.metadata).map((a) =>
    a.heard ? `while you worked I said ${quoted(a.heard)} and you answered ${quoted(a.said)}` : `you said ${quoted(a.said)}`,
  );
  const written = message.content.map((part) => (part.type === "text" ? (part as { text?: string }).text : "")).join(" ");
  if (said && quoted(said) !== quoted(written)) parts.push(`your reply was given as ${quoted(said)}`);
  return parts.length ? `[Aloud, ${parts.join("; ")}.]` : null;
}

export function subscribeHeardWords(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

type Part = { type: string };
type MessageLike = { id?: string; content: readonly Part[] };

const isMarker = (part: Part) =>
  part.type === "text" && holdsHeardTurn((part as { text?: string }).text);

type Turn = MessageLike & { role: string };

function clipTurns(messages: readonly Turn[], said: readonly string[]): Map<number, string> {
  const texts = messages.map((m) =>
    m.role === "user" && !heardWordsOf(m.id) ? ((m.content.find(isMarker) as { text?: string } | undefined)?.text ?? "") : "",
  );
  return heardByTurn(texts, said);
}

/** Each clip's words go to the message it was sent as. */
export function noteHeardClips(messages: readonly Turn[], said: readonly string[]): void {
  for (const [i, text] of clipTurns(messages, said)) noteHeardWords(messages[i].id, text);
}

/** The same for words still being written down; null when that ended without any. */
export function noteWritingClips(messages: readonly Turn[], said: readonly string[] | null): void {
  if (said) {
    for (const [i, text] of clipTurns(messages, said)) {
      const id = messages[i].id;
      if (id) writing.set(id, text);
    }
  } else {
    for (const message of messages) if (message.id) writing.delete(message.id);
  }
  for (const listener of listeners) listener();
}

/** The message with its marker replaced by the words heard; the same object when there is nothing to replace. */
export function withHeardWords<T extends MessageLike>(message: T): T {
  const said = heardWordsOf(message.id);
  if (!said || !message.content.some(isMarker)) return message;
  return { ...message, content: message.content.map((part) => (isMarker(part) ? { ...part, text: said } : part)) };
}

/** The message as it should be saved: words over the marker, what the voice said in its metadata. */
export function withVoiceWords<T extends MessageLike & { metadata?: unknown }>(message: T): T {
  const heard = withHeardWords(message);
  const said = message.id ? spoken.get(message.id) : undefined;
  const exchanged = message.id ? asides.get(message.id) : undefined;
  const add = {
    ...(said && savedSpokenLine(heard.metadata) !== said ? { voiceSaid: said } : {}),
    ...(exchanged && exchanged.length !== savedAsides(heard.metadata).length ? { voiceAsides: exchanged } : {}),
  };
  if (!Object.keys(add).length) return heard;
  const metadata = (heard.metadata ?? {}) as { custom?: Record<string, unknown> };
  return { ...heard, metadata: { ...metadata, custom: { ...metadata.custom, ...add } } };
}
