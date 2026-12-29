// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { holdsHeardTurn, isHeardTurn } from "./heard-turn.ts";
import { heardByTurn } from "./voice-agent.ts";

// By message, until the engine saves them: the words a spoken turn was heard as, and the line spoken for a reply.
const words = new Map<string, string>();
const spoken = new Map<string, string>();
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
  note(words, messageId, text);
}

export function noteSpokenLine(messageId: string | undefined, text: string): void {
  note(spoken, messageId, text);
}

export function heardWordsOf(messageId: string | undefined): string | null {
  return messageId ? (words.get(messageId) ?? null) : null;
}

function savedSpokenLine(metadata: unknown): string | null {
  const said = (metadata as { custom?: { voiceSaid?: unknown } } | null | undefined)?.custom?.voiceSaid;
  return typeof said === "string" && said ? said : null;
}

export function spokenLineOf(messageId: string | undefined, metadata: unknown): string | null {
  return (messageId && spoken.get(messageId)) || savedSpokenLine(metadata);
}

export function subscribeHeardWords(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

type Part = { type: string };
type MessageLike = { id?: string; content: readonly Part[] };

const isMarker = (part: Part) =>
  part.type === "text" && holdsHeardTurn((part as { text?: string }).text);

/** Each clip's words go to the message it was sent as. */
export function noteHeardClips(messages: readonly (MessageLike & { role: string })[], said: readonly string[]): void {
  const texts = messages.map((m) =>
    m.role === "user" && !heardWordsOf(m.id) ? ((m.content.find(isMarker) as { text?: string } | undefined)?.text ?? "") : "",
  );
  for (const [i, text] of heardByTurn(texts, said)) noteHeardWords(messages[i].id, text);
}

/** The message with its marker replaced by the words heard; the same object when there is nothing to replace. */
export function withHeardWords<T extends MessageLike>(message: T): T {
  const said = heardWordsOf(message.id);
  if (!said || !message.content.some(isMarker)) return message;
  return { ...message, content: message.content.map((part) => (isMarker(part) ? { ...part, text: said } : part)) };
}

/** The message as it should be saved: words over the marker, the spoken line in its metadata. */
export function withVoiceWords<T extends MessageLike & { metadata?: unknown }>(message: T): T {
  const heard = withHeardWords(message);
  const said = message.id ? spoken.get(message.id) : undefined;
  if (!said || savedSpokenLine(heard.metadata) === said) return heard;
  const metadata = (heard.metadata ?? {}) as { custom?: Record<string, unknown> };
  return { ...heard, metadata: { ...metadata, custom: { ...metadata.custom, voiceSaid: said } } };
}
