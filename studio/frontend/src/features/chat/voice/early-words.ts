// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Write = (audio: string, signal: AbortSignal, onText: (text: string) => void) => Promise<string>;
type Entry = { words: Promise<string>; soFar: string; hear: Set<(text: string) => void>; abort: AbortController };

const KEEP = 4;

/** Clips being written down, by their exact audio, so a pause can start the work and the sent turn picks it up. */
export function createEarlyWords(write: Write) {
  const entries = new Map<string, Entry>();
  const drop = (audio: string, entry: Entry) => {
    if (entries.get(audio) === entry) entries.delete(audio);
  };
  const begin = (audio: string): Entry => {
    const running = entries.get(audio);
    if (running) return running;
    const entry: Entry = { words: Promise.resolve(""), soFar: "", hear: new Set(), abort: new AbortController() };
    entry.words = write(audio, entry.abort.signal, (text) => {
      entry.soFar = text;
      for (const hear of entry.hear) hear(text);
    });
    entry.words.catch(() => drop(audio, entry));
    entries.set(audio, entry);
    if (entries.size > KEEP) {
      const [oldest, stale] = entries.entries().next().value!;
      stale.abort.abort();
      entries.delete(oldest);
    }
    return entry;
  };
  const follow = async (entry: Entry, signal?: AbortSignal, onText?: (text: string) => void): Promise<string> => {
    signal?.throwIfAborted();
    if (onText) {
      entry.hear.add(onText);
      if (entry.soFar) onText(entry.soFar);
    }
    let stop = () => {};
    // A cut run stops waiting; the words are still wanted by the run that replaces it.
    const cut = new Promise<never>((_, reject) => {
      stop = () => reject(signal?.reason);
      signal?.addEventListener("abort", stop, { once: true });
    });
    try {
      return await Promise.race([entry.words, cut]);
    } finally {
      signal?.removeEventListener("abort", stop);
      if (onText) entry.hear.delete(onText);
    }
  };
  return {
    /** Starts on a clip that may still grow; the returned call drops it. */
    start(audio: string): () => void {
      const entry = begin(audio);
      return () => {
        entry.abort.abort();
        drop(audio, entry);
      };
    },
    has: (audio: string): boolean => entries.has(audio),
    async words(audio: string, signal?: AbortSignal, onText?: (text: string) => void): Promise<string> {
      const early = entries.get(audio);
      if (early) {
        try {
          return await follow(early, signal, onText);
        } catch (error) {
          if (signal?.aborted) throw error;
        }
      }
      return follow(begin(audio), signal, onText);
    },
  };
}
