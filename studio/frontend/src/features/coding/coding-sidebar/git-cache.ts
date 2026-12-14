// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CodingChatGit } from "../types.ts";

/** A reading this young is reused. */
const GIT_FRESH_MS = 60_000;

/** Branch summaries for the chat rows on screen: one request per chat at a
 * time, reused for a minute, read again when the chat stops running. */
export function createChatGitCache(
  read: (id: string) => Promise<CodingChatGit | null>,
  now: () => number = Date.now,
) {
  const readAt = new Map<string, number>();
  const reading = new Set<string>();
  const readAgain = new Set<string>();
  const running = new Map<string, boolean>();
  const listeners = new Set<() => void>();
  let snapshot: Readonly<Record<string, CodingChatGit | null>> = {};

  function load(id: string) {
    reading.add(id);
    void read(id)
      .catch(() => null)
      .then((git) => {
        reading.delete(id);
        readAt.set(id, now());
        snapshot = { ...snapshot, [id]: git };
        for (const listener of listeners) listener();
        if (readAgain.delete(id)) load(id);
      });
  }

  return {
    /** A row is on screen; `isRunning` is its chat's current activity. */
    want(id: string, isRunning: boolean) {
      const stopped = running.get(id) === true && !isRunning;
      running.set(id, isRunning);
      if (reading.has(id)) {
        if (stopped) readAgain.add(id);
        return;
      }
      const at = readAt.get(id);
      if (stopped || at === undefined || now() - at >= GIT_FRESH_MS) load(id);
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot: () => snapshot,
  };
}
