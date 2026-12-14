// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RunApi } from "./run-types.ts";
import {
  type BackgroundTerminal,
  toBackgroundTerminals,
} from "./workspace-model.ts";

export const TERMINAL_POLL_MS = 2000;

interface BackgroundTerminals {
  /** Running commands; null until the first read since someone looked. */
  terminals: BackgroundTerminal[] | null;
  /** Commands whose Stop the harness has not confirmed yet. */
  stopping: readonly string[];
}

/** The harness pushes nothing, so the list is read again while someone looks
 * at it and it can change: a run may start one, or one is still running. */
const keepPolling = (
  watched: boolean,
  runActive: boolean,
  terminals: readonly BackgroundTerminal[] | null,
) => watched && (runActive || terminals === null || terminals.length > 0);

export function createBackgroundTerminals(
  id: string,
  api: Pick<RunApi, "terminals" | "stopTerminal">,
  now: () => number = Date.now,
) {
  let state: BackgroundTerminals = { terminals: null, stopping: [] };
  const listeners = new Set<() => void>();
  let watched = false;
  let runActive = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  // A read that started before a newer read, a Stop or the end of watching is stale.
  let ticket = 0;

  const update = (patch: Partial<BackgroundTerminals>) => {
    state = { ...state, ...patch };
    for (const listener of listeners) listener();
  };
  const cancel = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    ticket++;
  };

  async function read() {
    cancel();
    if (!(watched && api.terminals)) return;
    const current = ticket;
    let terminals: BackgroundTerminal[] | null = null;
    try {
      terminals = toBackgroundTerminals(
        (await api.terminals(id)).terminals,
        now(),
      );
    } catch {
      // A failed read says nothing about the commands: the last list stays and is read again.
    }
    if (current !== ticket) return;
    if (terminals) update({ terminals });
    if (keepPolling(watched, runActive, terminals))
      timer = setTimeout(read, TERMINAL_POLL_MS);
  }

  return {
    getSnapshot: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    /** Reads now, then keeps reading while `keepPolling` holds. */
    watch(isWatched: boolean, isRunActive: boolean) {
      watched = isWatched;
      runActive = isRunActive;
      if (watched) void read();
      else {
        cancel();
        update({ terminals: null });
      }
    },
    /** The row leaves once the harness confirms the command is gone. */
    async stop(launchId: string) {
      if (!api.stopTerminal || state.stopping.includes(launchId)) return;
      update({ stopping: [...state.stopping, launchId] });
      try {
        await api.stopTerminal(id, launchId);
        update({
          terminals:
            state.terminals?.filter((row) => row.launchId !== launchId) ?? null,
        });
      } finally {
        update({
          stopping: state.stopping.filter((stopping) => stopping !== launchId),
        });
        // A read begun before the Stop could still list it; read the outcome.
        void read();
      }
    },
  };
}
