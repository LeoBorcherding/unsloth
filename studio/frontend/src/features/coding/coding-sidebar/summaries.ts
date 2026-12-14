// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { codingRequest } from "../api";
import { consumeCodingEvents } from "../events";
import { type Activities, applySummaryEvent } from "./activity";

/** What every chat this Mimir process has open is doing, by conversation ID. */
export const useChatSummaries = create<{ activity: Activities }>(() => ({
  activity: {},
}));

const pause = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });

/** One stream for the whole list; while it is down no status is claimed. */
export async function watchChatSummaries(signal: AbortSignal) {
  const publish = (activity: Activities) =>
    useChatSummaries.setState({ activity });
  let delay = 1000;
  while (!signal.aborted) {
    try {
      const response = await codingRequest("/summaries", {
        signal,
        headers: { Accept: "text/event-stream" },
      });
      if (response.body)
        await consumeCodingEvents(response.body, signal, (view) => {
          delay = 1000;
          publish(
            applySummaryEvent(
              useChatSummaries.getState().activity,
              (view as { event?: unknown } | null)?.event,
            ),
          );
        });
    } catch {
      // Reconnects below; a stopped Coding runtime refuses until it is restarted.
    }
    publish({});
    if (signal.aborted) return;
    await pause(delay, signal);
    delay = Math.min(delay * 2, 30_000);
  }
}
