// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Longer than the detector takes to call a pause a false alarm.
export const DROP_CLIP_AFTER_PAUSE_MS = 400;

/** The NPU answers one request at a time, so what the user says over a reply would wait for its clip:
 * none is asked for while paused, and one dropped for the pause is asked for again on resume. */
export async function clipAroundPause<T>(
  reply: { live: () => boolean; paused: () => boolean; signal: () => AbortSignal | undefined },
  request: () => Promise<T>,
): Promise<T | null> {
  for (;;) {
    while (reply.live() && reply.paused()) await new Promise((r) => setTimeout(r, 40));
    if (!reply.live()) return null;
    const signal = reply.signal();
    try {
      return await request();
    } catch (error) {
      if (!signal?.aborted || !reply.live()) throw error;
    }
  }
}
