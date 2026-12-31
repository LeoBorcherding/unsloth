// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { RunningState } from "../lib/gpu-memory-notice";

/** Replies Code is writing, reported by Code since Chat does not load it. */
export const useCodeReplies = create<RunningState>(() => ({ runningByThreadId: {} }));

export function reportCodeReply(source: string, running: boolean) {
  const { runningByThreadId } = useCodeReplies.getState();
  if (Boolean(runningByThreadId[source]) === running) return;
  useCodeReplies.setState({ runningByThreadId: { ...runningByThreadId, [source]: running } });
}
