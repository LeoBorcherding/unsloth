// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { loadFailureToastParts, showLoadFailure } from "@/features/chat";
import { viewLogsAction } from "@/features/settings";
import { dismissLoadFailureToasts } from "@/lib/load-failure-toasts";
import type { NativeState } from "./run-types";

/** One toast for a failed load, whoever asked for it. */
const TOAST_ID = "code-load-failure";

export function showCodeLoadFailure(error: unknown, isGguf = true): void {
  const message = error instanceof Error ? error.message : "";
  showLoadFailure(error, {
    isGguf,
    toastId: TOAST_ID,
    // The agent's copy of the error has its log path removed.
    fallbackAction: message.includes("llama-server output:")
      ? viewLogsAction("llama-server")
      : undefined,
  });
}

/** The backend puts this before Chat's own words when a sent message's model doesn't load. */
const PREFIX = "Studio couldn't load the model: ";

const chatWords = (message: string | null) =>
  message?.startsWith(PREFIX)
    ? message.slice(PREFIX.length)
    : (message ?? "The local model needs attention.");

/** Why the model didn't load, without the log the toast leads to. */
export const loadFailureReason = (message: string | null) =>
  loadFailureToastParts(chatWords(message)).summary;

/** Tells once about a load that fails while its chat is open. A chat reopened
 * later shows the failure under its message instead. */
export function useLoadFailureToast(native: NativeState | null) {
  const preparation = native?.execution_preparation ?? null;
  const known = Boolean(native);
  const phase = preparation?.phase ?? null;
  const request = preparation?.request_id ?? null;
  const message = preparation?.message ?? null;
  const before = useRef<{ phase: typeof phase; request: typeof request } | null>(null);
  useEffect(() => {
    if (!known) return;
    const last = before.current;
    before.current = { phase, request };
    if (!last) return;
    if (phase === "failed" && (last.phase !== phase || last.request !== request))
      showCodeLoadFailure(new Error(chatWords(message)));
    else if (phase === null && last.phase === "loading") dismissLoadFailureToasts();
  }, [known, phase, request, message]);
}
