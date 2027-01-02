// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import { showReplyInterrupted } from "@/features/chat";
import { type ExternalToast, toast } from "@/lib/toast";

type Problem = {
  /** Clears the problem where it is kept, so leaving and coming back doesn't repeat it. */
  clear?: () => void;
  retry?: () => void;
  duration?: number;
};

/** What was told under an id that outlives the view, for problems every chat finds again. */
const told = new Map<string, string>();

/** Chat's toasts: what happened as the title, the rest under it. */
export function problemToastParts(message: string) {
  const [, sentence, line, rest] =
    /^(?:([^\n]*?[^\s.])\.\s+|([^\n]+)\n\s*)(\S[\s\S]*)$/.exec(message.trim()) ?? [];
  return rest
    ? { title: sentence ?? line, description: rest }
    : { title: message.trim(), description: undefined };
}

export function showProblem(id: string, message: string, { clear, retry, duration }: Problem = {}) {
  const { title, description } = problemToastParts(message);
  const options: ExternalToast = {
    id,
    description,
    duration,
    // Sonner keeps the options of the toast an id replaces.
    action: retry && { label: "Retry", onClick: () => { clear?.(); retry(); } },
    onDismiss: clear,
    onAutoClose: clear,
  };
  toast.error(title, options);
}

/** One toast for one problem. `message` is null once it is over, and undefined while that isn't known. */
export function useProblemToast(
  id: string,
  message: string | null | undefined,
  { shared = false, ...problem }: Problem & { shared?: boolean } = {},
) {
  const latest = useRef({ message, problem });
  latest.current = { message, problem };
  const shown = useRef<string | null>(null);
  useEffect(() => {
    if (message === undefined) return;
    if (!message) {
      if (shown.current === null) return;
      shown.current = null;
      told.delete(id);
      toast.dismiss(id);
      return;
    }
    if (shown.current === message) return;
    shown.current = message;
    if (shared) {
      if (told.get(id) === message) return;
      told.set(id, message);
    }
    const { clear, retry, duration } = latest.current.problem;
    showProblem(id, message, {
      // A toast taken down for a newer problem must not clear that one.
      clear: clear && (() => {
        if (latest.current.message === message) latest.current.problem.clear?.();
      }),
      retry: retry && (() => latest.current.problem.retry?.()),
      duration,
    });
  }, [id, message, shared]);
}

/** Chat's toast for a failed reply, told as it happens. A chat opened later shows only the block. */
export function useFailedReplyToast(
  live: boolean,
  completion: { request_id: string; error: string | null } | null,
  saidElsewhere: boolean,
) {
  const known = useRef<string | null | undefined>(undefined);
  const request = completion?.request_id ?? null;
  const error = completion?.error ?? null;
  useEffect(() => {
    if (!live) {
      known.current = undefined;
      return;
    }
    const before = known.current;
    known.current = request;
    if (before === undefined || before === request || !error || saidElsewhere) return;
    showReplyInterrupted(error, "code-reply");
  }, [live, request, error, saidElsewhere]);
}
