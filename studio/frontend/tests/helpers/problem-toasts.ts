// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Problem = { clear?: () => void; retry?: () => void; duration?: number };

/** Stands in for `problem-toast.ts` and keeps the problem each toast now tells. */
export function problemToasts() {
  const shown = new Map<string, Problem & { message: string }>();
  return {
    shown,
    module: {
      useProblemToast(id: string, message: string | null | undefined, problem: Problem = {}) {
        if (message) shown.set(id, { ...problem, message });
        else if (message !== undefined) shown.delete(id);
      },
      showProblem: (id: string, message: string, problem: Problem = {}) =>
        shown.set(id, { ...problem, message }),
      useFailedReplyToast() {},
    },
  };
}
