// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { X } from "lucide-react";

/** A failed action stays beside its control until the next attempt or dismissal. */
export function InlineFeedback({
  message,
  retry,
  dismiss,
}: {
  message: string;
  retry?: () => void;
  dismiss: () => void;
}) {
  return (
    <div className="flex min-w-0 items-start gap-1 px-2 py-1 text-xs text-muted-foreground">
      <span role="alert" className="max-h-24 min-w-0 flex-1 overflow-y-auto pt-1 whitespace-pre-line break-words">
        {message}
      </span>
      {retry && (
        <button
          type="button"
          className="shrink-0 rounded-md px-2 py-1 font-medium text-foreground hover:bg-accent"
          onClick={() => { dismiss(); retry(); }}
        >
          Retry
        </button>
      )}
      <button
        type="button"
        aria-label="Dismiss message"
        className="grid size-6 shrink-0 place-items-center rounded-md hover:bg-accent hover:text-foreground"
        onClick={dismiss}
      >
        <X className="size-3.5" aria-hidden />
      </button>
    </div>
  );
}
