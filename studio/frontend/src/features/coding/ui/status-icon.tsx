// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Check, LoaderCircle } from "lucide-react";
import type { ReactNode } from "react";

export type StatusKind = "running" | "waiting" | "done" | "idle";

const glyphs: Record<StatusKind, ReactNode> = {
  running: (
    <LoaderCircle
      className="size-3.5 animate-spin text-nav-fg"
      strokeWidth={2.25}
    />
  ),
  waiting: (
    <span className="size-2 rounded-full bg-coding-amber shadow-[0_0_0_3px_var(--coding-amber-ring)]" />
  ),
  done: <Check className="size-3.5 text-primary" strokeWidth={2.5} />,
  idle: (
    <span className="size-[9px] rounded-full border-[1.5px] border-coding-hollow" />
  ),
};

/** A status glyph in the 16px status column; `label` names it when no text beside it does. */
export function StatusIcon({
  kind,
  label,
}: { kind: StatusKind; label?: string }) {
  return (
    <span
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className="grid size-4 shrink-0 place-items-center"
    >
      {glyphs[kind]}
    </span>
  );
}
