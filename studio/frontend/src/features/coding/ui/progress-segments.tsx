// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";

type SegmentState = "done" | "active" | "todo";

const tint: Record<SegmentState, string> = {
  done: "bg-primary",
  active: "bg-coding-progress-active",
  todo: "bg-coding-rule",
};

/** Step progress as short bars, 12px in strips and 22px (`wide`) in the plan panel. With `active`, the segment after the last done one is under way. */
export function ProgressSegments({
  total,
  done,
  active,
  label,
  wide = false,
}: {
  total: number;
  done: number;
  active: boolean;
  /** Spoken progress, e.g. "1 of 4 checks met". */
  label: string;
  wide?: boolean;
}) {
  const finished = Math.min(Math.max(done, 0), total);
  const states = Array.from(
    { length: Math.max(total, 0) },
    (_, index): SegmentState => {
      if (index < finished) return "done";
      return active && index === finished ? "active" : "todo";
    },
  );
  return (
    <span
      role="img"
      aria-label={label}
      className={cn("flex shrink-0", wide ? "gap-0.75" : "gap-0.5")}
    >
      {states.map((state, index) => (
        <span
          // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional.
          key={index}
          data-state={state}
          className={cn(
            "h-1 rounded-[2px]",
            wide ? "w-5.5" : "w-3",
            tint[state],
          )}
        />
      ))}
    </span>
  );
}
