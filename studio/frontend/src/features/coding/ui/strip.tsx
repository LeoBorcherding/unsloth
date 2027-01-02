// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

export type StripTone = "neutral" | "amber";

const tones: Record<StripTone, { frame: string; icon: string; label: string }> =
  {
    neutral: {
      frame: "coding-glass-panel border-coding-border bg-coding-strip",
      icon: "text-nav-fg",
      label: "text-foreground",
    },
    amber: {
      frame: "border-coding-amber-border bg-coding-amber-tint",
      icon: "text-coding-amber-icon",
      label: "text-coding-amber-text",
    },
  };

/** The 40px bar docked above the composer for a goal or a plan. The icon inherits the tone's colour. */
export function Strip({
  tone,
  icon,
  label,
  body,
  trailing,
}: {
  tone: StripTone;
  icon: ReactNode;
  label: string;
  body: string | null;
  trailing?: ReactNode;
}) {
  const style = tones[tone];
  return (
    <div
      className={cn(
        "flex h-10 min-w-0 shrink-0 items-center gap-2.5 rounded-[14px] border pr-1.5 pl-3 font-heading @max-[360px]:gap-1.5",
        style.frame,
      )}
    >
      <span
        className={cn(
          "grid shrink-0 place-items-center [&>svg]:size-3.5",
          style.icon,
        )}
      >
        {icon}
      </span>
      <span
        className={cn(
          "shrink-0 whitespace-nowrap text-ui-12p5 font-semibold",
          style.label,
        )}
      >
        {label}
      </span>
      <span className="min-w-0 flex-1 truncate text-ui-13 text-nav-fg">
        {body}
      </span>
      {trailing}
    </div>
  );
}
