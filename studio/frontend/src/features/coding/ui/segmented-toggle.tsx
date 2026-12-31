// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

const sizes = {
  // Inline in the file viewer header: File / Diff.
  sm: "h-5.5 px-2.25 text-ui-11p5",
  // Across the file tree: All / Changed · n.
  md: "h-6 px-2.25 text-ui-12",
  // Across a popover: Comfortable / Compact.
  lg: "h-6.5 px-2.25 text-ui-12p5",
} as const;

/** A grey track of pressed-state buttons. `sm` fits its labels; the larger sizes split the width evenly. */
export function SegmentedToggle<T extends string>({
  label,
  value,
  options,
  onChange,
  size = "md",
}: {
  label: string;
  value: T;
  options: readonly { value: T; label: ReactNode }[];
  onChange: (value: T) => void;
  size?: keyof typeof sizes;
}) {
  return (
    <fieldset
      aria-label={label}
      className={cn(
        "coding-glass coding-glass-edge min-w-0 rounded-full bg-secondary p-0.5 font-heading",
        size === "sm" ? "inline-flex" : "grid auto-cols-fr grid-flow-col",
      )}
    >
      {options.map((option) => {
        const pressed = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            aria-pressed={pressed}
            onClick={() => onChange(option.value)}
            className={cn(
              "whitespace-nowrap rounded-full font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
              sizes[size],
              pressed
                ? "coding-glass-on bg-card text-foreground shadow-[0_1px_2px_rgb(0_0_0/0.08)] dark:bg-accent"
                : "text-chat-icon-fg hover:text-foreground",
            )}
          >
            {option.label}
          </button>
        );
      })}
    </fieldset>
  );
}
