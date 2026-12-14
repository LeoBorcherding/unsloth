// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

const variants = {
  // Inline mode tag in a message or draft: `goal`, `plan`.
  tag: "h-5 gap-1 rounded-[6px] px-1.5 font-heading text-ui-12p5 font-semibold text-nav-fg coding-wash [&>svg]:size-3",
  // Facts about a run or a step: "Running · 1m 12s", model, permissions, "Building".
  meta: "h-6 gap-1.5 rounded-full bg-secondary px-2.25 font-heading text-ui-12 font-medium text-nav-fg dark:bg-panel-input-surface [&>svg]:size-2.75",
} as const;

export function Chip({
  variant,
  icon,
  children,
}: {
  variant: keyof typeof variants;
  /** A lucide icon element; the variant sizes it. */
  icon?: ReactNode;
  children: ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center whitespace-nowrap align-middle",
        variants[variant],
      )}
    >
      {icon}
      {children}
    </span>
  );
}
