// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup column's dropdown for picking several things: the menu stays open between ticks.

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";

export function PickerMenu({
  name,
  text,
  full = text,
  children,
}: {
  name: string;
  /** What is picked, shown while the menu is closed. */
  text: string;
  /** All of it, for the tooltip and screen readers, when TEXT only counts. */
  full?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          title={full}
          aria-label={`${name}: ${full}`}
          className="flex h-9 w-full min-w-0 cursor-pointer items-center justify-between gap-1.5 rounded-full border border-border bg-background px-3.5 text-left text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring disabled:cursor-not-allowed disabled:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
        >
          <span className="min-w-0 truncate">{text}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className="size-4 shrink-0 text-muted-foreground"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[min(50vh,var(--radix-dropdown-menu-content-available-height))] w-[max(var(--radix-dropdown-menu-trigger-width),14rem)] overflow-y-auto"
      >
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
