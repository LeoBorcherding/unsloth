// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ComponentProps } from "react";

type ControlSize = "sm" | "md" | "lg";

const pillHeight: Record<ControlSize, string> = {
  sm: "h-6.5 px-2.75",
  md: "h-7 px-2.75",
  lg: "h-7.5 px-3",
};

const pillVariant = {
  primary: "bg-primary text-primary-foreground hover:bg-primary/80",
  secondary:
    "coding-glass coding-glass-edge bg-secondary text-secondary-foreground hover:bg-accent",
  // The same red as the app's delete button.
  destructive:
    "[--destructive:var(--destructive-button)] bg-destructive/10 text-destructive hover:bg-destructive/15",
} as const;

export function PillButton({
  variant,
  size = "md",
  className,
  ...props
}: Omit<ComponentProps<"button">, "type"> & {
  variant: keyof typeof pillVariant;
  size?: ControlSize;
}) {
  return (
    <button
      type="button"
      {...props}
      className={cn(
        "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full font-heading text-ui-12p5 font-medium transition-[background-color,opacity] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring [&>svg]:shrink-0",
        pillHeight[size],
        pillVariant[variant],
        className,
      )}
    />
  );
}

const iconBox: Record<ControlSize, string> = {
  sm: "size-6.5 [&>svg]:size-3.5",
  md: "size-7 [&>svg]:size-3.5",
  lg: "size-7.5 [&>svg]:size-3.75",
};

/** A round, borderless button around one icon element; `label` is its accessible name. */
export function IconButton({
  label,
  size = "md",
  className,
  ...props
}: Omit<ComponentProps<"button">, "type" | "aria-label"> & {
  label: string;
  size?: ControlSize;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      {...props}
      className={cn(
        "grid shrink-0 place-items-center rounded-full text-chat-icon-fg transition-colors hover:bg-chat-icon-bg-hover hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        iconBox[size],
        className,
      )}
    />
  );
}
