// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ComponentProps } from "react";

type ControlSize = "sm" | "md" | "lg";

/** Code's white surface for the main thing: white with a thin edge in light, solid white
 * in dark, see-through white on light glass. `bg-none!` stops the wallpaper page's grey hover. */
export const mainSurface = cn(
  "border border-border bg-background bg-none! text-foreground shadow-[0_1px_2px_rgb(0_0_0/0.05)]",
  "dark:border-transparent dark:bg-action dark:text-background dark:shadow-none",
  "[html[data-glass]:not(.dark)_&]:border-[color-mix(in_srgb,var(--foreground)_var(--element-outline,12%),transparent)]",
  "[html[data-glass]:not(.dark)_&]:bg-(--glass-control-pill) [html[data-glass]:not(.dark)_&]:shadow-(--glass-control-rim)",
);

/** Code's one main button. */
export const mainButton = cn(
  mainSurface,
  "transition-[background-color,opacity] disabled:cursor-default disabled:opacity-50",
  "hover:bg-[color-mix(in_oklab,var(--accent)_50%,var(--background))] dark:hover:bg-action/85",
  "[html[data-glass]:not(.dark)_&]:hover:bg-[color-mix(in_srgb,white_75%,transparent)]",
  "focus-visible:ring-2 focus-visible:ring-ring dark:focus-visible:ring-black/50 dark:focus-visible:ring-inset",
);

/** The shortcut badge inside a main button. */
export const mainButtonKey =
  "bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:bg-[rgb(0_0_0_/_calc(0.10*var(--contrast-wash-gain,1)))]";

const pillHeight: Record<ControlSize, string> = {
  sm: "h-6.5 px-2.75",
  md: "h-7 px-2.75",
  lg: "h-7.5 px-3",
};

const pillVariant = {
  primary: mainButton,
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
