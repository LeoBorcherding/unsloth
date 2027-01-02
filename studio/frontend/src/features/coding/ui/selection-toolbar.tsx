// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isMacPlatform } from "@/features/settings";
import { cn } from "@/lib/utils";
import type { CSSProperties } from "react";

/** The key that adds selected lines to the chat, with Cmd on a Mac and Ctrl elsewhere. */
export const isAddToChatKey = (event: {
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}) =>
  event.key.toLowerCase() === "l" &&
  (isMacPlatform() ? event.metaKey : event.ctrlKey) &&
  !event.shiftKey &&
  !event.altKey;

/** Floats over selected code lines: add a reference to the chat, or add it and ask. */
export function SelectionToolbar({
  onAdd,
  onAsk,
  style,
  className,
}: {
  onAdd: () => void;
  onAsk: () => void;
  style?: CSSProperties;
  className?: string;
}) {
  return (
    <div
      role="toolbar"
      aria-label="Selected lines"
      style={style}
      className={cn(
        "coding-glass-panel absolute z-20 flex h-6.5 items-center gap-0.5 rounded-full border border-black/6 bg-card px-0.75 font-heading shadow-(--tooltip-shadow) dark:border-coding-border",
        className,
      )}
      onMouseDown={(event) => event.preventDefault()}
    >
      <button
        type="button"
        onClick={onAdd}
        className="coding-glass coding-glass-edge flex h-5 items-center gap-1.5 rounded-full bg-secondary px-2 text-ui-11p5 font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        Add to chat
        <kbd className="font-mono text-ui-10 text-muted-foreground">
          {isMacPlatform() ? "⌘L" : "Ctrl+L"}
        </kbd>
      </button>
      <button
        type="button"
        onClick={onAsk}
        className="h-5 rounded-full px-2 text-ui-11p5 font-medium text-nav-fg hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        Ask
      </button>
    </div>
  );
}
