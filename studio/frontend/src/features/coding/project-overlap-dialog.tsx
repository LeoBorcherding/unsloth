// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DisclosureSummary } from "@/components/context-summary";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useSyncExternalStore } from "react";
import type { ProjectOverlap } from "./run-types";
import { chatName } from "./session";
import { codingSession } from "./shared-session";
import { mainButton } from "./ui/buttons";

/** A per-submission warning, not an ownership or filesystem control. */
export function ProjectOverlapDialog({
  overlap,
  disabled,
  onContinue,
  onCancel,
  onLeave,
  onCloseFocus,
}: {
  overlap: ProjectOverlap | null;
  disabled: boolean;
  onContinue: () => void;
  onCancel: () => void;
  /** Another chat is about to open in place of this one. */
  onLeave: () => void;
  onCloseFocus: () => void;
}) {
  const session = useSyncExternalStore(
    codingSession.subscribe,
    codingSession.getSnapshot,
    codingSession.getSnapshot,
  );
  const count = overlap?.conversations.length ?? 0;
  return (
    <AlertDialog
      open={Boolean(overlap)}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
    >
      <AlertDialogContent
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          onCloseFocus();
        }}
      >
        <AlertDialogHeader>
          <AlertDialogTitle>
            Other work is active in this project
          </AlertDialogTitle>
          <AlertDialogDescription>
            Another chat is working in this project folder. Your message hasn't
            been sent. Continue only if you want both chats working here.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="min-w-0 space-y-3 text-sm">
          <p
            className="break-all rounded-lg bg-muted p-3 font-mono text-xs"
            data-testid="coding-overlap-cwd"
          >
            {overlap?.cwd}
          </p>
          <details className="min-w-0 rounded-lg border border-border/60 p-3">
            <DisclosureSummary>
              {count} other active {count === 1 ? "chat" : "chats"}
            </DisclosureSummary>
            <ul className="mt-2 max-h-24 space-y-1 overflow-y-auto text-xs">
              {overlap?.conversations.map(({ id }) => (
                <li key={id} className="flex">
                  <button
                    type="button"
                    onClick={() => {
                      onLeave();
                      void codingSession.openConversation(id);
                    }}
                    className="min-w-0 truncate rounded-sm underline underline-offset-2 focus-visible:outline-ring"
                  >
                    {chatName(session, { id, cwd: null }) || "Untitled chat"}
                  </button>
                </li>
              ))}
            </ul>
          </details>
          <p className="text-muted-foreground">
            The folder isn't locked, so both chats can change the same files.
          </p>
          {disabled && (
            <output className="block">
              Wait for the chat to connect before continuing. You can cancel
              this message now.
            </output>
          )}
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel variant="ghost" onClick={onCancel}>
            Cancel prompt
          </AlertDialogCancel>
          <AlertDialogAction
            variant="default"
            className={mainButton}
            disabled={disabled}
            onClick={onContinue}
          >
            Continue anyway
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
