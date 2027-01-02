// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Switch } from "@/components/ui/switch";
import { useId, useLayoutEffect, useRef, useState } from "react";
import type { ChatRow } from "./model";

/** Deletes a chat's saved history, and its worktree when asked. A worktree with
 * uncommitted changes is kept unless `discardChanges` allows losing them; a chat
 * open in another window or app is not deleted (`busy`). An error with
 * `worktreeRemoved` means the worktree went but the chat stayed. */
export type DeleteChat = (
  chat: ChatRow,
  options: { removeWorktree: boolean; discardChanges: boolean },
) => Promise<"deleted" | "uncommitted_changes" | "busy">;

const errorText = (error: unknown) =>
  error instanceof Error ? error.message : "The chat could not be deleted.";

const titles = {
  confirm: "Delete this chat?",
  discard: "Discard uncommitted changes?",
  busy: "This chat is open elsewhere",
} as const;

export function DeleteChatDialog({
  chat,
  worktree,
  onDelete,
  onClose,
  onCloseFocus,
  container,
}: {
  chat: ChatRow;
  /** The chat's task worktree and its branch, when it has one. */
  worktree: { branch: string | null } | null;
  onDelete: DeleteChat;
  onClose: () => void;
  onCloseFocus: () => void;
  /** Draws the dialog in place inside this element, without a backdrop. */
  container?: HTMLElement | null;
}) {
  const [removeWorktree, setRemoveWorktree] = useState(true);
  const [worktreeGone, setWorktreeGone] = useState(false);
  const offered = worktree !== null && !worktreeGone;
  const [step, setStep] = useState<"confirm" | "discard" | "busy">(
    "confirm",
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const discard = step === "discard";
  const cancel = useRef<HTMLButtonElement>(null);
  const switchId = useId();

  // The next Enter must not discard edits after the first confirmation.
  useLayoutEffect(() => {
    if (!container && !busy && (step !== "confirm" || worktreeGone))
      cancel.current?.focus();
  }, [busy, step, worktreeGone, container]);

  async function remove() {
    setBusy(true);
    setError(null);
    try {
      const outcome = await onDelete(chat, {
        removeWorktree: offered && removeWorktree,
        discardChanges: discard,
      });
      if (outcome === "deleted") onClose();
      else setStep(outcome === "busy" ? "busy" : "discard");
    } catch (reason) {
      setError(errorText(reason));
      if ((reason as { worktreeRemoved?: boolean }).worktreeRemoved) {
        setWorktreeGone(true);
        setStep("confirm");
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={true}
      modal={!container}
      onOpenChange={(open) => {
        if (!(open || busy)) onClose();
      }}
    >
      <DialogContent
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          onCloseFocus();
        }}
        container={container}
        position={container ? "absolute" : "fixed"}
        className="menu-flat-destructive corner-squircle dialog-soft-surface sm:max-w-md"
      >
        <DialogHeader>
          <DialogTitle>{titles[step]}</DialogTitle>
          <DialogDescription className="[overflow-wrap:anywhere]">
            {step === "busy" ? (
              "Close it in the other window or app, then delete it."
            ) : discard ? (
              <>
                The worktree
                {worktree?.branch && (
                  <>
                    {" "}
                    <span className="font-mono text-xs">{worktree.branch}</span>
                  </>
                )}{" "}
                has changes that are not committed. Deleting it loses them.
              </>
            ) : (
              <>
                This permanently deletes “{chat.title}” and its messages. This
                cannot be undone.
              </>
            )}
          </DialogDescription>
        </DialogHeader>
        {step === "confirm" && offered && (
          <div className="flex items-start justify-between gap-4 rounded-lg border border-border/60 bg-muted/35 px-3 py-2.5 dark:border-transparent">
            <label htmlFor={switchId} className="min-w-0 space-y-1">
              <span className="block text-sm font-medium text-foreground">
                Also remove the worktree
              </span>
              {worktree.branch && (
                <span className="block break-all font-mono text-xs leading-5 text-muted-foreground">
                  {worktree.branch}
                </span>
              )}
            </label>
            <Switch
              className="mt-[var(--ui-title-cap-inset)]"
              id={switchId}
              checked={removeWorktree}
              onCheckedChange={setRemoveWorktree}
              disabled={busy}
            />
          </div>
        )}
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        <DialogFooter className="flex-wrap gap-2 sm:justify-end">
          <Button
            ref={cancel}
            type="button"
            variant={step === "busy" ? "outline" : "ghost"}
            disabled={busy}
            onClick={onClose}
          >
            {step === "busy" ? "Close" : "Cancel"}
          </Button>
          {step !== "busy" && (
            <Button
              type="button"
              variant="destructive"
              aria-busy={busy || undefined}
              onClick={(event) => {
                if (!busy && (!discard || event.detail < 2)) void remove();
              }}
            >
              {discard ? "Discard and delete" : "Delete"}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
