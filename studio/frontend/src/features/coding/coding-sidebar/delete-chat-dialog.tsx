// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useLayoutEffect, useRef, useState } from "react";
import { PillButton } from "../ui";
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
        showCloseButton={false}
        className="flex w-70 flex-col gap-2 rounded-2xl px-4 py-3.5 font-heading shadow-[var(--popup-shadow)] max-sm:inset-0 max-sm:m-auto max-sm:h-fit max-sm:w-70 max-sm:rounded-2xl sm:max-w-70"
      >
        <DialogTitle className="text-ui-14p5 font-semibold">
          {titles[step]}
        </DialogTitle>
        {step === "busy" ? (
          <DialogDescription className="text-ui-13 leading-ui-18 text-nav-fg">
            Close it in the other window or app, then delete it.
          </DialogDescription>
        ) : discard ? (
          <DialogDescription className="text-ui-13 leading-ui-18 text-nav-fg">
            The worktree
            {worktree?.branch && (
              <>
                {" "}
                <span className="font-mono text-ui-11p5">
                  {worktree.branch}
                </span>
              </>
            )}{" "}
            has changes that are not committed. Deleting it loses them.
          </DialogDescription>
        ) : (
          <DialogDescription className="text-ui-13 leading-ui-18 text-nav-fg [overflow-wrap:anywhere]">
            This permanently deletes “{chat.title}” and its messages. This cannot
            be undone.
          </DialogDescription>
        )}
        {step === "confirm" && offered && (
          // biome-ignore lint/a11y/noLabelWithoutControl: the checkbox inside is the control.
          <label className="flex items-start gap-2 text-ui-13 leading-ui-18 text-nav-fg">
            <Checkbox
              checked={removeWorktree}
              onCheckedChange={(checked) => setRemoveWorktree(checked === true)}
              className="mt-0.5 data-checked:border-action data-checked:bg-action data-checked:text-background dark:data-checked:bg-action"
            />
            <span>
              Also remove the worktree
              {worktree.branch && (
                <>
                  {" "}
                  <span className="inline-block break-all font-mono text-ui-11p5">
                    {worktree.branch}
                  </span>
                </>
              )}
            </span>
          </label>
        )}
        {error && (
          <p role="alert" className="text-ui-12 text-coding-red-text">
            {error}
          </p>
        )}
        <div className="mt-0.5 flex justify-end gap-1.5">
          <PillButton
            ref={cancel}
            disabled={busy}
            variant={step === "busy" ? "primary" : "secondary"}
            size="lg"
            onClick={onClose}
          >
            {step === "busy" ? "Close" : "Cancel"}
          </PillButton>
          {step !== "busy" && (
            <PillButton
              variant="primary"
              size="lg"
              aria-busy={busy || undefined}
              onClick={(event) => {
                if (!busy && (!discard || event.detail < 2)) void remove();
              }}
              className="bg-coding-destructive text-white"
            >
              {discard ? "Discard and delete" : "Delete"}
            </PillButton>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
