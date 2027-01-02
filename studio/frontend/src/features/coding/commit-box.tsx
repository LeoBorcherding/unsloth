// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { isMacPlatform } from "@/features/settings";
import { cn } from "@/lib/utils";
import { ChevronDown, LoaderCircle, RefreshCw, Square } from "lucide-react";
import { type ReactElement, useEffect, useRef, useState } from "react";
import {
  type CommitAction,
  availableCommitActions,
  runCommitAction,
} from "./commit-actions";
import type {
  GitCapabilities,
  GitComparison,
  GitWorkspaceClient,
  WrittenMessage,
} from "./git-workspace-api";
import { IconButton, mainButton, mainButtonKey } from "./ui";

/** Asks the conversation's model for a message describing the current diff. */
export type WriteFromDiff = (
  comparison: GitComparison,
  signal: AbortSignal,
) => Promise<WrittenMessage>;

type Outcome = { ok: boolean; text: string; url?: string | null };

/** The commit actions valid now as a menu: the commit box's chevron and the finished card's Commit. */
export function CommitMenu({
  actions,
  onPick,
  side,
  children,
}: {
  actions: readonly CommitAction[];
  onPick: (action: CommitAction) => void;
  side: "top" | "bottom";
  /** The button that opens it. */
  children: ReactElement;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>{children}</DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        side={side}
        className="unsloth-plus-menu"
      >
        {actions.map((action) => (
          <DropdownMenuItem key={action.id} onSelect={() => onPick(action)}>
            {action.label}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** A composer-like box: summary, description, write-from-diff, and the commit split button. */
export function CommitBox({
  api,
  can,
  first,
  writeFromDiff,
  comparison,
  onDone,
}: {
  api: GitWorkspaceClient;
  can: GitCapabilities | null;
  /** The action another surface picked; it leads and the summary takes focus. */
  first: CommitAction["id"] | null;
  writeFromDiff: WriteFromDiff | null;
  comparison: GitComparison;
  onDone: () => void;
}) {
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [written, setWritten] = useState(false);
  const [writing, setWriting] = useState<AbortController | null>(null);
  const [running, setRunning] = useState(false);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const titleInput = useRef<HTMLInputElement>(null);
  const feedback = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    if (outcome) feedback.current?.scrollIntoView({ block: "nearest" });
  }, [outcome]);
  useEffect(() => () => writing?.abort(), [writing]);
  useEffect(() => {
    // After the panel has shown its tab, which takes focus as it opens.
    if (first) requestAnimationFrame(() => titleInput.current?.focus());
  }, [first]);
  const actions = availableCommitActions(can);
  const picked = actions.find((action) => action.id === first);
  const [primary, ...more] = picked
    ? [picked, ...actions.filter((action) => action !== picked)]
    : actions;
  if (!primary) return null;
  const mod = isMacPlatform() ? "⌘" : "Ctrl+";

  async function write() {
    if (!writeFromDiff) return;
    if (writing) {
      writing.abort();
      setWriting(null);
      return;
    }
    const abort = new AbortController();
    setWriting(abort);
    setOutcome(null);
    try {
      const result = await writeFromDiff(comparison, abort.signal);
      if (abort.signal.aborted) return;
      if (result.status === "ok") {
        setTitle(result.title);
        setBody(result.body);
        setWritten(true);
      } else
        setOutcome({
          ok: false,
          text:
            result.status === "empty"
              ? "There are no changes to describe."
              : result.message,
        });
    } catch (reason) {
      if (!abort.signal.aborted)
        setOutcome({
          ok: false,
          text:
            reason instanceof Error
              ? reason.message
              : "Couldn’t write a message.",
        });
    } finally {
      setWriting((current) => (current === abort ? null : current));
    }
  }

  async function run(action: CommitAction) {
    if (running) return;
    const message = { title: title.trim(), body: body.trim() };
    if (!message.title) {
      titleInput.current?.focus();
      setOutcome({ ok: false, text: "Add a summary line first." });
      return;
    }
    setRunning(true);
    setOutcome(null);
    try {
      const result = await runCommitAction(action, api, message);
      if (result.ok) {
        setTitle("");
        setBody("");
        setWritten(false);
        setOutcome({ ok: true, text: action.done, url: result.url });
      } else setOutcome({ ok: false, text: result.message });
    } catch (reason) {
      setOutcome({
        ok: false,
        text: reason instanceof Error ? reason.message : "Git didn’t answer.",
      });
    } finally {
      setRunning(false);
      onDone();
    }
  }

  return (
    <div className="shrink-0 px-3 pt-2 pb-3.5">
      <form
        aria-label="Commit"
        aria-busy={running}
        className="coding-glass-panel flex flex-col gap-1 rounded-[18px] border border-coding-border bg-card pt-3 pr-2 pb-2 pl-3.5 shadow-(--composer-shadow) dark:border-transparent"
        onSubmit={(event) => {
          event.preventDefault();
          void run(primary);
        }}
        onKeyDown={(event) => {
          if (
            event.key === "Enter" &&
            (isMacPlatform() ? event.metaKey : event.ctrlKey) &&
            !event.nativeEvent.isComposing
          ) {
            event.preventDefault();
            void run(primary);
          }
        }}
      >
        <input
          ref={titleInput}
          aria-label="Commit summary"
          placeholder="Summary"
          value={title}
          maxLength={200}
          onChange={(event) => {
            setTitle(event.target.value);
            setWritten(false);
          }}
          className="bg-transparent pr-1.5 font-sans text-ui-14 font-semibold leading-ui-21 text-foreground outline-none placeholder:font-normal placeholder:text-muted-foreground"
        />
        <textarea
          aria-label="Commit description"
          placeholder="Description"
          rows={2}
          value={body}
          onChange={(event) => {
            setBody(event.target.value);
            setWritten(false);
          }}
          className="field-sizing-content max-h-40 min-h-9.5 resize-none bg-transparent pr-1.5 font-sans text-ui-13 leading-ui-19 text-[#5f5f5f] outline-none placeholder:text-muted-foreground dark:text-muted-foreground"
        />
        {outcome && (
          <p
            ref={feedback}
            role={outcome.ok ? "status" : "alert"}
            className={cn(
              "max-h-24 scroll-mb-14 overflow-y-auto pr-1.5 text-ui-12 [overflow-wrap:anywhere]",
              outcome.ok ? "text-coding-green-text" : "text-destructive",
            )}
          >
            {outcome.text}
            {outcome.url && (
              <>
                {" "}
                <a
                  href={outcome.url}
                  target="_blank"
                  rel="noreferrer"
                  className="underline"
                >
                  Open pull request
                </a>
              </>
            )}
          </p>
        )}
        <div className="flex items-center gap-1.5 pt-1">
          {writeFromDiff && (
            <IconButton
              label={
                writing
                  ? "Stop writing the message"
                  : "Write the message from the diff"
              }
              title={
                writing ? "Stop writing" : "Write the message from the diff"
              }
              className="-ml-1.5 size-7.5 text-[#555] dark:text-muted-foreground"
              onClick={() => void write()}
            >
              {writing ? (
                <Square className="size-3" fill="currentColor" />
              ) : (
                <RefreshCw strokeWidth={1.75} />
              )}
            </IconButton>
          )}
          <span className="min-w-0 truncate text-ui-12 text-muted-foreground">
            {writing
              ? "Writing from the diff…"
              : written
                ? "Written from the diff"
                : ""}
          </span>
          <span className="flex-1" />
          <div
            className={cn("flex h-8 shrink-0 rounded-full font-heading", mainButton)}
          >
            <button
              type="submit"
              className="flex h-full items-center gap-2 rounded-full pr-2 pl-3.5 text-ui-13 font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:focus-visible:ring-black/50 dark:focus-visible:ring-inset"
            >
              {running && <LoaderCircle className="size-3.5 animate-spin" />}
              {primary.label}
              <kbd
                className={cn(
                  "grid h-5 place-items-center rounded-md px-1.25 font-mono text-ui-10p5",
                  mainButtonKey,
                )}
              >
                {mod}⏎
              </kbd>
            </button>
            {more.length > 0 && (
              <CommitMenu
                actions={more}
                side="top"
                onPick={(action) => void run(action)}
              >
                <button
                  type="button"
                  aria-label="More ways to commit"
                  className="grid h-full w-7.5 place-items-center rounded-r-full border-l border-border dark:border-black/14 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:focus-visible:ring-black/50 dark:focus-visible:ring-inset"
                >
                  <ChevronDown className="size-3.5" aria-hidden />
                </button>
              </CommitMenu>
            )}
          </div>
        </div>
      </form>
    </div>
  );
}
