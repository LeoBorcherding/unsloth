// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { useComposerTextFade } from "@/hooks/use-composer-text-fade";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { ArrowRight02Icon, Edit03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Ellipsis, Shuffle } from "lucide-react";
import {
  type ReactNode,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  type BriefPart,
  briefParts,
  handoffBlockedReason,
  handoffBlocks,
  handoffContext,
  handoffContextError,
  MAX_HANDOFF_BYTES,
} from "./model-handoff";
import { ModelTargetPicker } from "./model-target-picker";
import {
  type CodingTarget,
  exactTargetName,
  friendlyModelName,
  useCodingTargets,
} from "./model-targets";
import type { CodingRunState } from "./run-session";
import { codingSession } from "./shared-session";
import { mainButton } from "./ui/buttons";

const utf8 = new TextEncoder();
const kib = (bytes: number) => `${(bytes / 1024).toFixed(1)} KiB`;

// The brief's own headings stay below the dialog title.
const briefProse =
  "max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 text-sm leading-relaxed [&_:is(h1,h2,h3,h4)]:text-sm [&_:is(h1,h2,h3,h4)]:font-semibold";

function BriefBlock({ part }: { part: BriefPart }) {
  if (part.kind === "heading")
    return (
      <h4 className="pt-1 text-ui-12 font-medium text-muted-foreground">
        {part.text}
      </h4>
    );
  const prose = <MarkdownPreview markdown={part.text} className={briefProse} />;
  if (part.kind === "text") return prose;
  const user = part.kind === "user";
  return (
    <div
      className={cn(
        user && "ml-auto w-fit max-w-[85%] rounded-xl bg-wash-5 px-4 py-2.5",
      )}
    >
      <span className="sr-only">{user ? "User" : "Assistant"}</span>
      {prose}
    </div>
  );
}

function BriefEditor({
  id,
  value,
  invalid,
  autoFocus,
  onChange,
}: {
  id: string;
  value: string;
  invalid: boolean;
  autoFocus: boolean;
  onChange: (value: string) => void;
}) {
  const field = useRef<HTMLTextAreaElement>(null);
  useComposerTextFade(field, value);
  return (
    <div className="h-full px-7 pb-5">
      {/* Squircle on the wrapper: Chrome leaves a scroll area's own corners square. */}
      <div className="corner-squircle h-full overflow-hidden rounded-xl border border-border transition-colors focus-within:border-ring dark:border-transparent dark:bg-wash-5 dark:focus-within:border-transparent">
        <Textarea
          ref={field}
          id={id}
          aria-labelledby={`${id}-label`}
          aria-describedby={`${id}-note`}
          aria-invalid={invalid}
          value={value}
          autoFocus={autoFocus}
          placeholder="Describe what the new model should pick up."
          onChange={(event) => onChange(event.currentTarget.value)}
          fieldSizing="fixed"
          className="composer-text-fade h-full overflow-y-auto rounded-none border-0 bg-transparent leading-relaxed focus-visible:ring-0 dark:bg-transparent dark:focus-visible:bg-transparent"
          data-testid="coding-handoff-brief-editor"
        />
      </div>
    </div>
  );
}

/** Quiet actions under the latest finished reply or plan. */
export function ReplyMenu({ state }: { state: CodingRunState }) {
  const [handoff, setHandoff] = useState(false);
  const menu = useRef<HTMLSpanElement>(null);
  const reason = handoffBlockedReason(state, Boolean(state.native?.info.cwd));
  return (
    <>
      <span ref={menu} className="contents">
        <NonModalDropdownMenu
          side="bottom"
          align="start"
          className="unsloth-plus-menu w-[calc(272px*var(--ui-space-scale,1))]"
          trigger={(ref) => (
            <button
              ref={ref}
              type="button"
              aria-label="More reply actions"
              title="More"
              data-testid="coding-reply-menu"
              className="mt-1 inline-flex size-7 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:bg-muted data-[state=open]:text-foreground pointer-coarse:size-11"
            >
              <Ellipsis className="size-3.5" aria-hidden="true" />
            </button>
          )}
        >
          <DropdownMenuItem
            disabled={Boolean(reason)}
            data-testid="coding-handoff"
            className="items-start gap-2 py-2"
            onSelect={() => setHandoff(true)}
          >
            <Shuffle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
            <span className="flex min-w-0 flex-col gap-0.5">
              <span className="text-ui-13 leading-tight">
                Hand off to another model…
              </span>
              <span className="text-xs leading-snug text-muted-foreground">
                {reason ?? "Continue in a new conversation from a brief."}
              </span>
            </span>
          </DropdownMenuItem>
        </NonModalDropdownMenu>
      </span>
      {handoff && (
        <HandoffDialog
          state={state}
          onClose={() => setHandoff(false)}
          onCloseFocus={() => menu.current?.querySelector("button")?.focus()}
        />
      )}
    </>
  );
}

const routePillClass =
  "flex h-control w-full min-w-0 items-center justify-start gap-2 rounded-full px-3.5 text-sm";

function ProviderName({ children }: { children: ReactNode }) {
  return children ? (
    <span className="hidden max-w-[45%] shrink-0 truncate text-ui-12 text-muted-foreground sm:inline">
      {children}
    </span>
  ) : null;
}

function HandoffDialog({
  state,
  onClose,
  onCloseFocus,
}: {
  state: CodingRunState;
  onClose: () => void;
  onCloseFocus: () => void;
}) {
  const briefId = useId();
  const native = state.native;
  const origin = native?.configuration ?? null;
  const targets = useCodingTargets(native?.info.id ?? null, origin);
  const [seed] = useState(() => handoffContext(state));
  const [blocks] = useState(() => handoffBlocks(state));
  const [brief, setBrief] = useState(seed);
  // Read first; the raw text opens only on request, or when there is nothing to read.
  const [editing, setEditing] = useState(!seed.trim());
  const [target, setTarget] = useState<CodingTarget | null>(null);
  const [picking, setPicking] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const targetButton = useRef<HTMLButtonElement>(null);
  const {
    attach: attachBrief,
    onScroll: onBriefScroll,
    className: briefFadeClass,
  } = useScrollFades();
  const session = useSyncExternalStore(
    codingSession.subscribe,
    codingSession.getSnapshot,
  );
  const draft = useSyncExternalStore(
    session.draft.subscribe,
    session.draft.getSnapshot,
  );
  const briefError = handoffContextError(brief);
  const unavailable =
    handoffBlockedReason(state, Boolean(native?.info.cwd)) ??
    (draft.text.trim() || draft.images.length || draft.reading.length
      ? "Send or clear your composer draft before handing off."
      : null);
  const blocked =
    unavailable ?? (!target ? "Choose the model to hand off to." : briefError);
  const bytes = utf8.encode(brief).length;
  const confirm = async () => {
    if (blocked || !target || sending) return;
    setSending(true);
    setError(null);
    const accepted = await codingSession.handoff(
      state,
      { provider: target.provider, model: target.model },
      brief,
    );
    if (accepted) {
      onClose();
      return;
    }
    setSending(false);
    setError(
      codingSession.getSnapshot().openingError ?? "The handoff did not start.",
    );
  };
  return (
    <Dialog
      open={true}
      onOpenChange={(next) => {
        if (!next && !sending) onClose();
      }}
    >
      <DialogContent
        className="corner-squircle dialog-soft-surface gap-0 p-0 max-sm:grid-rows-[auto_auto_minmax(0,1fr)_auto] sm:max-w-3xl"
        overlayClassName="bg-black/20 backdrop-blur-none"
        data-testid="coding-handoff-dialog"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          targetButton.current?.focus();
        }}
        onCloseAutoFocus={(event) => {
          // The menu row that opened this is gone.
          event.preventDefault();
          onCloseFocus();
        }}
      >
        <DialogHeader className="px-7 pt-7 pr-14">
          <DialogTitle>Hand off to another model</DialogTitle>
          <DialogDescription>
            Starts a new conversation{native?.info.cwd ? " in this project" : ""}{" "}
            from the brief below. This conversation stays as it is.
          </DialogDescription>
        </DialogHeader>
        <div
          role="group"
          aria-label="Handoff route"
          className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-end gap-3 px-7 pt-5 pb-6"
        >
          <div className="grid min-w-0 gap-1.5">
            <span className="text-ui-12 text-muted-foreground">From</span>
            <span
              className={cn(routePillClass, "bg-wash-5")}
              data-testid="coding-handoff-origin"
              title={targets.originName}
            >
              <span className="min-w-0 flex-1 truncate font-medium">
                {friendlyModelName(targets.originName)}
              </span>
              <ProviderName>
                {targets.providers.find(({ id }) => id === origin?.provider)?.name}
              </ProviderName>
            </span>
          </div>
          <HugeiconsIcon
            icon={ArrowRight02Icon}
            strokeWidth={1.75}
            className="mb-2.5 size-4 shrink-0 text-muted-foreground"
          />
          <div className="grid min-w-0 gap-1.5">
            <span className="text-ui-12 text-muted-foreground">To</span>
            <ModelTargetPicker
              targets={targets}
              origin={origin}
              value={target}
              onChange={(next) => {
                setTarget(next);
                setError(null);
              }}
              open={picking}
              onOpenChange={setPicking}
              includeOrigin={false}
              label="Search models to hand off to"
            >
              <Button
                ref={targetButton}
                type="button"
                variant="picker"
                aria-label={
                  target
                    ? `Hand off to ${exactTargetName(target)}, change model`
                    : "Choose the model to hand off to"
                }
                data-testid="coding-handoff-target"
                title={target ? exactTargetName(target) : undefined}
                className={cn(routePillClass, "font-normal")}
              >
                <span
                  className={cn(
                    "min-w-0 flex-1 truncate text-left",
                    target ? "font-medium" : "text-muted-foreground",
                  )}
                >
                  {target ? friendlyModelName(target.name) : "Choose a model"}
                </span>
                {target && <ProviderName>{target.providerName}</ProviderName>}
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  className="size-4 shrink-0 text-muted-foreground"
                />
              </Button>
            </ModelTargetPicker>
          </div>
        </div>
        <section
          aria-labelledby={`${briefId}-label`}
          className="flex min-h-0 min-w-0 flex-col border-t border-border"
        >
          <div className="flex shrink-0 items-center justify-between gap-2 px-7 pt-3 pb-2">
            <h3 id={`${briefId}-label`} className="text-sm font-medium">
              Brief
            </h3>
            <div className="-mr-3 flex items-center gap-1">
              {brief !== seed && (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="text-muted-foreground"
                  onClick={() => setBrief(seed)}
                >
                  Reset
                </Button>
              )}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-pressed={editing}
                data-testid="coding-handoff-edit"
                className="gap-1.5 text-muted-foreground"
                disabled={editing && Boolean(briefError)}
                onClick={() => setEditing(!editing)}
              >
                {!editing && (
                  <HugeiconsIcon
                    icon={Edit03Icon}
                    strokeWidth={1.75}
                    className="size-3.5"
                  />
                )}
                {editing ? "Done" : "Edit"}
              </Button>
            </div>
          </div>
          {/* One height for both, so the buttons stay under the pointer. */}
          <div className="h-[min(calc(24rem*var(--ui-space-scale,1)),46dvh)] min-h-32 max-sm:h-auto max-sm:flex-1">
            {editing ? (
              <BriefEditor
                id={briefId}
                value={brief}
                invalid={Boolean(briefError)}
                autoFocus={Boolean(seed.trim())}
                onChange={setBrief}
              />
            ) : (
              <div
                ref={attachBrief}
                onScroll={onBriefScroll}
                id={briefId}
                aria-describedby={`${briefId}-note`}
                className={cn(
                  "model-list-scroll mr-0 h-full overflow-y-auto overflow-x-hidden px-7",
                  briefFadeClass,
                )}
                data-testid="coding-handoff-brief"
              >
                <div className="flex flex-col gap-4 pt-1 pb-6">
                  {briefParts(brief, blocks).map((part, index) => (
                    <BriefBlock key={index} part={part} />
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
        <div className="grid gap-3 border-t border-border px-7 pt-4 pb-5">
          {(error ?? unavailable) && (
            <p role="alert" className="text-ui-13 text-destructive">
              {error ?? unavailable}
            </p>
          )}
          <DialogFooter className="sm:items-center sm:justify-between sm:gap-6">
            <p
              id={`${briefId}-note`}
              aria-live="polite"
              className={cn(
                "min-w-0 text-balance text-ui-12",
                briefError ? "text-destructive" : "text-muted-foreground",
              )}
            >
              {briefError ??
                "Tool output, reasoning and images stay here."}
              {bytes > MAX_HANDOFF_BYTES * 0.75 && (
                <span className="tabular-nums">
                  {` ${kib(bytes)} of ${kib(MAX_HANDOFF_BYTES)} used.`}
                </span>
              )}
            </p>
            <div className="flex min-w-0 shrink-0 justify-end gap-2">
              <Button
                type="button"
                variant="ghost"
                disabled={sending}
                onClick={onClose}
              >
                Cancel
              </Button>
              <Button
                type="button"
                className={cn(mainButton, "min-w-0 max-w-72")}
                disabled={Boolean(blocked) || sending}
                title={blocked ?? undefined}
                data-testid="coding-handoff-confirm"
                onClick={() => void confirm()}
              >
                {sending && <Spinner className="size-4" />}
                <span className="truncate">
                  {target ? `Hand off to ${friendlyModelName(target.name)}` : "Hand off"}
                </span>
              </Button>
            </div>
          </DialogFooter>
        </div>
      </DialogContent>
    </Dialog>
  );
}
