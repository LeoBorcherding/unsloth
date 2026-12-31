// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { COMPOSER_SURFACE, useSurfaceRef } from "@/lib/surface-registry";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  ArrowUp,
  Bot,
  PanelRight,
  Pencil,
  Shield,
  TriangleAlert,
} from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import { alwaysAllowCommand } from "./api";
import {
  type ApprovalChoice,
  EFFECT_TAG,
  approvalOptions,
  approvalWording,
  commandWhere,
  editFilePath,
  editPreview,
  fileFolder,
} from "./approval";
import { childKey } from "./child-types";
import type { DecisionProps, DecisionView } from "./composer-decisions";
import { useCodingPanel } from "./panel-controller";
import { projectFilesApi } from "./project-files-api";
import { questionLive, requestPager } from "./question-flow";
import type { CodingRunState } from "./run-session";
import { agentTitle } from "./subagent";
import { DiffCount, NumberedOptionCard } from "./ui";
import {
  type Approval,
  approvalDestructive,
  toSubagents,
} from "./workspace-model";

/** Make invisible control and bidi characters visible in a command a person approves. */
const visible = (command: string) =>
  command.replace(
    /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/gu,
    (char) => "\\u" + char.charCodeAt(0).toString(16).padStart(4, "0"),
  );

function liveFor(
  state: CodingRunState,
  decision: DecisionProps<"approval">["decision"],
) {
  const { status } = decision.form;
  return (
    state.connection === "connected" &&
    !state.stopping &&
    questionLive(state, decision.form) &&
    (status === "waiting" || status === "error")
  );
}

/** A pending tool approval, answered in the composer: numbered options, or typed text that denies. */
function ApprovalDecision({
  decision,
  state,
  run,
  slots,
  focusOnArrival,
  onReleaseFocus,
}: DecisionProps<"approval">) {
  const { approval, form } = decision;
  const panel = useCodingPanel();
  const project = state.native?.info.cwd ?? null;
  const change = approval.kind === "edit" ? approval.change : null;
  const path = approval.kind === "edit" ? editFilePath(project, approval.path) : null;
  // Whole-file writes preview the supplied contents without reading the file they replace.
  const file = useFileText(project, change?.kind === "replace" ? path : null);
  const preview = useMemo(() => change && editPreview(change, file), [change, file]);
  const children = useSyncExternalStore(
    run.childView.subscribe,
    run.childView.getSnapshot,
    run.childView.getSnapshot,
  );
  const subagent =
    approval.from === "main"
      ? null
      : (children.attempts.find(
          (child) =>
            childKey(child) ===
            (approval.from as { subagentId: string }).subagentId,
        ) ?? null);
  const name = subagent
    ? agentTitle(toSubagents([subagent], [], children.attempts)[0])
    : null;
  const question = form.question.questions[0];
  const reason = form.answers[0]?.freeform_text ?? "";
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const composerSurfaceRef = useSurfaceRef<HTMLTextAreaElement>(COMPOSER_SURFACE);
  const live = liveFor(state, decision);
  const disabled = !live || working || form.status === "submitting";
  const permissions = state.terminalPermissions;
  const { options, selected } = approvalOptions(approval, {
    terminal:
      permissions?.kind === "ready" ? permissions.permissions.terminal : null,
    goalActive: state.native?.goal?.phase === "active",
  });

  const arrived = useRef(focusOnArrival);
  const release = useRef(onReleaseFocus);
  release.current = onReleaseFocus;
  useEffect(() => {
    if (
      arrived.current &&
      (document.activeElement === document.body || !document.activeElement)
    )
      heading.current?.focus({ preventScroll: true });
    const node = heading.current;
    return () => {
      if (node && document.activeElement === document.body)
        release.current(approval.id);
    };
  }, [approval.id]);

  const send = async (label: "Approve" | "Deny", text: string | null) => {
    if (!question) return;
    run.editAnswer(form.target, [
      {
        question_id: question.id,
        selected_options: [label],
        freeform_text: text,
      },
    ]);
    await run.answer(form.target);
  };
  const deny = () => send("Deny", reason.trim() || null);
  const choose = async (choice: ApprovalChoice) => {
    if (disabled) return;
    if (choice === "deny") return void deny();
    setWorking(true);
    setError(null);
    try {
      if (choice === "always" && approval.kind === "command")
        await alwaysAllowCommand(approval.cwd, approval.command);
      if (choice === "edits_until_goal")
        await run.changePermissions({ allow_edits_until_goal_ends: true });
      await send("Approve", null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  };
  const placeholder =
    approval.kind === "edit"
      ? "Or tell the agent what to change…"
      : `Or tell ${name ?? "the agent"} what to do instead…`;
  const destructive = approvalDestructive(approval);

  return (
    <div data-testid="coding-tool-approval" data-request-id={approval.id}>
      <NumberedOptionCard
        key={approval.id}
        headingRef={heading}
        icon={
          name ? (
            <span className="grid size-5 place-items-center rounded-[6px] bg-secondary [&>svg]:size-3.5">
              <Bot strokeWidth={1.75} />
            </span>
          ) : destructive ? (
            <TriangleAlert strokeWidth={1.75} />
          ) : approval.kind === "edit" ? (
            <Pencil strokeWidth={1.75} />
          ) : (
            <Shield strokeWidth={1.75} />
          )
        }
        tone={destructive ? "amber" : "default"}
        title={<ApprovalTitle approval={approval} name={name} preview={preview} />}
        subtitle={
          preview && path ? (
            <button
              type="button"
              onClick={() => panel.open({ kind: "file", path, line: preview.line })}
              title="Open in panel"
              className="coding-glass coding-glass-edge flex h-6.5 items-center gap-1.5 rounded-full bg-secondary px-2.5 font-medium text-foreground hover:bg-chat-icon-bg-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <PanelRight
                aria-hidden="true"
                className="size-3.5"
                strokeWidth={1.75}
              />
              <span className="@max-[370px]:sr-only">Open in panel</span>
            </button>
          ) : subagent ? (
            <button
              type="button"
              onClick={() =>
                panel.open({
                  kind: "agent",
                  child: { handle: subagent.handle, attempt: subagent.attempt },
                })
              }
              className="rounded font-medium text-nav-fg hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              Open agent
            </button>
          ) : (
            "Main agent"
          )
        }
        pager={requestPager(decision.queue, run.showRequest)}
        label={approval.kind === "edit" ? "Edit approval" : "Command approval"}
        body={
          approval.kind === "edit" ? (
            preview && <MiniDiff preview={preview} write={approval.change.kind === "write"} />
          ) : (
            <ApprovalBody approval={approval} destructive={destructive} project={project} />
          )
        }
        options={options}
        defaultSelected={selected}
        typing={reason.length > 0}
        disabled={disabled}
        onChoose={(option) => void choose(option.id as ApprovalChoice)}
      >
        {(error ?? form.error) && (
          <p role="alert" className="mx-1.5 text-ui-12 text-destructive">
            {error ?? form.error}
          </p>
        )}
      </NumberedOptionCard>
      {slots.input &&
        createPortal(
          <div className="coding-prompt-editor">
            <textarea
              ref={composerSurfaceRef}
              aria-label="Tell the agent what to do instead"
              placeholder={placeholder}
              rows={1}
              disabled={disabled}
              value={reason}
              className="aui-composer-input unsloth-composer-input max-h-60 [field-sizing:content] disabled:cursor-not-allowed"
              onChange={(event) =>
                question &&
                run.editAnswer(form.target, [
                  {
                    question_id: question.id,
                    selected_options: [],
                    freeform_text: event.target.value || null,
                  },
                ])
              }
              onKeyDown={(event) => {
                if (
                  event.key !== "Enter" ||
                  event.shiftKey ||
                  event.nativeEvent.isComposing
                )
                  return;
                event.preventDefault();
                if (reason.trim()) void deny();
              }}
            />
          </div>,
          slots.input,
        )}
      {slots.action &&
        reason.trim() &&
        createPortal(
          <Button
            type="button"
            size="icon"
            aria-label="Deny and send"
            title="Deny and send (Enter)"
            disabled={disabled}
            className="aui-composer-send ml-1 size-8 shrink-0 rounded-full"
            onClick={() => void deny()}
          >
            <ArrowUp className="size-4" aria-hidden="true" />
          </Button>,
          slots.action,
        )}
    </div>
  );
}

function ApprovalTitle({
  approval,
  name,
  preview,
}: { approval: Approval; name: string | null; preview: ReturnType<typeof editPreview> | null }) {
  if (name && approval.kind === "command")
    return (
      <>
        <span className="font-semibold">{name}</span> wants to run a command
      </>
    );
  if (approval.kind === "edit" && preview) {
    const folder = fileFolder(approval.path);
    return (
      <span className="flex min-w-0 items-center gap-2">
        <span>{approvalWording(approval).question}</span>
        {folder && (
          <span className="truncate text-ui-12 font-normal text-muted-foreground">
            {folder}
          </span>
        )}
        <DiffCount {...preview.counts} />
      </span>
    );
  }
  return approvalWording(approval).question;
}

function ApprovalBody({
  approval,
  destructive,
  project,
}: { approval: Exclude<Approval, { kind: "edit" }>; destructive: boolean; project: string | null }) {
  const reason = approval.reason && (
    <p className="mx-1.5 mt-0.5 mb-1 font-sans text-ui-13p5 leading-5 break-words text-nav-fg">
      {approval.reason}
    </p>
  );
  if (approval.kind === "tool")
    return (
      <>
        {approval.input === null ? (
          <p role="status" className="mx-1.5 text-ui-12 text-muted-foreground">
            This input is too large to display in full.
          </p>
        ) : (
          <pre
            aria-label="Proposed action"
            dir="ltr"
            tabIndex={0}
            className="mx-1.5 max-h-32 overflow-auto rounded-md bg-panel-input-surface px-3 py-2.5 font-mono text-ui-12 break-all whitespace-pre-wrap"
          >
            {JSON.stringify(approval.input, null, 2)}
          </pre>
        )}
        {reason}
      </>
    );
  const tag = approval.effect ? EFFECT_TAG[approval.effect] : null;
  return (
    <>
      <div
        className={cn(
          "mx-1.5 flex items-start gap-2.5 rounded-md px-3 py-2.5",
          destructive
            ? "bg-coding-amber-tint-strong"
            : "bg-panel-input-surface",
        )}
      >
        <div className="flex min-w-0 flex-1 flex-col gap-0.75">
          <code
            aria-label="Command"
            dir="ltr"
            className="font-mono text-ui-12p5 leading-ui-19 break-all whitespace-pre-wrap"
          >
            <span aria-hidden="true" className="text-muted-foreground">
              ${" "}
            </span>
            {visible(approval.command)}
          </code>
          <span
            className={cn(
              "font-heading text-ui-12",
              destructive ? "text-coding-amber-text" : "text-muted-foreground",
            )}
          >
            {commandWhere(approval, project)}
          </span>
        </div>
        {tag && (
          <span
            className={cn(
              "flex h-5.5 shrink-0 items-center rounded-full bg-card px-2 font-heading text-ui-11p5 whitespace-nowrap",
              destructive
                ? "font-semibold text-coding-amber-text"
                : "font-medium text-chat-icon-fg",
            )}
          >
            {tag}
          </span>
        )}
      </div>
      {reason}
    </>
  );
}

// A file past this many pages shows its change without line numbers.
const FILE_PAGES = 8;

/** A project file's text as it is now; null while reading, or when it cannot be read whole. */
function useFileText(project: string | null, path: string | null) {
  const key = project && path !== null ? `${project}\0${path}` : null;
  const [read, setRead] = useState<{ key: string; text: string | null }>();
  useEffect(() => {
    if (!project || path === null || key === null) return;
    const abort = new AbortController();
    const whole = async () => {
      let text = "";
      let offset = 0;
      let revision: string | undefined;
      for (let page = 0; page < FILE_PAGES; page++) {
        const file = await projectFilesApi.file(
          project,
          path,
          offset,
          revision,
          abort.signal,
        );
        if (file.kind !== "text") return null;
        text += file.text;
        if (file.next_offset === null) return text;
        offset = file.next_offset;
        revision = file.revision;
      }
      return null;
    };
    const settle = (text: string | null) => {
      if (!abort.signal.aborted) setRead({ key, text });
    };
    whole().then(settle, () => settle(null));
    return () => abort.abort();
  }, [project, path, key]);
  return read?.key === key ? read.text : null;
}

function MiniDiff({
  preview: { rows, firstChange },
  write,
}: { preview: ReturnType<typeof editPreview>; write: boolean }) {
  const preview = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const box = preview.current;
    if (!box || firstChange < 1) return;
    const row = box.children[firstChange] as HTMLElement;
    // Opening the goal checks can shrink the diff down to two lines.
    // Keep the edit in sight until the reader scrolls somewhere else.
    let position = box.scrollTop;
    const reveal = () => {
      if (box.scrollTop !== position) return;
      if (row.offsetTop + row.offsetHeight > position + box.clientHeight) {
        box.scrollTop = row.offsetTop - (box.clientHeight - row.offsetHeight) / 2;
        position = box.scrollTop;
      }
    };
    reveal();
    const observer = new ResizeObserver(reveal);
    observer.observe(box);
    return () => observer.disconnect();
  }, [firstChange]);
  return (
    <div
      ref={preview}
      role="region"
      aria-label={
        write ? "New file content" : "Proposed change"
      }
      tabIndex={0}
      dir="ltr"
      // Reserve the decision rows, prompt and footer. An open goal needs its own scroll area too.
      className="relative mx-1.5 max-h-[min(60*var(--spacing),25cqh,max(3rem,100cqh-var(--coding-approval-reserve,25rem)))] overflow-auto rounded-md bg-(--coding-panel-bar) py-1.5 font-mono text-ui-11p5 leading-5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {rows.map((line, index) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: diff rows have no identity beyond their position
        <div
          key={index}
          className={cn(
            "flex min-w-max",
            line.kind === "removed" && "bg-[rgb(229_72_77_/_calc(0.09*var(--contrast-wash-gain,1)))]",
            line.kind === "added" && "bg-[rgb(23_184_139_/_calc(0.10*var(--contrast-wash-gain,1)))]",
          )}
        >
          {line.line !== undefined && (
            <span
              aria-hidden="true"
              className="w-10 shrink-0 pr-2 text-right tabular-nums text-coding-progress-active"
            >
              {line.line}
            </span>
          )}
          <span
            aria-hidden="true"
            className={cn(
              "shrink-0 text-center",
              line.line === undefined ? "w-6" : "w-4",
              line.kind === "removed"
                ? "text-coding-red-text"
                : "text-coding-green-text",
            )}
          >
            {line.kind === "removed" ? "−" : line.kind === "added" ? "+" : ""}
          </span>
          <span className="sr-only">
            {line.kind === "removed"
              ? "Removed: "
              : line.kind === "added"
                ? "Added: "
                : ""}
          </span>
          <span className="pr-3 whitespace-pre text-foreground">
            {line.text}
          </span>
        </div>
      ))}
    </div>
  );
}

export function PendingApproval(props: DecisionProps<"approval">) {
  return <ApprovalDecision key={props.decision.approval.id} {...props} />;
}

export const approvalDecision: DecisionView<"approval"> = {
  Component: PendingApproval,
  ownsInput: true,
};
