// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { cn } from "@/lib/utils";
import {
  ArrowUpRight,
  Ban,
  Check,
  CircleHelp,
  CircleX,
  LoaderCircle,
  Map as MapIcon,
  Minus,
} from "lucide-react";
import {
  Fragment,
  type ReactNode,
  useState,
  useSyncExternalStore,
} from "react";
import type { PanelView } from "./panel-controller";
import { clockTime } from "./goal";
import { PanelEmpty } from "./panel-empty";
import { InlineCode } from "./plan-card";
import {
  type DiffLine,
  type StepStatus,
  lineDiff,
  stageLabel,
  stepStatus,
} from "./plan-model";
import type { CodingRun } from "./run-session";
import { Chip, ProgressSegments } from "./ui";
import { todoCounts } from "./todos";
import { type Plan, type PlanStep, toPlan, todoList } from "./workspace-model";

type NumberedRevision = Plan["revisions"][number];

const statusChips: Record<Plan["status"], { label: string; icon: ReactNode }> =
  {
    ready: { label: "Ready", icon: <MapIcon strokeWidth={2} /> },
    building: {
      label: "Building",
      icon: <LoaderCircle className="animate-spin" strokeWidth={2.5} />,
    },
    done: {
      label: "Done",
      icon: <Check className="text-primary" strokeWidth={2.5} />,
    },
    abandoned: { label: "Abandoned", icon: <Ban strokeWidth={2} /> },
    elsewhere: {
      label: "Implementing in another chat",
      icon: <ArrowUpRight strokeWidth={2} />,
    },
  };

function CurrentPlan({ run }: { run: CodingRun }) {
  const state = useSyncExternalStore(run.subscribe, run.getSnapshot);
  const plan = toPlan(state);
  if (plan) return <PlanView plan={plan} />;
  // Build mode can publish tasks without drafting a Markdown plan.
  const todos = todoList(state);
  if (!todos?.items.length)
    return <PanelEmpty icon={MapIcon} title="No plan in this chat yet" />;
  const { completed } = todoCounts(todos);
  return (
    <article
      className="flex min-h-0 flex-1 flex-col overflow-y-auto px-4.5 pt-4 pb-3.5 font-heading"
      aria-label="Plan"
      data-testid="coding-plan-panel"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="text-ui-16 font-semibold">Steps</h3>
        <span className="text-ui-12p5 text-muted-foreground">
          {completed} of {todos.items.length} done
        </span>
      </div>
      {todos.items.map((item) => (
        <StepRow
          key={item.number}
          number={item.number}
          step={{
            title: item.label,
            detail: "",
            file: null,
            status: stepStatus[item.status],
          }}
        />
      ))}
    </article>
  );
}

/** The plan beside the chat: where it stands, its steps, how it changed and what was decided. */
function PlanView({ plan }: { plan: Plan }) {
  const chip = statusChips[plan.status];
  const decisions = plan.decisions;
  return (
    <article
      className="flex min-h-0 flex-1 flex-col overflow-y-auto pb-1 font-heading"
      aria-label="Plan"
      data-testid="coding-plan-panel"
    >
      <div className="flex flex-col gap-2 px-4.5 pt-4 pb-3.5">
        <div className="flex min-w-0 items-center gap-2">
          <h3 className="min-w-0 flex-1 truncate text-ui-16 font-semibold">
            {plan.title}
          </h3>
          <Chip variant="meta" icon={chip.icon}>
            {chip.label}
          </Chip>
        </div>
        <PlanStanding plan={plan} />
      </div>
      {plan.steps ? (
        <PanelSection title="Steps" className="pt-3 pb-1.5">
          {plan.steps.map((step, index) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: steps are positional in one plan.
            <StepRow key={index} step={step} number={index + 1} />
          ))}
        </PanelSection>
      ) : (
        plan.document.parts.map(
          (part, index) =>
            part.kind === "section" && (
              <PanelSection
                // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional in one plan.
                key={index}
                title={part.title ?? "Plan"}
                className="pt-3 pb-1.5"
              >
                <MarkdownPreview
                  markdown={part.markdown}
                  className="max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 font-sans text-ui-13 leading-5 text-nav-fg"
                />
              </PanelSection>
            ),
        )
      )}
      {plan.revisions.length > 0 && (
        <PanelSection title="Revisions" className="pt-2.5 pb-3">
          {plan.revisions
            .map((revision, index) => (
              <RevisionRow
                key={revision.version}
                revision={revision}
                current={revision.version === plan.version}
                previous={plan.revisions[index - 1] ?? null}
              />
            ))
            .reverse()}
        </PanelSection>
      )}
      {decisions.length > 0 && (
        <PanelSection title="Decided along the way" className="pt-2.5 pb-4">
          {decisions.map((decision, index) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: answers are positional in one plan.
              key={index}
              className="flex min-h-7.5 min-w-0 items-center gap-2.5 text-ui-13 text-nav-fg"
            >
              <CircleHelp
                aria-hidden="true"
                className="size-3.5 shrink-0 text-muted-foreground"
                strokeWidth={1.75}
              />
              <span className="min-w-0 break-words">
                {decision.prompt}
                {decision.choices.map((choice) => (
                  <Fragment key={choice}>
                    {" "}
                    <code className="rounded-[4px] bg-secondary px-[calc(5px*var(--ui-space-scale,1))] font-mono text-ui-11p5">
                      {choice}
                    </code>
                  </Fragment>
                ))}
                {decision.text && ` ${decision.text}`}
              </span>
            </div>
          ))}
        </PanelSection>
      )}
    </article>
  );
}

/** "Step 2 of 4 · v2 approved by you at 10:24" while building; what the plan holds before. */
function PlanStanding({ plan }: { plan: Plan }) {
  const progress = plan.progress;
  const approvedTime = clockTime(plan.approvedAt);
  const approved =
    plan.version !== null &&
    (plan.status === "building" || plan.status === "done")
      ? `v${plan.version} approved by you${approvedTime ? ` at ${approvedTime}` : ""}`
      : null;
  const steps = plan.steps?.length ?? 0;
  const files = plan.document.files;
  const parts = progress
    ? [
        plan.status === "done"
          ? `${progress.done} of ${progress.total} steps done`
          : `Step ${progress.step} of ${progress.total}`,
        approved,
      ]
    : [
        approved,
        steps ? `${steps} ${steps === 1 ? "step" : "steps"}` : null,
        files ? `names ${files} ${files === 1 ? "file" : "files"}` : null,
      ];
  const line = parts.filter(Boolean).join(" · ");
  if (!line && !progress) return null;
  return (
    <div className="flex min-w-0 items-center gap-2.5 text-ui-12p5 text-muted-foreground">
      {progress && (
        <ProgressSegments
          wide={true}
          total={progress.total}
          done={progress.done}
          active={progress.active !== null}
          label={`Step ${progress.step} of ${progress.total}`}
        />
      )}
      <span className="min-w-0 truncate">{line}</span>
    </div>
  );
}

function PanelSection({
  title,
  className,
  children,
}: { title: string; className: string; children: ReactNode }) {
  return (
    <section className={cn("flex flex-col px-4.5", className)}>
      <h4 className="flex h-5.5 items-start text-ui-12 font-medium text-muted-foreground">
        {title}
      </h4>
      {children}
    </section>
  );
}

const stepIcons: Record<StepStatus, ReactNode> = {
  done: <Check className="size-3.5 text-primary" strokeWidth={2.5} />,
  active: (
    <LoaderCircle
      className="size-3.5 animate-spin text-nav-fg"
      strokeWidth={2.25}
    />
  ),
  pending: (
    <span className="size-2.5 rounded-full border-[1.5px] border-coding-hollow" />
  ),
  failed: <CircleX className="size-3.5 text-coding-red-text" strokeWidth={2} />,
  cancelled: (
    <Minus className="size-3.5 text-muted-foreground" strokeWidth={2} />
  ),
};
const stepWords: Record<StepStatus, string | null> = {
  done: null,
  active: "in progress",
  pending: null,
  failed: "failed",
  cancelled: "cancelled",
};
const stepNames: Record<StepStatus, string> = {
  done: "Done",
  active: "In progress",
  pending: "Not started",
  failed: "Failed",
  cancelled: "Cancelled",
};

function StepRow({ step, number }: { step: PlanStep; number: number }) {
  const words = step.status ? stepWords[step.status] : null;
  return (
    <div
      className="flex min-w-0 gap-2.5 py-1.75"
      data-step-status={step.status ?? undefined}
    >
      <span
        role="img"
        aria-label={step.status ? stepNames[step.status] : `Step ${number}`}
        className="grid h-4.5 w-4 shrink-0 place-items-center text-ui-11p5 font-semibold text-muted-foreground tabular-nums"
      >
        {step.status ? stepIcons[step.status] : number}
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span
          className={cn(
            "break-words text-ui-13p5 leading-4.5",
            step.status === "active" && "font-medium",
            step.status === "pending" ? "text-nav-fg" : "text-foreground",
          )}
        >
          <InlineCode text={stageLabel(step)} />
        </span>
        {(step.file || words) && (
          <span className="flex min-w-0 items-center gap-1.5 text-ui-12 text-muted-foreground">
            {step.file && (
              <span className="min-w-0 truncate font-mono text-ui-11">
                {step.file}
              </span>
            )}
            {words && <span className="shrink-0">{words}</span>}
          </span>
        )}
      </span>
    </div>
  );
}

function RevisionRow({
  revision,
  current,
  previous,
}: {
  revision: NumberedRevision;
  current: boolean;
  previous: NumberedRevision | null;
}) {
  const [comparing, setComparing] = useState(false);
  const first = revision.version === 1;
  // Feedback's time when it led to this revision, else when it was proposed.
  const time = clockTime(
    revision.feedback ? revision.feedbackAt : revision.at,
  );
  return (
    <div
      className="flex min-w-0 gap-2.5 py-1.5"
      data-testid="coding-plan-revision"
    >
      <span
        className={cn(
          "grid h-5 w-6.5 shrink-0 place-items-center rounded-[6px] text-ui-11 font-semibold",
          current
            ? "coding-glass-on bg-card text-foreground ring-1 ring-ring-strong ring-inset"
            : "coding-glass bg-secondary text-chat-icon-fg",
        )}
      >
        v{revision.version}
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span
          className={cn(
            "break-words text-ui-13 leading-4.5",
            current ? "text-foreground" : "text-nav-fg",
          )}
        >
          {first ? "First draft" : (revision.feedback ?? "Revised")}
        </span>
        {(previous || time) && (
          <span className="text-ui-12 text-muted-foreground">
            {[revision.feedback && "Your feedback", time]
              .filter(Boolean)
              .join(" · ")}
            {previous && (
              <>
                {(revision.feedback || time) && " · "}
                <button
                  type="button"
                  aria-expanded={comparing}
                  onClick={() => setComparing((open) => !open)}
                  className="rounded text-nav-fg underline underline-offset-2 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  {comparing
                    ? "Hide changes"
                    : `Compare with v${previous.version}`}
                </button>
              </>
            )}
          </span>
        )}
        {comparing && previous && (
          <RevisionDiff
            lines={lineDiff(previous.plan.markdown, revision.plan.markdown)}
          />
        )}
      </span>
    </div>
  );
}

const marks = { added: "+", removed: "−", same: " " } as const;

/** Changed lines with two lines of context; longer unchanged runs fold to a count. */
function RevisionDiff({ lines }: { lines: DiffLine[] }) {
  const near = (index: number) =>
    lines
      .slice(Math.max(0, index - 2), index + 3)
      .some((line) => line.kind !== "same");
  const rows: ReactNode[] = [];
  let skipped = 0;
  lines.forEach((line, index) => {
    if (line.kind === "same" && !near(index)) {
      skipped++;
      return;
    }
    if (skipped)
      rows.push(
        // biome-ignore lint/suspicious/noArrayIndexKey: diff lines are positional in one comparison.
        <div key={`skip-${index}`} className="px-2 text-muted-foreground">
          {skipped} unchanged {skipped === 1 ? "line" : "lines"}
        </div>,
      );
    skipped = 0;
    rows.push(
      <div
        // biome-ignore lint/suspicious/noArrayIndexKey: diff lines are positional in one comparison.
        key={index}
        className={cn(
          "flex gap-2 px-2 whitespace-pre-wrap break-words",
          line.kind === "added" && "bg-primary/10 text-coding-green-text",
          line.kind === "removed" && "bg-destructive/10 text-coding-red-text",
        )}
      >
        <span aria-hidden="true" className="shrink-0 select-none">
          {marks[line.kind]}
        </span>
        <span className="sr-only">
          {line.kind === "same" ? "" : `${line.kind}: `}
        </span>
        <span className="min-w-0">{line.text}</span>
      </div>,
    );
  });
  if (skipped)
    rows.push(
      <div key="skip-end" className="px-2 text-muted-foreground">
        {skipped} unchanged {skipped === 1 ? "line" : "lines"}
      </div>,
    );
  return (
    <div className="mt-1.5 max-h-72 overflow-auto rounded-xl bg-secondary/60 py-1.5 font-mono text-ui-11p5 leading-ui-18 dark:bg-panel-input-surface">
      {rows}
    </div>
  );
}

export const planPanel: PanelView<"plan"> = {
  title: () => "Plan",
  Body: ({ host }) => (host.run ? <CurrentPlan run={host.run} /> : null),
};
