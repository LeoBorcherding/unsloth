// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { Check, Info, LoaderCircle, Pause } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import {
  type GoalButton,
  goalButtons,
  goalProgress,
  goalStatusLine,
} from "./goal";
import { checkTimes } from "./goal-events";
import { useCodingPanel } from "./panel-controller";
import type { CodingRun, CodingRunState } from "./run-session";
import type { GoalAction, GoalGuidance } from "./run-types";
import { PillButton } from "./ui";
import { type Goal, type GoalCheck, goalActions } from "./workspace-model";

const pendingText: Record<GoalAction, string> = {
  start: "Starting…",
  edit: "Saving…",
  pause: "Pausing…",
  resume: "Resuming…",
  clear: "Clearing…",
};

/** "Pausing…" while a goal change is on its way. */
export function pendingGoalText(state: CodingRunState): string | null {
  const action = state.goalChanging ?? state.reconcilingGoal;
  return action ? pendingText[action] : null;
}

export function changeGoal(
  run: CodingRun,
  state: CodingRunState,
  action: "pause" | "resume" | "clear",
  guidance?: GoalGuidance,
) {
  const revision = state.native?.goal_controls?.revision;
  return revision
    ? run.changeGoal({ revision, action, ...(guidance ? { guidance } : {}) })
    : Promise.resolve(false);
}

const tone = {
  ink: "text-foreground",
  amber: "text-coding-amber-text",
  green: "text-coding-green-text",
};

function useNow(ticking: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!ticking) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [ticking]);
  return now;
}

function CheckGlyph({ status }: { status: GoalCheck["status"] }) {
  if (status === "met")
    return (
      <Check
        className="size-3.5 text-primary"
        strokeWidth={2.5}
        aria-label="Met"
      />
    );
  if (status === "active")
    return (
      <LoaderCircle
        className="size-3.5 animate-spin text-nav-fg"
        strokeWidth={2.25}
        aria-label="Working on it"
      />
    );
  return (
    <span
      role="img"
      aria-label="Not met yet"
      className="size-2.5 rounded-full border-[1.5px] border-coding-hollow"
    />
  );
}

function Checks({
  checks,
  mono,
  times,
}: {
  checks: GoalCheck[];
  mono: boolean;
  /** When each check was met, by its text; the verified card shows none. */
  times: ReadonlyMap<string, string>;
}) {
  return (
    <ul className="flex flex-col">
      {checks.map((check, index) => (
        <li
          // biome-ignore lint/suspicious/noArrayIndexKey: checks are positional and may repeat text.
          key={index}
          className="flex gap-2.5 py-1.5"
        >
          <span className="grid h-4.5 w-3.5 shrink-0 place-items-center">
            <CheckGlyph status={check.status} />
          </span>
          <span className="flex min-w-0 flex-1 flex-col gap-px">
            <span
              className={cn(
                "break-words text-ui-13p5 leading-4.5",
                check.status === "pending" ? "text-nav-fg" : "text-foreground",
                check.status === "active" && "font-medium",
              )}
            >
              {check.text}
            </span>
            {check.evidence && (
              <span
                className={cn(
                  "break-words text-muted-foreground",
                  mono
                    ? "font-mono text-ui-11 leading-4"
                    : "text-ui-12 leading-4",
                )}
              >
                {check.evidence}
                {times.has(check.text) && ` · ${times.get(check.text)}`}
              </span>
            )}
          </span>
        </li>
      ))}
    </ul>
  );
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p className="flex gap-1.75 text-ui-12 leading-4.25 text-muted-foreground">
      <Info
        className="mt-0.5 size-3.25 shrink-0"
        strokeWidth={2}
        aria-hidden={true}
      />
      <span className="min-w-0 break-words">{children}</span>
    </p>
  );
}

const buttonLabel: Record<Exclude<GoalButton, "accept">, string> = {
  pause: "Pause",
  resume: "Resume",
  edit: "Edit goal",
  review: "Review changes",
  new: "New goal",
  clear: "Clear",
};

/** The goal's details and the actions valid right now, under its strip. */
export function GoalCard({
  id,
  goal,
  state,
  run,
  onClose,
}: {
  id: string;
  goal: Goal;
  state: CodingRunState;
  run: CodingRun;
  onClose: () => void;
}) {
  const panel = useCodingPanel();
  const now = useNow(goal.status === "running");
  const status = goalStatusLine(goal, now);
  const progress = goalProgress(goal);
  const buttons = goalButtons(goal, goalActions(state), panel.git !== null);
  const verified = goal.status === "verified";
  // A blocked card leads with what the agent needs; its count is in the status line.
  const checks = goal.status === "blocked" ? [] : goal.checks;
  const waitingReason =
    goal.status === "blocked" || goal.status === "paused" ? goal.reason : null;
  const press = (button: GoalButton) => {
    switch (button) {
      case "pause":
      case "resume":
      case "clear":
        void changeGoal(run, state, button);
        return;
      case "accept":
        void changeGoal(run, state, "resume", { kind: "accept_alternative" });
        return;
      case "edit":
        run.draftGoal("edit");
        onClose();
        return;
      case "new":
        run.draftGoal("start");
        onClose();
        return;
      case "review":
        panel.open({ kind: "changes" });
        return;
    }
  };
  const primary: GoalButton | null =
    goal.status === "blocked"
      ? "resume"
      : goal.status === "verified" || goal.status === "unverified"
        ? "review"
        : null;
  return (
    <section
      id={id}
      aria-label="Goal"
      // biome-ignore lint/a11y/noNoninteractiveTabindex: Scroll the checks by keyboard while an approval is pending.
      tabIndex={0}
      className="coding-glass-panel flex max-h-[min(60dvh,560px)] min-w-0 flex-col overflow-y-auto rounded-2xl border border-coding-border bg-card font-heading text-nav-fg shadow-(--popup-shadow) focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.stopPropagation();
          onClose();
        }
      }}
    >
      <div
        className={cn(
          "flex flex-col px-4 pt-3.5",
          verified ? "gap-1 pb-2.5" : "gap-1.5 pb-3.5",
        )}
      >
        <p className="flex items-center gap-2 text-ui-12p5">
          {goal.status === "running" && (
            <LoaderCircle
              className="size-3.25 animate-spin text-nav-fg"
              strokeWidth={2.25}
              aria-hidden={true}
            />
          )}
          {goal.status === "paused" && (
            <Pause
              className="size-3 fill-current"
              strokeWidth={0}
              aria-hidden={true}
            />
          )}
          <span className={cn("font-semibold", tone[status.tone])}>
            {status.label}
          </span>
          {status.detail.length > 0 && (
            <span className="min-w-0 truncate text-muted-foreground tabular-nums">
              · {status.detail.join(" · ")}
            </span>
          )}
        </p>
        {verified && (
          <p className="text-ui-12p5 text-muted-foreground">
            A separate review read the transcript and judged each check. It did
            not run anything again.
          </p>
        )}
        {goal.status !== "blocked" && !verified && (
          <h3 className="break-words text-ui-16 font-semibold leading-5.5 tracking-[-0.005em] text-foreground">
            {goal.objective}
          </h3>
        )}
        {waitingReason && (
          <p
            className={cn(
              "whitespace-pre-wrap break-words rounded-xl border border-wash-6 px-3 py-2.5 font-sans text-ui-13 leading-4.75 text-nav-fg",
              goal.status === "blocked"
                ? "mt-1.5 bg-coding-amber-tint"
                : "mt-1 coding-wash-faint",
            )}
          >
            {waitingReason}
          </p>
        )}
        {goal.clipped && !verified && (
          <p className="text-ui-12 text-muted-foreground">
            Only the start of this goal is shown.
          </p>
        )}
      </div>
      {checks.length > 0 && (
        <div className={verified ? "px-4 pb-2" : "px-4 pt-2.5 pb-3"}>
          {!verified && (
            <p className="flex h-5.5 items-center justify-between text-ui-12 font-medium text-muted-foreground">
              <span>Checks</span>
              {progress && (
                <span>
                  {progress.met} of {progress.total}
                </span>
              )}
            </p>
          )}
          <Checks
            checks={checks}
            mono={verified}
            times={verified ? new Map() : checkTimes(state.rows, goal.id)}
          />
        </div>
      )}
      <div
        className={cn(
          "flex flex-col gap-2.5 px-4 pb-3.5",
          verified ? "pt-1.5" : "pt-3",
        )}
      >
        {verified && goal.limitations && <Note>{goal.limitations}</Note>}
        {state.goalNotice && (
          <output className="block break-words text-ui-12 text-muted-foreground">
            {state.goalNotice}
          </output>
        )}
        {buttons.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {buttons.map((button) =>
              button === "clear" ? (
                <button
                  key={button}
                  type="button"
                  className="coding-glass-row ml-auto h-7.5 rounded-full px-2.5 text-ui-12p5 font-medium text-nav-fg/80 hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => press(button)}
                >
                  Clear
                </button>
              ) : button === "accept" &&
                (goal.status === "blocked" || goal.status === "paused") ? (
                // A long alternative takes the row's free width before it truncates.
                <PillButton
                  key={button}
                  variant="secondary"
                  size="lg"
                  title={goal.alternative ?? undefined}
                  aria-label={goal.alternative ?? undefined}
                  className="min-w-0 max-w-full shrink"
                  onClick={() => press(button)}
                >
                  <span className="truncate">{goal.alternative}</span>
                </PillButton>
              ) : (
                <PillButton
                  key={button}
                  variant={button === primary ? "primary" : "secondary"}
                  size="lg"
                  onClick={() => press(button)}
                >
                  {button === "pause" && (
                    <Pause className="size-2.75 fill-current" strokeWidth={0} />
                  )}
                  {buttonLabel[button as Exclude<GoalButton, "accept">]}
                </PillButton>
              ),
            )}
          </div>
        )}
        {(goal.status === "running" || goal.status === "paused") && (
          <Note>
            A turn ending doesn't finish the goal. Only the reviewer can close
            it.
          </Note>
        )}
      </div>
    </section>
  );
}
