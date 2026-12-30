// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ChevronDown,
  ChevronUp,
  CircleSlash,
  LoaderCircle,
  Pause,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import { type ReactNode, useId, useRef, useState } from "react";
import type { StripView } from "./dock-strips";
import { type GoalStripIcon, goalStripModel } from "./goal";
import { GoalCard, changeGoal, pendingGoalText } from "./goal-card";
import { IconButton, PillButton, ProgressSegments, Strip } from "./ui";
import { goalActions } from "./workspace-model";

const icons: Record<GoalStripIcon, ReactNode> = {
  running: <LoaderCircle className="animate-spin" strokeWidth={2.25} />,
  paused: <Pause className="fill-current" strokeWidth={0} />,
  blocked: <TriangleAlert strokeWidth={2} />,
  verified: <ShieldCheck className="text-primary" strokeWidth={2.25} />,
  ended: <CircleSlash strokeWidth={2} />,
};

/** The goal above the composer; its chevron opens the card under it. */
export const goalStrip: StripView<"goal"> = ({ strip, state, run }) => {
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const cardId = useId();
  const goal = strip.goal;
  const pending = pendingGoalText(state);
  if (!goal)
    return (
      <Strip
        tone="neutral"
        icon={<LoaderCircle className="animate-spin" strokeWidth={2.25} />}
        label="Goal"
        body={pending}
      />
    );
  const actions = goalActions(state);
  const model = goalStripModel(goal, actions);
  // The open card repeats the strip, except the text a verified or unexplained blocked goal has only here.
  const inCard =
    goal.status !== "verified" && !(goal.status === "blocked" && !goal.reason);
  const close = () => {
    setOpen(false);
    toggle.current?.focus();
  };
  return (
    <div
      className="peer/goal flex min-h-10 min-w-0 flex-col gap-3 data-[expanded=true]:min-h-28"
      data-expanded={open}
      data-testid="coding-goal"
      data-goal-status={
        goal.status === "paused" && goal.stop === "interrupted"
          ? "interrupted"
          : goal.status
      }
      data-goal-revision={state.native?.goal_controls?.revision}
    >
      <Strip
        tone={model.tone}
        icon={icons[model.icon]}
        label={model.label}
        body={open && inCard ? null : model.body}
        trailing={
          <>
            {!open && model.progress && (
              <span className="@max-[380px]:sr-only">
                <ProgressSegments
                  total={model.progress.total}
                  done={model.progress.met}
                  active={goal.status === "running"}
                  label={`${model.progress.met} of ${model.progress.total} checks met`}
                />
              </span>
            )}
            {!open && model.count && (
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground tabular-nums">
                {model.count}
              </span>
            )}
            {pending ? (
              <output className="shrink-0 whitespace-nowrap px-2 text-ui-12 text-muted-foreground">
                {pending}
              </output>
            ) : open ? null : model.action === "pause" ? (
              <PillButton
                variant="secondary"
                onClick={() => void changeGoal(run, state, "pause")}
              >
                <Pause className="size-2.75 fill-current" strokeWidth={0} />
                Pause
              </PillButton>
            ) : model.action === "resume" ? (
              <PillButton
                variant={model.tone === "amber" ? "primary" : "secondary"}
                className="px-3"
                onClick={() => void changeGoal(run, state, "resume")}
              >
                Resume
              </PillButton>
            ) : null}
            <IconButton
              ref={toggle}
              data-testid="coding-goal-toggle"
              label={
                open ? "Hide goal details" : "Show goal checks and controls"
              }
              aria-expanded={open}
              aria-controls={open ? cardId : undefined}
              onKeyDown={(event) => {
                if (open && event.key === "Escape") {
                  event.stopPropagation();
                  close();
                }
              }}
              onClick={() => setOpen(!open)}
            >
              {open ? (
                <ChevronUp strokeWidth={2} />
              ) : (
                <ChevronDown strokeWidth={2} />
              )}
            </IconButton>
          </>
        }
      />
      {open && (
        <GoalCard
          id={cardId}
          goal={goal}
          state={state}
          run={run}
          onClose={close}
        />
      )}
    </div>
  );
};
