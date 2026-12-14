// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ChevronUp,
  LoaderCircle,
  Map as MapIcon,
  PanelRight,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { StripView } from "./dock-strips";
import { useCodingPanel } from "./panel-controller";
import { plainTitle, stageLabel } from "./plan-model";
import { codingPlanDecisionReason } from "./run-session";
import { IconButton, PillButton, ProgressSegments, Strip } from "./ui";
import type { Plan } from "./workspace-model";

const cardSelector = (plan: Plan) =>
  `[data-testid="coding-current-plan"][data-plan-id="${CSS.escape(plan.id)}"]`;

/** The plan card has scrolled up out of view, or is not on the page at all. */
function useScrolledPast(selector: string, rows: unknown): boolean {
  const [past, setPast] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: new rows can mount or move the card.
  useEffect(() => {
    const card = document.querySelector(selector);
    if (!card || typeof IntersectionObserver === "undefined") {
      setPast(!card);
      return;
    }
    const observer = new IntersectionObserver(([entry]) =>
      setPast(
        !entry.isIntersecting &&
          entry.boundingClientRect.bottom < window.innerHeight / 2,
      ),
    );
    observer.observe(card);
    return () => observer.disconnect();
  }, [selector, rows]);
  return past;
}

export const planStrip: StripView<"plan"> = ({ strip, state, run }) => {
  const panel = useCodingPanel();
  const { plan } = strip;
  const past = useScrolledPast(cardSelector(plan), state.rows);
  if (plan.status === "ready") {
    if (!past) return null;
    const steps = plan.steps?.length ?? 0;
    const decidable = !codingPlanDecisionReason(state, plan.native);
    return (
      <Strip
        tone="neutral"
        icon={<MapIcon strokeWidth={1.75} />}
        label="Plan ready"
        body={plan.title}
        trailing={
          <>
            {steps > 0 && (
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground">
                {steps} {steps === 1 ? "step" : "steps"}
              </span>
            )}
            {decidable && (
              <PillButton
                variant="primary"
                className="h-7 px-3"
                onClick={() => void run.decidePlan(plan.native, "implement")}
              >
                Implement
              </PillButton>
            )}
            <IconButton
              label="Show plan"
              onClick={() =>
                document
                  .querySelector(cardSelector(plan))
                  ?.scrollIntoView({ block: "start", behavior: "smooth" })
              }
            >
              <ChevronUp strokeWidth={2} />
            </IconButton>
          </>
        }
      />
    );
  }
  const progress = plan.progress;
  const step = progress ? plan.steps?.[progress.step - 1] : undefined;
  return (
    <Strip
      tone="neutral"
      icon={<LoaderCircle className="animate-spin" strokeWidth={2.25} />}
      label="Building"
      body={step ? plainTitle(stageLabel(step)) : plan.title}
      trailing={
        <>
          {progress && (
            <>
              <ProgressSegments
                total={progress.total}
                done={progress.done}
                active={progress.active !== null}
                label={`Step ${progress.step} of ${progress.total}`}
              />
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground tabular-nums">
                {progress.step}/{progress.total}
              </span>
            </>
          )}
          <IconButton
            label="Open the plan in the side panel"
            onClick={() => panel.open({ kind: "plan" })}
          >
            <PanelRight strokeWidth={1.75} />
          </IconButton>
        </>
      }
    />
  );
};
