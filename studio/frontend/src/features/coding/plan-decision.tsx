// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ListChecks } from "lucide-react";
import { useState } from "react";
import type { DecisionProps, DecisionView } from "./composer-decisions";
import { ModelTargetPicker } from "./model-target-picker";
import {
  type CodingTarget,
  exactTargetName,
  friendlyModelName,
  useCodingTargets,
} from "./model-targets";
import { plainTitle } from "./plan-model";
import type { NativePlan } from "./plan-types";
import {
  type CodingRun,
  type CodingRunState,
  codingPlanDecisionReason,
} from "./run-session";
import { codingSession } from "./shared-session";
import { type NumberedOption, NumberedOptionCard } from "./ui";

type PlanChoice = "implement" | "fresh_chat" | "keep_planning";

/** Keep planning sends nothing: the user's next message is the feedback. */
function focusPrompt() {
  document
    .querySelector<HTMLTextAreaElement>(
      '[data-testid="coding-composer-surface"] textarea[aria-label="Coding prompt"]',
    )
    ?.focus();
}

export function PlanDecisionPrompt({
  decision,
  state,
  run,
}: Pick<DecisionProps<"plan">, "decision" | "state" | "run">) {
  const plan = decision.plan.native;
  // A new revision starts over on the current model.
  return (
    <PlanDecisionChoices
      key={`${plan.id}:${plan.revision}`}
      state={state}
      run={run}
      plan={plan}
    />
  );
}

function PlanDecisionChoices({
  state,
  run,
  plan,
}: { state: CodingRunState; run: CodingRun; plan: NativePlan }) {
  const origin = state.native?.configuration ?? null;
  // `null` starts the fresh chat on the current model.
  const [target, setTarget] = useState<CodingTarget | null>(null);
  const [picking, setPicking] = useState(false);
  const [starting, setStarting] = useState(false);
  const targets = useCodingTargets(
    state.native?.info.id ?? null,
    origin,
    picking || target !== null,
  );
  const reason = codingPlanDecisionReason(state, plan);
  const freshModel =
    target ??
    (origin?.provider && origin.model
      ? { provider: origin.provider, model: origin.model }
      : null);
  const choose = (choice: PlanChoice) => {
    if (choice === "implement") void run.decidePlan(plan, "implement");
    else if (choice === "keep_planning") focusPrompt();
    else if (freshModel) {
      setStarting(true);
      void codingSession
        .implementPlanWithModel(state, plan, {
          provider: freshModel.provider,
          model: freshModel.model,
        })
        // Success replaces this conversation's view; failure shows on the page.
        .finally(() => setStarting(false));
    }
  };
  // Only answers that work now. Keep planning always does: it only moves to the prompt.
  const options: NumberedOption[] = [
    ...(reason
      ? []
      : [
          {
            id: "implement",
            label: "Implement",
            detail: "Build it here, in this chat",
          },
        ]),
    ...(reason || !freshModel
      ? []
      : [
          {
            id: "fresh_chat",
            label: "Implement in a fresh chat",
            detail: "Plan only, context cleared",
            trailing: (
              <ModelTargetPicker
                targets={targets}
                origin={origin}
                value={target}
                onChange={setTarget}
                open={picking}
                onOpenChange={setPicking}
                includeOrigin={true}
                label="Search models for the fresh chat"
                align="end"
              >
                <button
                  type="button"
                  disabled={starting}
                  aria-label={`Change the model for the fresh chat. Now: ${target ? exactTargetName(target) : `current model, ${targets.originName}`}`}
                  title={target ? exactTargetName(target) : targets.originName}
                  data-testid="coding-plan-fresh-model"
                  className="inline-flex h-7 shrink-0 items-center rounded-full px-1 font-heading text-ui-12 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:text-foreground pointer-coarse:h-11"
                >
                  {target ? friendlyModelName(target.name) : "Change model"}
                </button>
              </ModelTargetPicker>
            ),
          },
        ]),
    {
      id: "keep_planning",
      label: "Keep planning",
      detail: "Tell the agent what to change",
    },
  ];
  return (
    <div data-testid="coding-plan-decision">
      <NumberedOptionCard
        icon={<ListChecks strokeWidth={1.75} />}
        title="What should happen with this plan?"
        subtitle={null}
        pager={null}
        label={plainTitle(plan.name)}
        options={options}
        disabled={starting}
        onChoose={(option) => choose(option.id as PlanChoice)}
      >
        {reason && (
          <output className="mx-1.5 block text-ui-12 text-muted-foreground">
            {reason}
          </output>
        )}
      </NumberedOptionCard>
    </div>
  );
}

export const planDecision: DecisionView<"plan"> = {
  Component: PlanDecisionPrompt,
  ownsInput: false,
};
