// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// /goal for smoke-coding-harness.html: the command menu, the draft in a composer shell, and the
// strip and card in each phase. Copy here is fixture content.

import { CodingSurface } from "@/features/coding/coding-surface";
import { ComposerDecisionHost } from "@/features/coding/composer-decisions";
import { composerToolbarChips } from "@/features/coding/composer-toolbar";
import { goalStrip } from "@/features/coding/goal-strip";
import { createInputDraft } from "@/features/coding/input";
import { CompletionList } from "@/features/coding/mention-list";
import { CodingPanel } from "@/features/coding/panel-controller";
import type { CodingRun, CodingRunState } from "@/features/coding/run-session";
import type {
  CodingRow,
  NativeGoal,
  NativeGoalEvent,
  NativeState,
} from "@/features/coding/run-types";
import { TranscriptBlocks } from "@/features/coding/transcript";
import {
  latestWindow,
  projectTranscript,
} from "@/features/coding/transcript-model";
import {
  type ComposerDecision,
  composerDecision,
  dockStrips,
} from "@/features/coding/workspace-model";
import { Command } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Composer } from "./smoke-coding-harness-approvals";
import type { SmokeSection } from "./smoke-coding-harness-main";
import { planning } from "./smoke-coding-harness-plan";
import { runState } from "./tests/helpers/coding-fixtures";

const objective = "Make model downloads resume after a dropped connection";

const criteria = [
  "Partial file survives a dropped connection",
  "Download resumes with a Range request",
  "Hub test suite passes",
  "Independent reviewer confirms",
];
const evidence = [
  "test_partial_kept passed",
  "test_resume_after_drop got 206",
  "9 passed in 6.8s",
  "no changes requested in the transcript",
];
const met = (count: number) =>
  criteria.map((text, index) => ({
    text,
    evidence: index < count ? evidence[index] : null,
  }));

const goal = (overrides: Partial<NativeGoal>): NativeGoal => ({
  id: "goal-1",
  revision: 3,
  objective,
  done_when: met(1),
  phase: "active",
  cause: "started",
  reason: null,
  review_gap: null,
  rounds: 3,
  max_rounds: 30,
  started_at: new Date(Date.now() - 252_000).toISOString(),
  completion: null,
  alternative: null,
  accepted_alternatives: [],
  ...overrides,
});

const controls = (admitted: string[]): NativeState["goal_controls"] => ({
  revision: "rev",
  actions: (["start", "edit", "pause", "resume", "clear"] as const).map(
    (action) => ({
      action,
      admitted: admitted.includes(action),
      reason: null,
    }),
  ),
});

const state = (
  native: NativeGoal | null,
  admitted: string[],
  rows: CodingRow[] = [],
) => runState({ rows }, { goal: native, goal_controls: controls(admitted) });

const firstCheckMet: CodingRow = {
  id: "met",
  kind: "goal",
  text: "",
  request_id: null,
  at: "2026-12-01T10:46:00Z",
  goal_event: { kind: "criteria_met", newly_met: [0], goal: goal({}) },
};
const running = state(goal({}), ["edit", "pause", "clear"], [firstCheckMet]);
const paused = state(goal({ phase: "paused", cause: "user_paused" }), [
  "edit",
  "resume",
  "clear",
]);
const turnLimit = state(
  goal({ phase: "paused", cause: "round_limit", rounds: 30 }),
  ["edit", "clear"],
);
const blocked = state(
  goal({
    phase: "blocked",
    cause: "blocked",
    rounds: 2,
    reason:
      "The gated test model needs a Hugging Face token. Add HF_TOKEN under Settings › Secrets.",
    alternative: "Use public mirror",
  }),
  ["edit", "resume", "clear"],
);
const blockedLong = state(
  goal({
    phase: "blocked",
    cause: "blocked",
    rounds: 2,
    reason:
      "The test needs the API token's first four characters, which only you can read.",
    alternative:
      "You paste the token value (or just its first four characters) here and I write it to the file",
  }),
  ["edit", "resume", "clear"],
);
const verified = state(
  goal({
    phase: "complete",
    cause: "review_accepted",
    rounds: 6,
    done_when: met(4),
    started_at: "2026-12-01T10:43:00Z",
    completion: {
      checklist: [],
      limitations: "Checked against the test fixture, not a live mirror.",
      completed_at: "2026-12-01T10:52:12Z",
    },
  }),
  ["start", "clear"],
);
const planUnderReview = planning("review_pending");
/** A running goal under a plan the user reviews: the plan's wording wins. */
const runningUnderPlan: CodingRunState = {
  ...planUnderReview,
  native: planUnderReview.native && {
    ...planUnderReview.native,
    goal: running.native?.goal ?? null,
    goal_controls: running.native?.goal_controls,
  },
};
const drafting: CodingRunState = {
  ...state(null, ["start"]),
  goalDraft: { action: "start" },
};

/** A run whose goal actions stay on the page. */
function useFixtureRun(initial: CodingRunState) {
  const [current, setState] = useState(initial);
  const [run] = useState(
    () =>
      ({
        changeGoal: async () => false,
        draftGoal: (action: "start" | "edit" | null) =>
          setState((prior) => ({
            ...prior,
            goalDraft: action && { action },
          })),
      }) as unknown as CodingRun,
  );
  return { state: current, run };
}

const panel = {
  open() {},
  toggle() {},
  shown: null,
  hasProject: true,
  git: {
    branch: "fix/resume-downloads",
    changedFiles: 6,
    additions: 120,
    deletions: 14,
    baseBranch: "main",
    worktree: false,
  },
  commitActions: [],
  refreshGit() {},
};

/** The strip as the dock shows it; `open` presses its expand button once. */
function GoalDock({
  initial,
  open = false,
}: { initial: CodingRunState; open?: boolean }) {
  const { state: current, run } = useFixtureRun(initial);
  const frame = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (open)
      frame.current
        ?.querySelector<HTMLButtonElement>("button[aria-expanded]")
        ?.click();
  }, [open]);
  const View = goalStrip;
  return (
    <CodingPanel.Provider value={panel}>
      <div ref={frame}>
        {dockStrips(current).map((strip) =>
          strip.kind === "goal" ? (
            <View key="goal" strip={strip} state={current} run={run} />
          ) : null,
        )}
      </div>
    </CodingPanel.Provider>
  );
}

/** The composer shell as the Coding composer lays it out, with the draft typed in. */
function DraftComposer({ typed }: { typed: string }) {
  const { state: current, run } = useFixtureRun(drafting);
  const [input, setInput] = useState<HTMLElement | null>(null);
  const [action, setAction] = useState<HTMLElement | null>(null);
  useEffect(() => {
    const field = input?.querySelector("textarea");
    if (!field) return;
    Object.getOwnPropertyDescriptor(
      HTMLTextAreaElement.prototype,
      "value",
    )?.set?.call(field, typed);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }, [input, typed]);
  const decision = composerDecision(current);
  if (!decision) return <p>No draft</p>;
  return (
    <div className="unsloth-composer-surface">
      <ComposerDecisionHost<ComposerDecision["kind"]>
        decision={decision}
        state={current}
        run={run}
        slots={{ input, action }}
        focusOnArrival={false}
        onReleaseFocus={() => {}}
      />
      <div className="unsloth-composer-line" data-expanded="true">
        <div ref={setInput} className="contents" />
        <div className="unsloth-composer-left">
          {composerToolbarChips.map(({ id, Chip }) => (
            <Chip key={id} state={current} run={run} />
          ))}
        </div>
        <div className="aui-composer-action-wrapper flex min-w-0 shrink items-center gap-1">
          <span ref={setAction} className="contents" />
        </div>
      </div>
    </div>
  );
}

/** The registry's commands for a Studio chat, as the composer lists them. */
const commands = [
  ["plan", "Plan a task"],
  ["goal", "Run an autonomous objective"],
  ["compress", "Compress context (may discard some information)"],
  ["init", "Create project AGENTS.md"],
  ["plugins", "Reload installed plugins"],
].map(([name, description]) => ({
  id: `command:${name}`,
  kind: "command",
  icon: Command,
  label: `/${name}`,
  detail: description,
  disabled: null,
}));

function Menu() {
  return (
    <div className="relative mt-[262px]">
      <CompletionList
        id="smoke-commands"
        label="Commands"
        items={commands}
        active={1}
        status=""
        onSelect={() => {}}
        onActive={() => {}}
      />
    </div>
  );
}

const event = (
  id: string,
  kind: NativeGoalEvent["kind"],
  at: string,
  overrides: Partial<NativeGoal>,
  newlyMet: number[] = [],
): CodingRow => ({
  id,
  kind: "goal",
  text: "",
  request_id: null,
  at: `2026-12-01T${at}:00Z`,
  goal_event: {
    kind,
    newly_met: newlyMet,
    goal: goal({ done_when: met(0), ...overrides }),
  },
});
const threeChecks = met(0).slice(0, 3);
const history: CodingRow[] = [
  event("e1", "started", "10:41", { done_when: threeChecks }),
  {
    id: "u1",
    kind: "user",
    request_id: "r1",
    text: objective,
  },
  event("e2", "edited", "10:43", {}),
  event("e3", "paused", "10:44", {
    phase: "paused",
    cause: "user_paused",
    rounds: 2,
  }),
  event("e4", "resumed", "10:44", { cause: "resumed" }),
  event("e5", "criteria_met", "10:46", { done_when: met(1) }, [0]),
  event("e6", "blocked", "10:48", {
    phase: "blocked",
    reason: "Needs an HF token",
  }),
  event("e7", "alternative_accepted", "10:49", {
    accepted_alternatives: ["Use public mirror"],
  }),
  event("e8", "round_limit", "10:50", {
    phase: "paused",
    cause: "round_limit",
  }),
  event("e9", "verified", "10:52", { rounds: 6, done_when: met(4) }),
];

const noRun = () => {};

/** The real landing composer; tests/studio drive its menu and goal draft. */
function Landing() {
  const [draft] = useState(createInputDraft);
  const [started, setStarted] = useState<string | null>(null);
  return (
    <div className="flex h-[440px] flex-col">
      <CodingSurface
        onRun={noRun}
        conversationId={null}
        runtimeStatus={null}
        draft={draft}
        landing={{
          project: <span className="text-ui-12">unsloth</span>,
          modelPicker: (
            <span className="px-2.5 font-heading text-ui-13p5 font-medium">
              Qwen3.6-35B-A3B
            </span>
          ),
          onStart: () => {},
          onStartGoal: (values) => setStarted(values.objective),
          starting: false,
          blocked: null,
        }}
      />
      {started && <output data-testid="landing-goal-started">{started}</output>}
    </div>
  );
}

export const goalSections: SmokeSection[] = [
  {
    id: "goal-landing",
    title: "New chat: the command menu and a goal started from it",
    width: 640,
    render: () => <Landing />,
  },
  {
    id: "goal-command-menu",
    title: "Commands, with /goal chosen",
    width: 453,
    render: () => <Menu />,
  },
  {
    id: "goal-draft",
    title: "Goal draft in the composer",
    width: 453,
    render: () => <DraftComposer typed={objective} />,
  },
  {
    id: "goal-composer-running",
    title: "Prompt while a goal runs",
    width: 732,
    render: () => <Composer initial={running} />,
  },
  {
    id: "goal-composer-blocked",
    title: "Prompt while a goal is blocked",
    width: 732,
    render: () => <Composer initial={blocked} />,
  },
  {
    id: "goal-composer-plan",
    title: "Prompt while a goal runs and a plan is under review",
    width: 732,
    render: () => <Composer initial={runningUnderPlan} />,
  },
  {
    id: "goal-strip-running",
    title: "Running strip",
    width: 453,
    render: () => <GoalDock initial={running} />,
  },
  {
    id: "goal-card-running",
    title: "Running, opened from the strip",
    width: 453,
    render: () => <GoalDock initial={running} open={true} />,
  },
  {
    id: "goal-card-paused",
    title: "Paused, opened",
    width: 453,
    render: () => <GoalDock initial={paused} open={true} />,
  },
  {
    id: "goal-card-turn-limit",
    title: "Turn limit reached, opened",
    width: 453,
    render: () => <GoalDock initial={turnLimit} open={true} />,
  },
  {
    id: "goal-card-blocked",
    title: "Blocked, opened",
    width: 453,
    render: () => <GoalDock initial={blocked} open={true} />,
  },
  {
    id: "goal-card-blocked-long",
    title: "Blocked, opened, with a long alternative",
    width: 453,
    render: () => <GoalDock initial={blockedLong} open={true} />,
  },
  {
    id: "goal-card-verified",
    title: "Verified, opened",
    width: 453,
    render: () => <GoalDock initial={verified} open={true} />,
  },
  {
    id: "goal-transcript-events",
    title: "Goal events in the transcript",
    width: 453,
    render: () => (
      <div className="flex flex-col gap-1">
        <TranscriptBlocks
          blocks={projectTranscript(history, latestWindow())}
          run={null}
        />
      </div>
    ),
  },
];
