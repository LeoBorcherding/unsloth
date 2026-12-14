// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Status card fixtures for smoke-coding-harness.html: every state of the pill and the card.

import type { ChildAttempt } from "@/features/coding/child-types";
import type { CodingCommand } from "@/features/coding/command-types";
import { availableCommitActions } from "@/features/coding/commit-actions";
import { CodingPanel, useCodingPanel } from "@/features/coding/panel-controller";
import type { CodingRun, CodingRunState } from "@/features/coding/run-session";
import type {
  NativeState,
  NativeUserRequest,
} from "@/features/coding/run-types";
import type { BackgroundTerminalEntry } from "@/features/coding/run-types";
import type { BackgroundView } from "@/features/coding/status-background";
import { StatusCardView } from "@/features/coding/status-card";
import {
  type GitChangeTotals,
  deriveWorkspace,
  toBackgroundTerminals,
  toGitSummary,
} from "@/features/coding/workspace-model";
import type { SmokeSection } from "./smoke-coding-harness-main";
import {
  childAttempt,
  runState,
  todoList,
} from "./tests/helpers/coding-fixtures";

const tasks = todoList([
  ["completed", "Find where downloads write to disk"],
  ["completed", "Keep the partial file and its ETag"],
  ["completed", "Resume with a Range request"],
  ["in_progress", "Write a dropped-connection test"],
  ["pending", "Run the hub test suite"],
]);
const doneTasks = {
  ...tasks,
  items: tasks.items.map((item) => ({ ...item, status: "completed" as const })),
};

const agent = (
  handle: string,
  name: string,
  description: string,
  extra: Partial<ChildAttempt> & {
    ms: number;
    tokens?: number;
  },
): ChildAttempt =>
  childAttempt(handle, {
    status: extra.status ?? "running",
    activity: extra.activity,
    presentation: {
      agent_id: handle,
      attempt: 1,
      agent: name,
      description,
      status: extra.status ?? "running",
      elapsed_ms: extra.ms,
      tokens: extra.tokens,
    },
  });

const agents = [
  agent("runner", "Test runner", "pytest hub/tests", {
    ms: 72_000,
    activity: "1 failure so far",
  }),
  agent("explore", "Explore", "other retry paths", {
    ms: 38_000,
    activity: "reading hub/services",
  }),
  agent("paths", "Explore", "download code paths", {
    status: "completed",
    ms: 120_000,
    tokens: 14_000,
  }),
];
const longNamed = agent(
  "reviewer",
  "Integration reviewer for the resumable download path",
  "review the resume logic",
  { ms: 50_000, activity: "reading hub/download.py" },
);
const finishedAgents = agents.map((child, index) => ({
  ...child,
  status: "completed" as const,
  presentation: child.presentation && {
    ...child.presentation,
    tokens: [18_000, 9_000, 14_000][index],
  },
}));

const endedAgents: ChildAttempt[] = [
  finishedAgents[2],
  {
    ...finishedAgents[0],
    status: "stopped",
    ended_by: { kind: "user", message: null },
  },
  {
    ...finishedAgents[1],
    status: "failed",
    ended_by: { kind: "failure", message: "Provider returned 500" },
  },
];

const workspace = (
  branch: string,
  totals: GitChangeTotals | null,
  worktree = true,
) =>
  toGitSummary(
    {
      checkout: "/demo",
      branch,
      head: "ea45ad2",
      base: worktree ? "5c1f0e3" : null,
      base_branch: worktree ? "main" : null,
      id: worktree ? "download-resume" : null,
      linked_worktree: worktree,
    },
    totals,
  );
const resume = workspace("feat/download-resume", {
  total: 6,
  additions: 184,
  deletions: 37,
});

const running: Partial<NativeState> = {
  active_request: "r1",
  requests: [{ id: "r1", status: "running", submission_key: null }],
  todos: tasks,
};
const usage = (
  used: number,
  timing: Pick<
    NonNullable<NativeState["usage"]>,
    "execution" | "last_response"
  > = {},
) => ({
  usage: {
    ...timing,
    stale: false,
    context_window: 262_144,
    prompt_tokens: {
      used_prompt_tokens: used,
      confirmed_prompt_tokens: used,
      estimated_tail_tokens: 0,
      provider_confirmed: true,
    },
  },
});
const compact: CodingCommand = {
  name: "compress",
  aliases: ["compact"],
  description: "Compress context",
  argument: null,
  availability: "any",
};

const fixtureRun = {
  executeCommand: async () => {},
} as unknown as CodingRun;

function Card({
  state,
  children = [],
  git = resume,
  pinned,
  agentsPopover,
  background,
}: {
  state: CodingRunState;
  children?: ChildAttempt[];
  git?: ReturnType<typeof toGitSummary>;
  pinned: boolean;
  agentsPopover?: boolean;
  background?: BackgroundView;
}) {
  const view = deriveWorkspace({
    conversationId: "chat",
    run: state,
    children,
    git,
    finishedUnread: false,
  });
  // A checkout that can commit and push, with no remote host for pull requests.
  const panel = {
    ...useCodingPanel(),
    commitActions: availableCommitActions({
      commit: true,
      push: true,
      pull_request: false,
      amend: true,
    }),
  };
  return (
    <CodingPanel.Provider value={panel}>
      <div className="flex min-h-12 justify-end">
        <StatusCardView
          view={view}
          state={state}
          run={fixtureRun}
          pinned={pinned}
          onPinnedChange={() => {}}
          agentsPopover={agentsPopover}
          background={background}
        />
      </div>
    </CodingPanel.Provider>
  );
}

const goal = {
  id: "goal-1",
  objective: "Make downloads resume",
  cause: "started",
  review_gap: null,
  revision: 1,
  done_when: [],
  rounds: 3,
  max_rounds: null,
  alternative: null,
  accepted_alternatives: [],
  started_at: "2026-12-01T10:00:00Z",
};

const finished = runState(
  {
    completion: { request_id: "r1", stop_reason: "end", error: null },
  },
  {
    requests: [{ id: "r1", status: "completed", submission_key: null }],
    todos: doneTasks,
    goal: {
      ...goal,
      phase: "complete",
      cause: "review_accepted",
      reason: null,
      completion: {
        checklist: [{ requirement: "Tests pass", evidence: "12 passed" }],
        limitations: null,
        completed_at: "2026-12-01T10:09:12Z",
      },
    },
    ...usage(126_000, {
      execution: { started_at_ms: null, duration_ms: 552_000 },
      last_response: null,
    }),
  },
);

const command = (
  id: string,
  line: string,
  source: NativeUserRequest["source"],
): NativeUserRequest => ({
  id,
  approval: { tool: "shell", cwd: "/demo", reason: "", input: { command: line } },
  questions: [],
  source,
});
const roundTrip = agent("roundtrip", "Round-trip test", "Check the GGUF export", {
  ms: 41_000,
});
const approval = runState(
  {},
  {
    ...running,
    user_requests: [
      command(
        "ur-1",
        "python -m llama_cpp.convert --outtype q4_k_m ./merged",
        { kind: "main" },
      ),
      command("ur-2", "pytest export/test_gguf.py", {
        kind: "child",
        handle: roundTrip.handle,
        attempt: roundTrip.attempt,
      }),
    ],
  },
);

const terminal = (
  launchId: string,
  command: string,
  url: string | null,
  ms: number,
): BackgroundTerminalEntry => ({
  launch_id: launchId,
  command,
  status: "running",
  duration_ms: ms,
  url,
});
const devServer = terminal("vite", "pnpm dev", "http://localhost:5173/", 400_000);
const watcher = terminal("watch", "pytest-watch hub/tests", null, 183_000);
const runnersWatcher: BackgroundTerminalEntry = {
  ...watcher,
  agent: { kind: "child", handle: "runner", attempt: 1 },
};
const longOwned: BackgroundTerminalEntry = {
  ...terminal(
    "long",
    "python -m pytest hub/tests/test_download_resume.py -k dropped_connection --maxfail=1 -x",
    null,
    185_000,
  ),
  agent: { kind: "child", handle: "reviewer", attempt: 1 },
};
const docs = terminal(
  "docs",
  "python -m http.server 8000 --directory docs/_build/html",
  "http://localhost:8000/",
  65_000,
);
const background = (
  entries: BackgroundTerminalEntry[],
  stopping: string[] = [],
): BackgroundView => ({
  terminals: toBackgroundTerminals(entries, Date.now()),
  stopping,
  onStop: () => {},
});
const working = runState(
  {},
  {
    ...running,
    ...usage(126_000, {
      execution: { started_at_ms: Date.now() - 400_000, duration_ms: null },
      last_response: null,
    }),
  },
);

export const statusSections: SmokeSection[] = [
  {
    id: "status-pill-idle",
    title: "Pill · idle",
    width: 420,
    render: () => (
      <Card
        state={runState()}
        git={workspace("main", { total: 0, additions: 0, deletions: 0 }, false)}
        pinned={false}
      />
    ),
  },
  {
    id: "status-pill-no-branch",
    title: "Pill · idle outside Git",
    width: 420,
    render: () => (
      <Card state={runState({}, usage(126_000))} git={null} pinned={false} />
    ),
  },
  {
    id: "status-pill-working",
    title: "Pill · working",
    width: 420,
    render: () => (
      <Card
        state={runState({}, running)}
        children={agents}
        pinned={false}
      />
    ),
  },
  {
    id: "status-pill-waiting",
    title: "Pill · waiting on you",
    width: 420,
    render: () => (
      <Card
        state={approval}
        children={[roundTrip]}
        git={workspace("feat/gguf-export", {
          total: 3,
          additions: 96,
          deletions: 4,
        })}
        pinned={false}
      />
    ),
  },
  {
    id: "status-pill-blocked",
    title: "Pill · goal blocked",
    width: 420,
    render: () => (
      <Card
        state={runState(
          {},
          {
            goal: {
              ...goal,
              phase: "blocked",
              reason: "needs an HF token",
              completion: null,
            },
          },
        )}
        pinned={false}
      />
    ),
  },
  {
    id: "status-pill-finished",
    title: "Pill · turn finished",
    width: 420,
    render: () => <Card state={finished} pinned={false} />,
  },
  {
    id: "status-pill-agents-hover",
    title: "Pill · hovering the agents segment",
    width: 420,
    render: () => (
      <div className="h-40">
        <Card
          state={runState({}, running)}
          children={agents}
          pinned={false}
          agentsPopover={true}
        />
      </div>
    ),
  },
  {
    id: "status-card-expanded",
    title: "Card · expanded while working",
    width: 340,
    render: () => (
      <Card
        state={runState(
          {},
          {
            ...running,
            ...usage(126_000, {
              execution: { started_at_ms: Date.now() - 72_000, duration_ms: null },
              last_response: { output_tokens: 357, duration_ms: 9_400 },
            }),
          },
        )}
        children={agents}
        pinned={true}
      />
    ),
  },
  {
    id: "status-card-high-context",
    title: "Card · context runs high",
    width: 340,
    render: () => (
      <Card
        state={runState(
          { commands: [compact] },
          { ...usage(225_000), requests: [] },
        )}
        pinned={true}
      />
    ),
  },
  {
    id: "status-card-waiting",
    title: "Card · waiting on you",
    width: 340,
    render: () => (
      <Card
        state={approval}
        children={[roundTrip]}
        git={workspace("feat/gguf-export", {
          total: 3,
          additions: 96,
          deletions: 4,
        })}
        pinned={true}
      />
    ),
  },
  {
    id: "status-card-finished",
    title: "Card · turn finished",
    width: 340,
    render: () => (
      <Card state={finished} children={finishedAgents} pinned={true} />
    ),
  },
  {
    id: "status-card-finished-ended",
    title: "Card · turn finished, one agent stopped and one failed",
    width: 340,
    render: () => (
      <Card state={finished} children={endedAgents} pinned={true} />
    ),
  },
  {
    id: "status-card-expanded-ended",
    title: "Card · expanded while working, one agent stopped and one failed",
    width: 340,
    render: () => (
      <Card
        state={runState(
          {},
          {
            ...running,
            ...usage(126_000, {
              execution: { started_at_ms: Date.now() - 72_000, duration_ms: null },
              last_response: { output_tokens: 357, duration_ms: 9_400 },
            }),
          },
        )}
        children={[longNamed, ...endedAgents.slice(1)]}
        pinned={true}
      />
    ),
  },
  {
    id: "status-card-background",
    title: "Card · a background command serving a page",
    width: 340,
    render: () => (
      <Card
        state={working}
        children={agents}
        pinned={true}
        background={background([devServer])}
      />
    ),
  },
  {
    id: "status-card-background-plain",
    title: "Card · a background command with no page",
    width: 340,
    render: () => (
      <Card
        state={working}
        pinned={true}
        background={background([watcher])}
      />
    ),
  },
  {
    id: "status-card-background-several",
    title: "Card · several background commands, one a subagent's",
    width: 340,
    render: () => (
      <Card
        state={working}
        children={agents}
        pinned={true}
        background={background([devServer, runnersWatcher, docs])}
      />
    ),
  },
  {
    id: "status-card-background-long-owner",
    title: "Card · a long subagent command beside the others",
    width: 340,
    render: () => (
      <Card
        state={working}
        children={[...agents, longNamed]}
        pinned={true}
        background={background([devServer, runnersWatcher, longOwned, docs])}
      />
    ),
  },
  {
    id: "status-card-finished-long-owner",
    title: "Card · turn finished, a long subagent command still running",
    width: 340,
    render: () => (
      <Card
        state={finished}
        children={[...finishedAgents, { ...longNamed, status: "completed" as const }]}
        pinned={true}
        background={background([devServer, longOwned])}
      />
    ),
  },
  {
    id: "status-card-finished-background",
    title: "Card · turn finished, a command still running",
    width: 340,
    render: () => (
      <Card
        state={finished}
        children={finishedAgents}
        pinned={true}
        background={background([devServer])}
      />
    ),
  },
  {
    id: "status-card-finished-stopping",
    title: "Card · turn finished, stopping a command",
    width: 340,
    render: () => (
      <Card
        state={finished}
        children={finishedAgents}
        pinned={true}
        background={background([devServer, runnersWatcher], ["vite"])}
      />
    ),
  },
];
