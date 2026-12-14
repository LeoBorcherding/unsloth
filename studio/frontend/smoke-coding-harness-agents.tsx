// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Subagent fixtures for smoke-coding-harness.html: the transcript's agents card and the
// panel's subagent view over a fixture child view. Copy here is fixture content.

import { SidebarProvider } from "@/components/ui/sidebar";
import type { ChildAttempt, ChildEnd } from "@/features/coding/child-types";
import { createChildView } from "@/features/coding/child-view";
import { CodingWorkspace } from "@/features/coding/coding-workspace";
import { useCodingPanel } from "@/features/coding/panel-controller";
import type { CodingRun } from "@/features/coding/run-session";
import type {
  CodingRow,
  EntryPage,
  NativeUserRequest,
} from "@/features/coding/run-types";
import { TranscriptBlocks } from "@/features/coding/transcript";
import {
  latestWindow,
  projectTranscript,
} from "@/features/coding/transcript-model";
import { useEffect, useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";
import { childAttempt, runState } from "./tests/helpers/coding-fixtures";

const cut = (handle: string) => ({
  journal: { child: handle },
  leaf: `${handle}-leaf`,
});

const runner = (extra: Partial<ChildAttempt> = {}) =>
  childAttempt("runner", {
    cut: cut("runner"),
    model: "Qwen3.6-35B-A3B",
    can_modify_workspace: false,
    profile: "test-runner",
    description: "Run the hub tests and report each failure",
    activity: "Found 1 failure · reading the fixture",
    presentation: {
      agent_id: "runner",
      attempt: 1,
      agent: "Test runner",
      description: "Run the hub tests and report each failure",
      status: "running",
      tokens: 18_200,
      elapsed_ms: 72_000,
    },
    ...extra,
  });

const explore = (extra: Partial<ChildAttempt> = {}) =>
  childAttempt("explore", {
    cut: cut("explore"),
    description: "Find other places that retry HTTP downloads",
    presentation: {
      agent_id: "explore",
      attempt: 1,
      agent: "Explore",
      description: "Find other places that retry HTTP downloads",
      status: "running",
      elapsed_ms: 38_000,
    },
    ...extra,
  });

const tool = (
  id: string,
  name: string,
  display_kind: string,
  title: string,
  output: string,
  extra: Partial<NonNullable<CodingRow["tool"]>> = {},
): CodingRow => ({
  id,
  entry_id: id,
  request_id: "child-request",
  kind: "tool",
  tool: {
    invocation_id: id,
    call_id: `call-${id}`,
    request_id: "child-request",
    name,
    title,
    status: "completed",
    output,
    clipped: false,
    quiet: false,
    row_group: null,
    display_kind,
    ...extra,
  },
});

const childRows: CodingRow[] = [
  {
    id: "task",
    entry_id: "task",
    request_id: "child-request",
    kind: "user",
    text: "<delegated_task>\n## Objective\nRun `pytest studio/backend/hub/tests -x -q`. Report each failure with the smallest repro. Don't edit files.\n\n## Constraints\n- Read only\n</delegated_task>\n\n<parent_runtime>\n- Session mode: build\n</parent_runtime>",
  },
  tool(
    "run",
    "shell",
    "shell",
    "Run command",
    "........F\nFAILED tests/test_resume.py::test_resume_after_drop\n  AssertionError: expected status 206, got 200\n1 failed, 8 passed in 6.41s",
    { argument: "pytest hub/tests -x -q" },
  ),
  {
    id: "finding",
    entry_id: "finding",
    request_id: "child-request",
    kind: "assistant",
    text: "`test_resume_after_drop` fails because the fixture server ignores the Range header and sends the whole file. The resume code looks right; the fixture needs to honour Range.",
  },
  tool(
    "read",
    "read_file",
    "file_read",
    "Read: tests/fixtures/server.py",
    "def serve(path):\n    return open(path, 'rb').read()",
  ),
];

/** The panel opened on one agent, over a fixture child view that reads `rows`. */
function fixtureRun(
  children: ChildAttempt[],
  rows: CodingRow[],
  requests: NativeUserRequest[] = [],
): CodingRun {
  const never = () => new Promise<never>(() => {});
  const view = createChildView("chat", {
    readEntries: async (_id, at): Promise<EntryPage> => ({
      cut: at,
      rows,
      older: false,
      newer: false,
      first_id: rows[0]?.entry_id ?? null,
      last_id: rows.at(-1)?.entry_id ?? null,
    }),
    readPublicEntry: never,
    readChild: async () => ({ child: null, outcome: null }),
    messageChild: async () => {},
    stopChild: never,
  });
  view.capture(children, []);
  view.setConnected(true);
  const state = runState({}, { user_requests: requests });
  return {
    childView: view,
    subscribe: () => () => {},
    getSnapshot: () => state,
  } as unknown as CodingRun;
}

function OpensAgent({ handle }: { handle: string }) {
  const panel = useCodingPanel();
  // biome-ignore lint/correctness/useExhaustiveDependencies: Opens once, after layout, like a person clicking.
  useEffect(() => {
    const timer = setTimeout(
      () => panel.open({ kind: "agent", child: { handle, attempt: 1 } }),
      200,
    );
    return () => clearTimeout(timer);
  }, []);
  return null;
}

function AgentPanel({
  agents,
  rows,
  open,
}: { agents: ChildAttempt[]; rows: CodingRow[]; open: string }) {
  const [run] = useState(() => fixtureRun(agents, rows));
  return (
    <SidebarProvider className="min-h-0">
      <div className="flex h-[640px] w-[1000px] overflow-hidden rounded-2xl border border-coding-border">
        <CodingWorkspace
          run={run}
          project="/demo"
          conversation={{
            id: "chat",
            cwd: "/demo",
            title: "Resume interrupted downloads",
          }}
        >
          <div className="flex-1 bg-background" />
          <OpensAgent handle={open} />
        </CodingWorkspace>
      </div>
    </SidebarProvider>
  );
}

/** An agent that starts as the chat mounts, before the panel's first layout,
 * opens itself when "Open agents here when they start" is on. */
function StartsAgent() {
  const [run] = useState(() => fixtureRun([explore()], childRows));
  // biome-ignore lint/correctness/useExhaustiveDependencies: Starts once, on mount.
  useEffect(() => {
    void run.childView.child(runner());
  }, []);
  return (
    <SidebarProvider className="min-h-0">
      <div className="flex h-[640px] w-[1500px] overflow-hidden rounded-2xl border border-coding-border">
        <CodingWorkspace
          run={run}
          project="/demo"
          conversation={{
            id: "chat",
            cwd: "/demo",
            title: "Resume interrupted downloads",
          }}
        >
          <div className="flex-1 bg-background" />
        </CodingWorkspace>
      </div>
    </SidebarProvider>
  );
}

const launch = (child: ChildAttempt): CodingRow => ({
  id: `launch-${child.handle}`,
  request_id: "request",
  kind: "tool",
  tool: {
    invocation_id: `launch-${child.handle}`,
    call_id: `call-${child.handle}`,
    request_id: "request",
    name: "agent",
    title: `${child.presentation?.agent}: ${child.description}`,
    status: "completed",
    output: "",
    clipped: false,
    quiet: false,
    row_group: null,
    display_kind: "agent",
    subagent: child.presentation,
  },
});

/** The transcript's card for a request that started agents. */
function AgentsCardFixture({
  agents,
  requests = [],
}: { agents: ChildAttempt[]; requests?: NativeUserRequest[] }) {
  const [run] = useState(() => fixtureRun(agents, [], requests));
  return (
    <div className="flex w-[620px] flex-col gap-3">
      <TranscriptBlocks
        blocks={projectTranscript(agents.map(launch), latestWindow())}
        run={run}
      />
    </div>
  );
}

const finished = (child: ChildAttempt, activity: string, elapsed: number) => ({
  ...child,
  status: "completed" as const,
  activity,
  presentation: child.presentation && {
    ...child.presentation,
    status: "completed" as const,
    elapsed_ms: elapsed,
  },
});

/** An attempt that ended without completing, as the harness recorded why. */
const ended = (
  child: ChildAttempt,
  status: "stopped" | "failed",
  end: ChildEnd,
): ChildAttempt => ({
  ...child,
  status,
  ended_by: end,
  activity: status === "stopped" ? "Stopped" : "Failed",
  presentation: child.presentation && { ...child.presentation, status },
});

export const agentSections: SmokeSection[] = [
  {
    id: "agents-card-running",
    title: "Transcript · Started 2 agents, both running (screen 01)",
    width: 680,
    render: () => (
      <AgentsCardFixture
        agents={[runner({ activity: null }), explore({ activity: null })]}
      />
    ),
  },
  {
    id: "agents-card-same-profile",
    title: "Transcript · two agents of one profile, told apart by their tasks",
    width: 680,
    render: () => (
      <AgentsCardFixture
        agents={[
          runner(),
          childAttempt("runner-2", {
            ...runner(),
            handle: "runner-2",
            cut: cut("runner-2"),
            description: "Run the CLI tests",
            activity: "Running pytest tests/test_cli.py",
            presentation: {
              ...runner().presentation,
              agent_id: "runner-2",
              description: "Run the CLI tests",
            } as ChildAttempt["presentation"],
          }),
          explore({ activity: null }),
        ]}
      />
    ),
  },
  {
    id: "agents-card-mixed",
    title: "Transcript · one running with activity, one done (screen 02)",
    width: 680,
    render: () => (
      <AgentsCardFixture
        agents={[
          runner(),
          finished(
            explore(),
            "No other retry paths outside hub/workers",
            51_000,
          ),
        ]}
      />
    ),
  },
  {
    id: "agents-card-ended",
    title: "Transcript · one finished, one you stopped, one failed",
    width: 680,
    render: () => (
      <AgentsCardFixture
        agents={[
          finished(
            explore(),
            "No other retry paths outside hub/workers",
            51_000,
          ),
          ended(runner(), "stopped", { kind: "user", message: null }),
          ended(
            childAttempt("docs", {
              ...explore(),
              handle: "docs",
              cut: cut("docs"),
              description: "Check the docs for the resume flag",
              presentation: {
                ...explore().presentation,
                agent_id: "docs",
                agent: "Docs check",
                description: "Check the docs for the resume flag",
              } as ChildAttempt["presentation"],
            }),
            "failed",
            { kind: "failure", message: "Provider returned 500" },
          ),
        ]}
      />
    ),
  },
  {
    id: "agents-card-waiting",
    title: "Transcript · one agent waiting on an approval",
    width: 680,
    render: () => (
      <AgentsCardFixture
        agents={[runner(), explore({ activity: null })]}
        requests={[
          {
            id: "runner-approval",
            questions: [],
            source: { kind: "child", handle: "runner", attempt: 1 },
            approval: {
              tool: "shell",
              cwd: "/demo",
              reason: "Runs a command",
              input: { command: "pytest hub/tests -x -q" },
            },
          },
        ]}
      />
    ),
  },
  {
    id: "subagent-view-running",
    title: "Panel · subagent running, with Stop and its composer (screen 02)",
    width: 1040,
    render: () => (
      <AgentPanel
        agents={[runner(), explore()]}
        rows={childRows}
        open="runner"
      />
    ),
  },
  {
    id: "subagent-opens-on-start",
    title: "Panel · an agent that starts on mount opens itself",
    width: 1540,
    render: () => <StartsAgent />,
  },
  {
    id: "subagent-view-done",
    title: "Panel · subagent finished: no Stop, no composer",
    width: 1040,
    render: () => (
      <AgentPanel
        agents={[
          runner(),
          finished(
            explore(),
            "No other retry paths outside hub/workers",
            51_000,
          ),
        ]}
        rows={childRows}
        open="explore"
      />
    ),
  },
  {
    id: "subagent-view-stopped",
    title: "Panel · subagent you stopped: how it ended, no Stop, no composer",
    width: 1040,
    render: () => (
      <AgentPanel
        agents={[
          ended(runner(), "stopped", { kind: "user", message: null }),
          explore(),
        ]}
        rows={childRows}
        open="runner"
      />
    ),
  },
];
