// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Side panel fixtures for smoke-coding-harness.html: the real panel shell over a fixture run.

import { SidebarProvider } from "@/components/ui/sidebar";
import { createChildView } from "@/features/coding/child-view";
import { CodingWorkspace } from "@/features/coding/coding-workspace";
import {
  type PanelTarget,
  useCodingPanel,
} from "@/features/coding/panel-controller";
import type { CodingRun } from "@/features/coding/run-session";
import { useEffect, useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";
import { childAttempt, runState } from "./tests/helpers/coding-fixtures";

function fixtureRun(): CodingRun {
  const never = () => new Promise<never>(() => {});
  const view = createChildView("chat", {
    readEntries: never,
    readPublicEntry: never,
    readChild: never,
  });
  view.capture(
    [
      childAttempt("runner", {
        presentation: {
          agent_id: "runner",
          attempt: 1,
          agent: "Test runner",
          description: "Run the hub tests and report failures",
          status: "running",
          elapsed_ms: 72_000,
        },
      }),
      childAttempt("explore", {
        status: "completed",
        presentation: {
          agent_id: "explore",
          attempt: 1,
          agent: "Explore",
          description: "Find other retry paths",
          status: "completed",
          elapsed_ms: 51_000,
        },
      }),
      childAttempt("docs", {
        status: "stopped",
        ended_by: { kind: "user", message: null },
        presentation: {
          agent_id: "docs",
          attempt: 1,
          agent: "Docs check",
          description: "Check the docs for the resume flag",
          status: "stopped",
          elapsed_ms: 12_000,
        },
      }),
    ],
    [],
  );
  view.setConnected(true);
  const state = runState();
  return {
    childView: view,
    subscribe: () => () => {},
    getSnapshot: () => state,
  } as unknown as CodingRun;
}

function Opens({ targets }: { targets: PanelTarget[] }) {
  const panel = useCodingPanel();
  // biome-ignore lint/correctness/useExhaustiveDependencies: Opens once, after layout, like a person clicking.
  useEffect(() => {
    const timer = setTimeout(() => {
      for (const target of targets) panel.open(target);
    }, 200);
    return () => clearTimeout(timer);
  }, []);
  return null;
}

export function Shell({ targets }: { targets: PanelTarget[] }) {
  const [run] = useState(fixtureRun);
  return (
    <SidebarProvider className="min-h-0">
      <div className="flex h-[820px] w-[1080px] overflow-hidden rounded-2xl border border-coding-border">
        <CodingWorkspace run={run} project="/demo" conversation={null}>
          <div className="flex-1 bg-background" />
          <Opens targets={targets} />
        </CodingWorkspace>
      </div>
    </SidebarProvider>
  );
}

export const panelSections: SmokeSection[] = [
  {
    id: "panel-new-tab",
    title: "Side panel · New tab",
    width: 1120,
    render: () => (
      <Shell
        targets={[{ kind: "terminal" }, { kind: "agents" }, { kind: "new" }]}
      />
    ),
  },
  {
    id: "panel-agents",
    title: "Side panel · Agents with other tabs",
    width: 1120,
    render: () => (
      <Shell
        targets={[{ kind: "browser" }, { kind: "plan" }, { kind: "agents" }]}
      />
    ),
  },
];
