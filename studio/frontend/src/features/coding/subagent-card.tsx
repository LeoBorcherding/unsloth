// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { ChevronDown, PanelRight } from "lucide-react";
import { useEffect, useId, useState, useSyncExternalStore } from "react";
import {
  type ChildAttempt,
  type ChildIdentity,
  launchedAttempt,
  sameChild,
} from "./child-types";
import type { ChildView } from "./child-view";
import { duration } from "./format";
import { useCodingPanel } from "./panel-controller";
import type { CodingRun } from "./run-session";
import type { CodingRow, NativeUserRequest } from "./run-types";
import { agentIcon, agentLine, agentTitle } from "./subagent";
import { Fold, useDisclosure } from "./tool-report";
import type { TranscriptBlock } from "./transcript-model";
import { StatusIcon } from "./ui";
import { type Subagent, toSubagents } from "./workspace-model";

export function useChildState(view: ChildView | null) {
  return useSyncExternalStore(
    view?.subscribe ?? (() => () => {}),
    view?.getSnapshot ?? (() => null),
    view?.getSnapshot ?? (() => null),
  );
}

const NO_REQUESTS: NativeUserRequest[] = [];
const unsubscribed = () => () => undefined;

/** The chat's pending requests; a subagent that asks one reads as waiting. */
export function usePendingRequests(run: CodingRun | null) {
  const read = () => run?.getSnapshot().native?.user_requests ?? NO_REQUESTS;
  return useSyncExternalStore(run?.subscribe ?? unsubscribed, read, read);
}

/** Elapsed time that keeps counting between the harness's reports while the agent runs. */
export function useElapsed(reported: number | null, running: boolean) {
  const [since, setSince] = useState({ reported, at: Date.now() });
  const [now, setNow] = useState(since.at);
  if (since.reported !== reported) setSince({ reported, at: Date.now() });
  const ticking = running && reported !== null;
  useEffect(() => {
    if (!ticking) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [ticking]);
  if (reported === null) return null;
  return ticking ? reported + Math.max(0, now - since.at) : reported;
}

/** One subagent: status, name, what it is doing, elapsed time, open in the panel. */
export function AgentRow({ agent }: { agent: Subagent }) {
  const panel = useCodingPanel();
  const elapsed = useElapsed(
    agent.elapsedMs,
    agent.status === "running" || agent.status === "waiting",
  );
  const line = agentLine(agent);
  return (
    <button
      type="button"
      aria-label={`Open ${agentTitle(agent)} in the side panel: ${line}`}
      data-testid="coding-child-row"
      data-child-handle={agent.identity.handle}
      data-child-attempt={agent.identity.attempt}
      data-child-status={agent.status}
      onClick={() => panel.open({ kind: "agent", child: agent.identity })}
      className="group/agent flex h-10 w-full min-w-0 items-center gap-2.5 pr-2 pl-3.5 text-left font-heading transition-colors hover:bg-panel-input-surface focus-visible:bg-panel-input-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
    >
      <StatusIcon kind={agentIcon[agent.status]} />
      <span className="shrink-0 text-ui-13p5 font-semibold text-foreground">
        {agent.name}
      </span>
      <span className="min-w-0 flex-1 truncate text-ui-13 text-muted-foreground">
        {line}
      </span>
      {elapsed !== null && (
        <span className="shrink-0 text-ui-12 text-muted-foreground tabular-nums">
          {duration(elapsed)}
        </span>
      )}
      <span
        className="grid h-7 min-w-7 shrink-0 place-items-center text-chat-icon-fg"
        aria-hidden="true"
      >
        <PanelRight
          className="size-3.5 group-hover/agent:hidden group-focus-visible/agent:hidden"
          strokeWidth={1.75}
        />
        <span className="hidden h-6 items-center rounded-full bg-accent px-2.25 text-ui-12 font-medium text-foreground group-hover/agent:flex group-focus-visible/agent:flex">
          Open
        </span>
      </span>
    </button>
  );
}

/** Subagent rows in one bordered box, as the transcript and the Agents tab show them. */
export function AgentRows({ agents }: { agents: readonly Subagent[] }) {
  return (
    <ul data-coding-own-fade="" className="coding-glass-panel min-w-0 overflow-hidden rounded-[14px] border border-coding-border bg-coding-strip">
      {agents.map((agent) => (
        <li key={agent.id}>
          <AgentRow agent={agent} />
        </li>
      ))}
    </ul>
  );
}

type Launch = { key: string; row: CodingRow; child: ChildIdentity };

/** The live attempt when the view has it, else what the saved row recorded. */
function attemptOf(launch: Launch, live: readonly ChildAttempt[]) {
  const run = launch.row.tool?.subagent;
  return (
    live.find((attempt) => sameChild(attempt, launch.child)) ??
    launch.row.child ??
    (run ? launchedAttempt({ ...run, attempt: launch.child.attempt }) : null)
  );
}

/** Agents a request started, as one folding card in the transcript. A lifecycle
 * record of an attempt whose launch is out of view shows its row alone. */
export function AgentsCard({
  block,
  run,
}: {
  block: Extract<TranscriptBlock, { kind: "activity" | "child" }>;
  run: CodingRun | null;
}) {
  const state = useChildState(run?.childView ?? null);
  const requests = usePendingRequests(run);
  const rows = useId();
  const [open, toggle] = useDisclosure(block.key, true);
  const launches: Launch[] =
    block.kind === "child"
      ? [block]
      : block.items.flatMap((item) =>
          item.kind === "tool" && item.child
            ? [{ key: item.key, row: item.row, child: item.child }]
            : [],
        );
  const agents = toSubagents(
    launches.flatMap((launch) => attemptOf(launch, state?.attempts ?? []) ?? []),
    requests,
    state?.attempts,
  );
  if (block.kind === "child")
    return (
      <div className="min-w-0" data-reading-key={block.key}>
        <AgentRows agents={agents} />
      </div>
    );
  return (
    <div
      className="flex min-w-0 flex-col gap-2"
      data-reading-key={block.key}
      data-testid="coding-agent-group"
    >
      <button
        type="button"
        aria-expanded={open}
        aria-controls={rows}
        data-reading-control={`activity:${block.key}`}
        onClick={toggle}
        className="flex h-6.5 min-w-0 max-w-full items-center gap-1.5 self-start rounded-md pr-2 text-left text-ui-13 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <span className="flex w-6.25 shrink-0 justify-center">
          <ChevronDown
            className={`size-3.5 transition-transform duration-150 ${open ? "" : "-rotate-90"}`}
            aria-hidden="true"
          />
        </span>
        Started {agents.length} {agents.length === 1 ? "agent" : "agents"}
      </button>
      <Fold open={open} id={rows} className="min-w-0">
        {() => <AgentRows agents={agents} />}
      </Fold>
    </div>
  );
}
