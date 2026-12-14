// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChildEnd, ChildStatus } from "./child-types.ts";
import type { StatusKind } from "./ui/status-icon.tsx";
import type { Subagent, SubagentStatus } from "./workspace-model.ts";

/** Stop and the message composer act on a live attempt only. */
export const canDirect = (agent: Subagent, connected: boolean) =>
  connected && (agent.status === "running" || agent.status === "waiting");

/** One line of plain text: inline Markdown markers dropped, whitespace collapsed. */
const plainLine = (text: string) =>
  text
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|`+/g, "")
    .replace(/(^|[\s(])\*([^\s*][^*]*?)\*(?=$|[\s).,;:!?])/g, "$1$2")
    .replace(/(^|\n)[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|>[ \t]*)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();

/** Each way an attempt ends without completing: its line, and whether it
 * counts as stopped or failed. */
const ends: Record<
  ChildEnd["kind"],
  { line: string; counts: "stopped" | "failed" }
> = {
  user: { line: "You stopped this agent", counts: "stopped" },
  parent: { line: "Stopped by its parent agent", counts: "stopped" },
  conversation: { line: "Stopped along with the chat", counts: "stopped" },
  goal: { line: "Stopped when its goal paused or ended", counts: "stopped" },
  failure: { line: "Failed", counts: "failed" },
  deadline: { line: "Ran out of time", counts: "failed" },
  restart: { line: "Interrupted by a restart", counts: "stopped" },
};

export const endLine = (end: ChildEnd) =>
  end.kind === "failure" && end.message
    ? `Failed: ${plainLine(end.message)}`
    : ends[end.kind].line;

export const endStatus = (end: ChildEnd) => ends[end.kind].counts;

/** A row's second text: what the agent is doing or how it ended, else its task.
 * One that shares its name leads with its task. A restored attempt never observed
 * live has no trustworthy activity. */
export function agentLine(
  agent: Pick<Subagent, "status" | "task" | "activity" | "label"> &
    Partial<Pick<Subagent, "end">>,
): string {
  const task = plainLine(agent.task);
  if (agent.status === "failed" && !agent.end) return `Failed · ${task}`;
  const activity = agent.end
    ? endLine(agent.end)
    : agent.status === "unknown" || !agent.activity
      ? ""
      : plainLine(agent.activity);
  const doing = activity && activity[0].toUpperCase() + activity.slice(1);
  if (agent.label)
    return [plainLine(agent.label), doing].filter(Boolean).join(" · ");
  return doing || task;
}

/** The name where there is no second line for the task: tabs, headers, who asked. */
export const agentTitle = (agent: Pick<Subagent, "name" | "label">) =>
  agent.label ? `${agent.name} · ${plainLine(agent.label)}` : agent.name;

/** An input in an agent's own transcript: the person's message (framed by the
 * harness as theirs), a delegated task, or a later message from the parent. */
export type AgentInput =
  | { from: "you"; text: string }
  | {
      from: "parent";
      kind: "task" | "message";
      text: string;
      full: string | null;
    };

const USER_GUIDANCE = /^<user_guidance>\n[^\n]*\n([\s\S]*)\n<\/user_guidance>$/;
const OBJECTIVE = /## Objective\n([\s\S]*?)(?=\n\n## |\n<\/delegated_task>|$)/;

export function agentInput(text: string): AgentInput {
  const yours = USER_GUIDANCE.exec(text.trim());
  if (yours) return { from: "you", text: yours[1] };
  const objective = OBJECTIVE.exec(text)?.[1];
  return objective
    ? { from: "parent", kind: "task", text: objective.trim(), full: text }
    : { from: "parent", kind: "message", text, full: null };
}

export const agentIcon: Record<SubagentStatus, StatusKind> = {
  running: "running",
  waiting: "waiting",
  done: "done",
  stopped: "idle",
  failed: "idle",
  unknown: "idle",
};

const endedWords: [SubagentStatus, string][] = [
  ["done", "finished"],
  ["stopped", "stopped"],
  ["failed", "failed"],
];

/** How the ended agents ended, in the Agents tab's terms: finished, stopped,
 * failed, each only when some agent ended that way. */
export const endedAgents = (agents: readonly { status: SubagentStatus }[]) =>
  endedWords.flatMap(([status, word]) => {
    const count = agents.filter((agent) => agent.status === status).length;
    return count ? [{ count, word }] : [];
  });

/** The status chip's words; the waiting state comes from the model. */
export function statusWords(agent: Subagent, status: ChildStatus): string {
  if (agent.status === "waiting") return "Waiting on you";
  if (agent.status === "unknown") return "Status unknown";
  return {
    queued: "Queued",
    running: "Running",
    completed: "Done",
    failed: "Failed",
    deadline: "Timed out",
    stopped: "Stopped",
    interrupted: "Interrupted",
  }[status];
}
