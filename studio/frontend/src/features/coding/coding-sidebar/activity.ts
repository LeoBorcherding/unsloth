// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CodingRunState } from "../run-session.ts";
import type { ConversationSummary } from "../run-types.ts";
import {
  type CodingWorkspaceView,
  type Subagent,
  type WaitReason,
  summarySubagents,
  summaryWaitReasons,
  toUpdatedAt,
} from "../workspace-model.ts";

/** What a chat is doing, for the chat list: the open chat's from its run, the
 * others' from the summaries Mimir sends for every conversation it has open. */
export interface ChatActivity {
  /** Everything waiting on the user, from the chat's agent or its subagents. */
  waits: WaitReason[];
  running: boolean;
  /** One line of what it is working on, while it runs. */
  doing: string | null;
  subagents: Subagent[];
  model: string | null;
  /** When its work last stopped, in ms; null while it runs or when unknown. */
  turnEndedAt: number | null;
  /** Its newest saved entry, in ms. */
  updatedAt: number | null;
}

/** While running: the plan step it builds, else the task in progress. */
function doing(view: CodingWorkspaceView): string | null {
  const items = view.todos?.items ?? [];
  if (view.status.kind !== "running" || items.length === 0) return null;
  const current = items.findIndex((item) => item.status === "in_progress");
  if (view.plan?.status === "building") {
    const done = items.filter((item) => item.status === "completed").length;
    const step = current >= 0 ? current + 1 : Math.min(done + 1, items.length);
    return `Building · step ${step} of ${items.length}`;
  }
  return current >= 0 ? items[current].label : null;
}

export function openChatActivity(
  view: CodingWorkspaceView,
  run: CodingRunState,
): ChatActivity {
  return {
    waits: view.status.kind === "waiting" ? view.status.reasons : [],
    running: view.status.kind === "running",
    doing: doing(view),
    subagents: view.subagents,
    model: run.native?.configuration.model ?? null,
    turnEndedAt: null,
    updatedAt: toUpdatedAt(run.native?.info.updated_at),
  };
}

/** Its newest entry after its work stopped marks the end of a turn. */
export function summaryActivity(summary: ConversationSummary): ChatActivity {
  const subagents = summarySubagents(summary);
  const running =
    summary.running || subagents.some((agent) => agent.status === "running");
  const updatedAt = toUpdatedAt(summary.updated_at);
  return {
    waits: summaryWaitReasons(summary.waiting),
    running,
    doing: running ? (summary.todos?.in_progress ?? null) : null,
    subagents,
    model: null,
    turnEndedAt: running ? null : updatedAt,
    updatedAt,
  };
}

export type Activities = Readonly<Record<string, ChatActivity>>;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

function summary(value: unknown): ConversationSummary | null {
  return isRecord(value) &&
    typeof value.conversation_id === "string" &&
    typeof value.running === "boolean" &&
    Array.isArray(value.waiting) &&
    value.waiting.every((wait) => isRecord(wait) && isRecord(wait.source)) &&
    Array.isArray(value.children) &&
    value.children.every(
      (child) =>
        isRecord(child) &&
        typeof child.handle === "string" &&
        typeof child.attempt === "number",
    )
    ? (value as unknown as ConversationSummary)
    : null;
}

/** One event of the backend's summary stream applied to what the list knows. */
export function applySummaryEvent(
  activity: Activities,
  event: unknown,
): Activities {
  if (!isRecord(event)) return activity;
  if (event.type === "reset" && Array.isArray(event.summaries))
    return Object.fromEntries(
      event.summaries.flatMap((value) => {
        const known = summary(value);
        return known ? [[known.conversation_id, summaryActivity(known)]] : [];
      }),
    );
  const known = event.type === "summary" ? summary(event.summary) : null;
  if (known)
    return { ...activity, [known.conversation_id]: summaryActivity(known) };
  if (
    event.type === "summary_closed" &&
    typeof event.conversation_id === "string"
  ) {
    const { [event.conversation_id]: _, ...rest } = activity;
    return rest;
  }
  return activity;
}
