// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Goal changes in the transcript: the harness sends each as a row with empty
// text, and Studio writes its line.

import { clockTime, turns } from "./goal.ts";
import type { CodingRow, NativeGoal, NativeGoalEvent } from "./run-types.ts";
import type { TranscriptBlock } from "./transcript-model.ts";

export type GoalEventIcon =
  | "started"
  | "edited"
  | "paused"
  | "resumed"
  | "cleared"
  | "blocked"
  | "met"
  | "limit"
  | "verified"
  | "accepted";

export interface GoalEventLine {
  icon: GoalEventIcon;
  label: string;
  detail: string | null;
  time: string | null;
}

/** The first of several texts: "a" and 2 more. */
const first = (texts: string[], quote = true) =>
  texts.length === 0
    ? null
    : `${quote ? `"${texts[0]}"` : texts[0]}${texts.length > 1 ? ` and ${texts.length - 1} more` : ""}`;

/** What an edit changed, against the goal the previous event left. */
function editSummary(
  goal: NativeGoal,
  before: NativeGoal | null,
): string | null {
  if (!before) return null;
  const was = new Set(before.done_when.map((item) => item.text));
  const now = new Set(goal.done_when.map((item) => item.text));
  const added = first([...now].filter((text) => !was.has(text)));
  if (added) return `added ${added}`;
  const removed = first([...was].filter((text) => !now.has(text)));
  if (removed) return `removed ${removed}`;
  if (goal.objective !== before.objective) return "new objective";
  if (goal.max_rounds !== before.max_rounds)
    return goal.max_rounds === null
      ? "no turn limit"
      : `limit ${turns(goal.max_rounds)}`;
  return null;
}

/** One quiet transcript line per goal change; `before` is the goal the previous
 * change left, `at` its row's save time (null while live, so no time shows). */
export function goalEventLine(
  event: NativeGoalEvent,
  before: NativeGoal | null,
  at: string | null | undefined,
): GoalEventLine {
  const { goal } = event;
  const time = clockTime(at);
  const after = goal.rounds > 0 ? `after turn ${goal.rounds}` : null;
  const line = (
    icon: GoalEventIcon,
    label: string,
    detail: string | null,
  ): GoalEventLine => ({ icon, label, detail, time });
  switch (event.kind) {
    case "started": {
      const checks = goal.done_when.length;
      return line(
        "started",
        "Goal started",
        checks
          ? `${checks} ${checks === 1 ? "check" : "checks"}, reviewer required`
          : "reviewer required",
      );
    }
    case "edited":
      return line("edited", "You edited the goal", editSummary(goal, before));
    case "paused":
      return goal.cause === "user_paused" || goal.cause === "manual"
        ? line("paused", "You paused", after)
        : goal.cause === "restart"
          ? line("paused", "Interrupted", after)
          : line("paused", "Paused", goal.reason ?? after);
    case "resumed":
      return line("resumed", "Resumed", null);
    case "cleared":
      return line("cleared", "You cleared the goal", null);
    case "blocked":
      return line("blocked", "Goal blocked", goal.reason);
    case "criteria_met": {
      const met = event.newly_met
        .map((index) => goal.done_when[index]?.text)
        .filter((text): text is string => Boolean(text));
      return line(
        "met",
        met.length > 1 ? "Checks met" : "Check met",
        first(met, false),
      );
    }
    case "round_limit":
      return line(
        "limit",
        "Turn limit reached",
        goal.max_rounds === null ? null : turns(goal.max_rounds),
      );
    case "verified":
      return line(
        "verified",
        "Goal verified",
        goal.rounds > 0 ? turns(goal.rounds) : null,
      );
    case "alternative_accepted":
      return line(
        "accepted",
        "You accepted",
        goal.accepted_alternatives.at(-1) ?? null,
      );
  }
}

/** When each check of a goal was last met, keyed by its text: the time of the
 * saved goal change whose review met it. */
export function checkTimes(
  rows: readonly CodingRow[],
  goalId: string,
): Map<string, string> {
  const times = new Map<string, string>();
  for (const row of rows) {
    const event = row.goal_event;
    const time = clockTime(row.at);
    if (!event || !time || event.goal.id !== goalId) continue;
    for (const index of event.newly_met) {
      const text = event.goal.done_when[index]?.text;
      if (text !== undefined) times.set(text, time);
    }
  }
  return times;
}

/** Gives each goal line the goal the change before it left, and marks the
 * user's message that started a goal: the harness runs the objective as that
 * message, next to the `started` line. */
export function linkGoalEvents(blocks: TranscriptBlock[]) {
  let before: NativeGoal | null = null;
  blocks.forEach((block, index) => {
    if (block.kind !== "goal") return;
    blocks[index] = { ...block, before };
    before = block.event.goal;
    if (block.event.kind !== "started") return;
    for (const near of [index - 1, index + 1]) {
      const user = blocks[near];
      if (
        user?.kind === "user" &&
        user.row.text?.trim() === block.event.goal.objective.trim()
      ) {
        blocks[near] = { ...user, tag: "goal" };
        return;
      }
    }
  });
}
