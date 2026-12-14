// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import type { NativeTodoList } from "./run-types.ts";

export type TodoStatus = NativeTodoList["items"][number]["status"];
export interface TodoItem {
  number: number;
  step: string;
  /** The present-tense form while in progress, else the step. */
  label: string;
  status: TodoStatus;
  /** 1-based positions of the items it waits for. */
  blockedBy: number[];
}
export interface TodoSnapshot {
  items: TodoItem[];
  nextStep: string | null;
}

/** The agent's reported progress, not verified completion; null before it publishes a list. */
export function toTodoSnapshot(
  list: NativeTodoList | null | undefined,
): TodoSnapshot | null {
  if (!list) return null;
  return {
    items: list.items.map((item, index) => ({
      number: index + 1,
      step: item.step,
      label: item.status === "in_progress" ? item.active_form : item.step,
      status: item.status,
      blockedBy: item.blocked_by,
    })),
    nextStep: list.next_step,
  };
}

export function todoCounts(snapshot: TodoSnapshot): Record<TodoStatus, number> {
  const counts: Record<TodoStatus, number> = {
    pending: 0,
    in_progress: 0,
    completed: 0,
    cancelled: 0,
    failed: 0,
  };
  for (const item of snapshot.items) counts[item.status]++;
  return counts;
}
