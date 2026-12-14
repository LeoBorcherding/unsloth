// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import type { CodingRow, JournalCut } from "./run-types.ts";

export type ChildStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "deadline"
  | "stopped"
  | "interrupted";
export interface ChildIdentity {
  handle: string;
  attempt: number;
}
export interface ChildPresentation {
  agent_id: string;
  attempt: number | null;
  agent: string;
  description: string;
  status: ChildStatus;
  model?: string | null;
  phase?: string;
  turns?: number;
  tool_uses?: number;
  tokens?: number;
  elapsed_ms?: number;
}
/** Who or what ended an attempt that did not complete. */
export interface ChildEnd {
  kind:
    | "user"
    | "parent"
    | "conversation"
    | "goal"
    | "failure"
    | "deadline"
    | "restart";
  /** A failure's error; null for the other kinds. */
  message: string | null;
}
export interface ChildAttempt extends ChildIdentity {
  status: ChildStatus;
  completion_pending: boolean;
  cut: JournalCut | null;
  profile?: string;
  description?: string;
  model?: string | null;
  /** The attempt's latest activity line from the harness; null until it reports one. */
  activity?: string | null;
  background?: boolean;
  /** False when every tool it was given is read-only; null when the harness does not know. */
  can_modify_workspace?: boolean | null;
  /** Null while queued or running, once completed, and when the harness does not
   * know. Saved `child` rows leave it out; the `children` entry carries it. */
  ended_by?: ChildEnd | null;
  presentation?: ChildPresentation | null;
  oversized?: boolean;
  clipped?: boolean;
  historical?: boolean;
}
export interface ChildOutcome extends ChildIdentity {
  status: ChildStatus;
  result: string | null;
  error: string | null;
  result_clipped?: boolean;
  error_clipped?: boolean;
}
export interface ChildDetail {
  child: ChildAttempt | null;
  outcome: ChildOutcome | null;
}
export interface ChildInspection extends ChildIdentity {
  rows: CodingRow[];
  outcome: ChildOutcome | null;
  cut: JournalCut | null;
  loading: boolean;
  loadingEarlier: boolean;
  older: boolean;
  earlier: boolean;
  first: string | null;
  error: string | null;
  bounded: boolean;
}
export const childKey = (child: ChildIdentity) =>
  JSON.stringify([child.handle, child.attempt]);
export const sameChild = (a: ChildIdentity, b: ChildIdentity) =>
  a.handle === b.handle && a.attempt === b.attempt;
export const terminalChild = (child: ChildIdentity & { status: ChildStatus }) =>
  !["queued", "running"].includes(child.status);
/** A saved launch's attempt, as its row presents it; never shown as live. */
export const launchedAttempt = (
  run: ChildPresentation & { attempt: number },
): ChildAttempt => ({
  handle: run.agent_id,
  attempt: run.attempt,
  status: run.status,
  completion_pending: false,
  cut: null,
  description: run.description,
  profile: run.agent,
  model: run.model,
  presentation: run,
});
export const childDescription = (child: ChildAttempt) =>
  child.description ||
  child.presentation?.description ||
  child.profile ||
  "Delegated work";
