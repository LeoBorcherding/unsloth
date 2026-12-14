// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Coding run state fixtures shared by tests and the harness smoke page.

import type { ChildAttempt } from "../../src/features/coding/child-types.ts";
import type { CodingRunState } from "../../src/features/coding/run-session.ts";
import type {
  NativeState,
  NativeTodoList,
} from "../../src/features/coding/run-types.ts";

export function nativeState(overrides: Partial<NativeState> = {}): NativeState {
  const configuration = {
    provider: "local",
    model: "model",
    reasoning: null,
    mode: "build",
  };
  return {
    info: { id: "chat", cwd: "/project", title: null },
    configuration,
    running_configuration: null,
    active_request: null,
    requests: [],
    plan: null,
    action_disabled_reason: null,
    user_requests: [],
    ...overrides,
  };
}

export function runState(
  overrides: Partial<CodingRunState> = {},
  native: Partial<NativeState> = {},
): CodingRunState {
  return {
    connection: "connected",
    native: nativeState(native),
    rows: [],
    older: false,
    viewingEarlier: false,
    newer: false,
    loadingEarlier: false,
    activityVersion: 0,
    submitting: false,
    configuring: false,
    configurationUncertain: false,
    stopping: null,
    error: null,
    completion: null,
    uncertainSubmission: null,
    storageError: null,
    disconnected: false,
    reopenRequired: false,
    reconcilingAction: null,
    retryStop: null,
    continuationRequested: null,
    planControl: null,
    planControlReconciling: false,
    planControlError: null,
    goalChanging: null,
    reconcilingGoal: null,
    goalNotice: null,
    answerTargets: [],
    shownRequest: null,
    answerForms: [],
    commands: null,
    discoveringCommands: false,
    commandBusy: false,
    commandOutcome: null,
    commandError: null,
    uncertainCommand: null,
    reconcilingCommand: false,
    overlapWarning: null,
    ...overrides,
  };
}

type TodoStatus = NativeTodoList["items"][number]["status"];

/** The harness's todo list: `[status, step, active form (default: the step)]` per item. */
export function todoList(
  items: [TodoStatus, string, string?][],
  nextStep: string | null = null,
): NativeTodoList {
  return {
    items: items.map(([status, step, activeForm = step]) => ({
      step,
      active_form: activeForm,
      status,
      blocked_by: [],
    })),
    next_step: nextStep,
    clipped: false,
  };
}

export function childAttempt(
  handle: string,
  overrides: Partial<ChildAttempt> = {},
): ChildAttempt {
  return {
    handle,
    attempt: 1,
    status: "running",
    completion_pending: false,
    cut: null,
    ...overrides,
  };
}
