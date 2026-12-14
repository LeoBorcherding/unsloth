// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ComponentType } from "react";
import { goalDraftDecision } from "./goal-draft";
import { approvalDecision } from "./pending-approval";
import { planDecision } from "./plan-decision";
import { questionDecision } from "./question-card";
import type { CodingRun, CodingRunState } from "./run-session";
import type { ComposerDecision } from "./workspace-model";

type DecisionKind = ComposerDecision["kind"];

/** Where a decision may render besides the top of the composer shell. */
export interface DecisionSlots {
  /** The input line, in place of the prompt (only for `ownsInput`). */
  input: HTMLElement | null;
  /** Beside Stop, in place of Send (only for `ownsInput`). */
  action: HTMLElement | null;
}

export interface DecisionProps<K extends DecisionKind> {
  decision: Extract<ComposerDecision, { kind: K }>;
  state: CodingRunState;
  run: CodingRun;
  slots: DecisionSlots;
  /** A newly asked decision may take focus (only while following latest activity). */
  focusOnArrival: boolean;
  /** The decision's controls went away while holding focus; place it deliberately. */
  onReleaseFocus: (id: string) => void;
}

export interface DecisionView<K extends DecisionKind> {
  Component: ComponentType<DecisionProps<K>>;
  /** The decision answers through the composer's input and action slots; the
   * prompt and Send step aside and the prompt form never submits. */
  ownsInput: boolean;
}

/** One entry per composer decision kind. An entry lives in its feature's file. */
export const composerDecisions: { [K in DecisionKind]: DecisionView<K> } = {
  approval: approvalDecision,
  question: questionDecision,
  plan: planDecision,
  goal_draft: goalDraftDecision,
};

export function decisionOwnsInput(decision: ComposerDecision | null): boolean {
  return decision ? composerDecisions[decision.kind].ownsInput : false;
}

export function ComposerDecisionHost<K extends DecisionKind>(
  props: Omit<DecisionProps<K>, "decision"> & {
    decision: Extract<ComposerDecision, { kind: K }>;
  },
) {
  const { Component } = composerDecisions[
    props.decision.kind
  ] as DecisionView<K>;
  return <Component key={props.decision.kind} {...props} />;
}
