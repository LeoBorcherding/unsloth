// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PermissionMode } from "../chat/stores/chat-runtime-store";
import { projectName } from "./project-name.ts";
import {
  type Approval,
  type ApprovalEffect,
  type EditChange,
  approvalDestructive,
} from "./workspace-model.ts";

export type ApprovalChoice = "allow" | "always" | "edits_until_goal" | "deny";

export interface ApprovalOption {
  id: ApprovalChoice;
  label: string;
  detail: string | null;
  cancel?: boolean;
}

export const EFFECT_TAG: Record<ApprovalEffect, string> = {
  read_only: "Read-only",
  runs_tests: "Runs tests",
  writes: "Writes",
  deletes: "Deletes files",
};

/**
 * The answers an approval offers, in order. Only what would work now is offered: "Always allow"
 * needs Studio's prefix and the Ask terminal mode (the only mode the allowlist changes), and the
 * edit grant needs an active goal. A destructive command offers no grant and selects Deny.
 */
export function approvalOptions(
  approval: Approval,
  now: { terminal: PermissionMode | null; goalActive: boolean },
): { options: ApprovalOption[]; selected: number } {
  const deny = (detail: string): ApprovalOption => ({
    id: "deny",
    label: "Deny",
    detail,
    cancel: true,
  });
  if (approval.kind === "edit")
    return {
      options: [
        { id: "allow", label: "Allow this edit", detail: "Apply this change" },
        ...(now.goalActive
          ? [
              {
                id: "edits_until_goal",
                label: "Allow edits until the goal ends",
                detail: "Still asks for commands",
              } as const,
            ]
          : []),
        deny("Nothing is written"),
      ],
      selected: 0,
    };
  if (approval.kind === "tool" && approval.input === null)
    return { options: [deny("Too large to review here")], selected: 0 };
  if (approvalDestructive(approval))
    return {
      options: [
        {
          id: "allow",
          label: "Allow once",
          detail:
            approval.outsideProject === true
              ? "The sandbox blocks changes outside the project"
              : "Deletes the files",
        },
        deny("Selected by default here"),
      ],
      selected: 1,
    };
  const always =
    approval.kind === "command" &&
    approval.alwaysAllow &&
    now.terminal === "ask"
      ? [
          {
            id: "always",
            label: `Always allow ${approval.alwaysAllow}`,
            detail: "In this project, no more asks",
          } as const,
        ]
      : [];
  return {
    options: [
      { id: "allow", label: "Allow once", detail: "Run it this time" },
      ...always,
      deny("The agent picks another way"),
    ],
    selected: 0,
  };
}

/** One wording per request: the status pill's action, the Waiting row and the card's question. */
interface ApprovalWording {
  action: string;
  row: string;
  question: string;
}

export function approvalWording(approval: Approval): ApprovalWording {
  switch (approval.kind) {
    case "command": {
      const outside =
        approval.outsideProject === true ? " outside the project" : "";
      return approval.effect === "deletes"
        ? {
            action: "Approve a command",
            row: `Delete files${outside}`,
            question: `Delete files${outside}?`,
          }
        : {
            action: "Approve a command",
            row: `Run a command${outside}`,
            question: `Run this command${outside}?`,
          };
    }
    case "edit":
      return {
        action: "Approve an edit",
        row: "Edit a file",
        question: `Edit ${fileName(approval.path)}?`,
      };
    case "tool":
      return {
        action: "Approve a tool call",
        row: `Use ${approval.tool}`,
        question: `Use ${approval.tool}?`,
      };
  }
}

/** The line under a command: where it runs, and what makes it risky. */
export function commandWhere(
  approval: Approval,
  project: string | null,
): string {
  const parts = [`in ${approval.where}`];
  if (approval.outsideProject === true)
    parts.push(
      project ? `outside ${projectName(project)}` : "outside the project",
    );
  // The sandbox refuses changes outside the project; a deletion inside it is real.
  else if (approval.effect === "deletes") parts.push("can't be undone");
  return parts.join(" · ");
}

export const fileName = (path: string) => path.split(/[\\/]/).at(-1) || path;
export const fileFolder = (path: string) =>
  path.split(/[\\/]/).slice(0, -1).join("/");

export interface DiffLine {
  kind: "context" | "removed" | "added";
  text: string;
}

const lines = (text: string) =>
  text === "" ? [] : text.replace(/\n$/, "").split("\n");
// Past this many cell comparisons the edit shows as all removed, then all added.
const DIFF_BUDGET = 250_000;

/** A line diff of a replacement: unchanged lines stay as context around what changed. */
export function editLines(change: EditChange): DiffLine[] | null {
  if (change.kind === "write") return null;
  const before = lines(change.before);
  const after = lines(change.after);
  if (before.length * after.length > DIFF_BUDGET)
    return [
      ...before.map((text) => ({ kind: "removed" as const, text })),
      ...after.map((text) => ({ kind: "added" as const, text })),
    ];
  // Longest common subsequence, filled from the end so a forward walk reads it.
  const common = Array.from({ length: before.length + 1 }, () =>
    new Array<number>(after.length + 1).fill(0),
  );
  for (let i = before.length - 1; i >= 0; i--)
    for (let j = after.length - 1; j >= 0; j--)
      common[i][j] =
        before[i] === after[j]
          ? common[i + 1][j + 1] + 1
          : Math.max(common[i + 1][j], common[i][j + 1]);
  const diff: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < before.length || j < after.length) {
    if (i < before.length && j < after.length && before[i] === after[j]) {
      diff.push({ kind: "context", text: before[i] });
      i++;
      j++;
    } else if (
      i < before.length &&
      (j === after.length || common[i + 1][j] >= common[i][j + 1])
    ) {
      diff.push({ kind: "removed", text: before[i++] });
    } else {
      diff.push({ kind: "added", text: after[j++] });
    }
  }
  return diff;
}

/** The file line a replacement starts on; unknown unless its text occurs exactly once. */
export function editStartLine(file: string, before: string): number | null {
  const at = file.indexOf(before);
  if (before === "" || at < 0 || file.includes(before, at + 1)) return null;
  return file.slice(0, at).split("\n").length;
}

/** File line numbers from `start`: a removed line keeps its old number, the rest read the new file's. */
export function numberDiff(
  diff: DiffLine[],
  start: number,
): (DiffLine & { line: number })[] {
  let old = start;
  let next = start;
  return diff.map((line) => {
    if (line.kind === "removed") return { ...line, line: old++ };
    old += line.kind === "context" ? 1 : 0;
    return { ...line, line: next++ };
  });
}

/** Lines added and removed by one edit; unknown when it repeats across the file. */
export function editCounts(change: EditChange, diff: DiffLine[] | null) {
  if (change.kind === "write" || change.everywhere || !diff)
    return { added: null, removed: null };
  return {
    added: diff.filter((line) => line.kind === "added").length,
    removed: diff.filter((line) => line.kind === "removed").length,
  };
}
