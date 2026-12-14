// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What a plan says and how it got there, read from its Markdown, the loaded
// transcript rows and the agent's task list. Nothing here is guessed: a value
// the sources do not carry is null.

import {
  type NativePlan,
  mergePlanRecord,
  samePlanContent,
} from "./plan-types.ts";
import { type AnsweredQuestion, answeredQuestions } from "./question-flow.ts";
import type { CodingRow } from "./run-types.ts";
import type { TodoSnapshot, TodoStatus } from "./todos.ts";

/** One Delivery Plan stage. Implementing the plan seeds the task list with these titles. */
export interface PlanStage {
  title: string;
  /** The stage's own Markdown, "" when it has none. */
  detail: string;
  /** The first file the stage names in inline code. */
  file: string | null;
}

/** The plan body in document order; `steps` marks where the stages read. */
type PlanPart =
  | { kind: "section"; title: string | null; markdown: string }
  /** `intro` is the Delivery Plan's Markdown above its first stage, "" when none. */
  | { kind: "steps"; intro: string };

export interface PlanDocument {
  parts: PlanPart[];
  /** Null when the plan has no Delivery Plan stages. */
  stages: PlanStage[] | null;
  /** Distinct files named in inline code across the stages. */
  files: number;
}

// The harness's plan parser (`PlanProposal::from_markdown`), so a stage here
// is a stage the build ticks off.

type Line = { text: string; outside: boolean };

function fencedLines(markdown: string): Line[] {
  let fence: { marker: string; length: number } | null = null;
  return markdown.split("\n").map((text) => {
    const trimmed = text.trim();
    const marker = trimmed[0] ?? "";
    let count = 0;
    while (trimmed[count] === marker && marker) count++;
    const wasFenced = fence !== null;
    if (fence) {
      if (
        marker === fence.marker &&
        count >= fence.length &&
        !trimmed.slice(count).trim()
      )
        fence = null;
    } else if ((marker === "`" || marker === "~") && count >= 3) {
      fence = { marker, length: count };
    }
    return { text, outside: !wasFenced && fence === null };
  });
}

function heading(line: string): { level: number; text: string } | null {
  const match = /^(#{1,6})[ \t](.*)$/.exec(line);
  if (!match) return null;
  const text = match[2].trim().replace(/#+$/, "").trim();
  return text ? { level: match[1].length, text } : null;
}

function stripFrontmatter(markdown: string): string {
  const text = markdown.replace(/^﻿/, "");
  const open = text.indexOf("\n");
  if (open < 0 || text.slice(0, open).trimEnd() !== "---") return markdown;
  let at = open + 1;
  while (at < text.length) {
    const end = text.indexOf("\n", at);
    const line = text.slice(at, end < 0 ? undefined : end);
    if (line.trimEnd() === "---") return end < 0 ? "" : text.slice(end + 1);
    if (end < 0) break;
    at = end + 1;
  }
  return markdown;
}

interface Section {
  title: string | null;
  lines: string[];
}

/** Sections at exactly `level`, plus any text before the first one. */
function splitSections(lines: readonly Line[], level: number): Section[] {
  const sections: Section[] = [{ title: null, lines: [] }];
  for (const line of lines) {
    const found = line.outside ? heading(line.text) : null;
    if (found && found.level <= level)
      sections.push({
        title: found.level === level ? found.text : null,
        lines: [],
      });
    else sections.at(-1)?.lines.push(line.text);
  }
  return sections;
}

const body = (lines: readonly string[]) => lines.join("\n").trim();
const hasContent = (text: string) => /[\p{L}\p{N}]/u.test(text);

const deliveryTitles = new Set([
  "delivery plan",
  "delivery steps",
  "delivery",
  "stages",
  "implementation steps",
]);
const isDelivery = (title: string) =>
  deliveryTitles.has(title.trim().toLowerCase().replace(/[_-]/g, " "));

/** `normalize_plan_entry_title`: list markers, checkboxes and "1." / "(a)" labels go. */
function stageTitle(title: string): string {
  let text = title.trim();
  for (;;) {
    const next = text
      .replace(/^[-*+]\s+/, "")
      .replace(/^\[[ xX]\]\s*/, "")
      .replace(/^\((\d+|[A-Za-z])\)\s+/, "")
      .replace(/^(\d+|[A-Za-z])[.)]\s+/, "");
    if (next === text) return text.trim();
    text = next;
  }
}

/** Each numbered item's title and lines, and the lines above the first. */
function numberedStages(lines: readonly Line[]) {
  const intro: string[] = [];
  const stages: [string, string[]][] = [];
  for (const line of lines) {
    const match = line.outside ? /^\d+[.)] (.*)$/.exec(line.text) : null;
    const title = match?.[1].replaceAll("**", "").trim();
    if (title) stages.push([title, []]);
    else (stages.at(-1)?.[1] ?? intro).push(line.text);
  }
  return { intro, stages };
}

function dedent(lines: readonly string[]): string {
  const indents = lines
    .filter((line) => line.trim())
    .map((line) => line.length - line.trimStart().length);
  const indent = indents.length ? Math.min(...indents) : 0;
  return body(lines.map((line) => line.slice(indent)));
}

const sourceExtensions = new Set(
  "py ts tsx js jsx mjs cjs rs go java kt swift c h cc cpp hpp cs rb php md mdx json jsonc toml yaml yml css scss html sql sh txt cfg ini wit proto vue svelte ipynb lock".split(
    " ",
  ),
);

/** A plan or step title as plain words: the design draws titles without code spans. */
export const plainTitle = (title: string) => title.replaceAll("`", "");

/** Inline code that reads as a project path: it has a folder or a source file extension. */
function isPath(code: string): boolean {
  if (!/^[\w@~.\-/]+$/.test(code) || code.startsWith("-")) return false;
  if (code.includes("/")) return /[\p{L}\p{N}]/u.test(code);
  const extension = /\.([A-Za-z0-9]+)$/.exec(code)?.[1];
  return (
    extension !== undefined && sourceExtensions.has(extension.toLowerCase())
  );
}

const namedPaths = (text: string) =>
  [...text.matchAll(/`([^`\n]+)`/g)]
    .map((match) => match[1].trim())
    .filter(isPath);

function stage(title: string, detail: string): PlanStage {
  const file = namedPaths(title)[0] ?? namedPaths(detail)[0] ?? null;
  return { title: stageTitle(title), detail, file };
}

/** The stage title without a trailing file chip that a dash or colon leads
 * into ("Entry point — `cli.py`"); views show that chip beside it. A chip that
 * is part of the sentence ("Add tests in `tests/a.py`") stays in it. */
export function stageLabel(stage: PlanStage): string {
  const chip = stage.file && `\`${stage.file}\``;
  if (!chip || !stage.title.endsWith(chip)) return stage.title;
  const lead = stage.title.slice(0, -chip.length);
  return /[:—–-]\s*$/u.test(lead)
    ? lead.replace(/[\s:—–-]+$/u, "")
    : stage.title;
}

export function parsePlan(markdown: string): PlanDocument {
  const text = stripFrontmatter(
    markdown.replaceAll("\r\n", "\n").replace(/^\n+/, ""),
  );
  const lines = fencedLines(text);
  const headings = lines.flatMap((line) =>
    line.outside ? (heading(line.text) ?? []) : [],
  );
  if (!headings.length)
    return {
      parts: hasContent(text)
        ? [{ kind: "section", title: null, markdown: text.trim() }]
        : [],
      stages: null,
      files: 0,
    };
  const top = Math.min(...headings.map((item) => item.level));
  const titled =
    headings.filter((item) => item.level === top).length === 1 &&
    headings.some((item) => item.level === top + 1);
  const level = titled ? top + 1 : top;
  // The title heading is the plan's name, which the views show on their own.
  const sections = splitSections(lines, level);
  let stages: PlanStage[] | null = null;
  let intro = "";
  let delivery = -1;
  for (let index = sections.length - 1; index >= 0 && !stages; index--) {
    const section = sections[index];
    if (!section.title || !isDelivery(section.title)) continue;
    const inner = fencedLines(section.lines.join("\n"));
    const [above, ...byHeading] = splitSections(inner, level + 1);
    const numbered = numberedStages(inner);
    const found = byHeading.length
      ? byHeading.map((item) => stage(item.title ?? "", body(item.lines)))
      : numbered.stages.map(([title, rest]) => stage(title, dedent(rest)));
    if (found.length) {
      stages = found;
      intro = body(byHeading.length ? above.lines : numbered.intro);
      delivery = index;
    }
  }
  const parts: PlanPart[] = sections.flatMap((section, index): PlanPart[] => {
    if (index === delivery) return [{ kind: "steps", intro }];
    const markdown = body(section.lines);
    return hasContent(markdown)
      ? [{ kind: "section", title: section.title, markdown }]
      : [];
  });
  const files = new Set(
    (stages ?? []).flatMap((item) => [
      ...namedPaths(item.title),
      ...namedPaths(item.detail),
    ]),
  );
  return { parts, stages, files: files.size };
}

// History

export interface PlanRevision {
  plan: NativePlan;
  /** When it was proposed; null while live. */
  at: string | null;
  /** The user's last message before this revision; null for the first. */
  feedback: string | null;
  feedbackAt: string | null;
  /** When the user approved this revision; null before, or while live. */
  approvedAt: string | null;
}

export interface PlanHistory {
  revisions: PlanRevision[];
  /** The agent's questions the user answered while it planned. */
  decisions: AnsweredQuestion[];
}

const approvedAt = (row: CodingRow) =>
  row.plan?.status === "accepted" || row.plan?.status === "implementing"
    ? (row.at ?? null)
    : null;

/**
 * One plan's revisions in the loaded rows, in order. Only distinct text is a revision;
 * lifecycle records (saved, accepted, implemented) repeat the one before. Answers
 * count from the message that started the plan up to its latest revision.
 */
export function planHistory(
  rows: readonly CodingRow[],
  planId: string,
): PlanHistory | null {
  const revisions: PlanRevision[] = [];
  const decisions: AnsweredQuestion[] = [];
  let answers: AnsweredQuestion[] = [];
  let feedback: { text: string; at: string | null } | null = null;
  for (const row of rows) {
    if (row.plan) {
      if (row.plan.id !== planId) {
        if (!revisions.length) answers = [];
        continue;
      }
      const last = revisions.at(-1);
      if (last && samePlanContent(last.plan, row.plan)) {
        last.plan = mergePlanRecord(last.plan, row.plan);
        last.approvedAt ??= approvedAt(row);
        continue;
      }
      revisions.push({
        plan: row.plan,
        at: row.at ?? null,
        feedback: (last && feedback?.text) || null,
        feedbackAt: (last && feedback?.at) || null,
        approvedAt: approvedAt(row),
      });
      decisions.push(...answers);
      answers = [];
      feedback = null;
    } else if (row.answer) {
      answers.push(...(answeredQuestions(row.answer) ?? []));
    } else if (row.kind === "user" && row.text?.trim()) {
      feedback = { text: row.text.trim(), at: row.at ?? null };
      if (!revisions.length) answers = [];
    }
  }
  return revisions.length ? { revisions, decisions } : null;
}

// Progress

export type StepStatus = "pending" | "active" | "done" | "failed" | "cancelled";

const stepStatus: Record<TodoStatus, StepStatus> = {
  pending: "pending",
  in_progress: "active",
  completed: "done",
  failed: "failed",
  cancelled: "cancelled",
};

/**
 * Each stage's status from the task list, or null when the list is not this
 * plan's. Implementing seeds it with the stage titles in order and tells the
 * agent to keep them.
 */
export function stageStatuses(
  stages: readonly PlanStage[],
  todos: TodoSnapshot | null,
): StepStatus[] | null {
  const items = todos?.items ?? [];
  if (!items.length || items.length !== stages.length) return null;
  const matches = items.every(
    (item, index) => item.step === stages[index].title,
  );
  return matches ? items.map((item) => stepStatus[item.status]) : null;
}

export interface PlanProgress {
  total: number;
  done: number;
  /** Zero-based index of the step under way. */
  active: number | null;
  /** The step the build is on, 1-based: the active one, else the next to start. */
  step: number;
}

export function planProgress(statuses: readonly StepStatus[]): PlanProgress {
  const total = statuses.length;
  const done = statuses.filter((status) => status === "done").length;
  const index = statuses.indexOf("active");
  const active = index >= 0 ? index : null;
  return {
    total,
    done,
    active,
    step: active !== null ? active + 1 : Math.min(done + 1, total),
  };
}

// Compare

export type DiffLine = { kind: "same" | "added" | "removed"; text: string };

/** A line diff of two revisions (longest common subsequence). */
export function lineDiff(before: string, after: string): DiffLine[] {
  const a = before.replaceAll("\r\n", "\n").trimEnd().split("\n");
  const b = after.replaceAll("\r\n", "\n").trimEnd().split("\n");
  const width = b.length + 1;
  const common = new Uint32Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      common[i * width + j] =
        a[i] === b[j]
          ? common[(i + 1) * width + j + 1] + 1
          : Math.max(common[(i + 1) * width + j], common[i * width + j + 1]);
  const lines: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      lines.push({ kind: "same", text: a[i] });
      i++;
      j++;
    } else if (
      i < a.length &&
      (j === b.length ||
        common[(i + 1) * width + j] >= common[i * width + j + 1])
    ) {
      lines.push({ kind: "removed", text: a[i++] });
    } else {
      lines.push({ kind: "added", text: b[j++] });
    }
  }
  return lines;
}
