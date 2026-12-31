// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { codingSendBlockedReason, type CodingRunState } from "./run-session.ts";

export function handoffBlockedReason(state: CodingRunState, project = false): string | null {
  if (!state.native || state.viewingEarlier) return "Open the latest messages to hand off.";
  if (project && !state.terminalPermissions) return "Checking terminal permissions.";
  const reason = codingSendBlockedReason(state);
  if (reason) return reason;
  if (state.native.active_request || state.native.requests.some(({ status }) => status === "running" || status === "queued"))
    return "Wait for this run and its follow-ups to finish.";
  return null;
}

const utf8 = new TextEncoder();
export const MAX_HANDOFF_BYTES = 65_536;

export function handoffContextError(context: string): string | null {
  if (!context.trim()) return "Write the context to share.";
  if (context.trimStart().startsWith("/"))
    return "Begin the message with a description. Code treats a leading slash as a command.";
  if (utf8.encode(context).length > MAX_HANDOFF_BYTES)
    return "Shorten the context to 64 KiB or less.";
  return null;
}

const OPENING = "Continue this work from the following context.";
/** Opens the message that hands a reviewed plan to a fresh chat. */
export const PLAN_OPENING = "Implement the following reviewed plan.";
const RECENT = "Recent messages";
/** Ends text that was cut short. */
const CUT = " […]";

function excerpt(text: string, maxBytes: number, clipped = false): string {
  const bytes = utf8.encode(text);
  if (bytes.length <= maxBytes && !clipped) return text;
  const prefix = bytes.subarray(0, maxBytes - utf8.encode(CUT).length);
  // Streaming decode leaves an incomplete UTF-8 scalar at the cut undisplayed.
  return new TextDecoder().decode(prefix, { stream: true }) + CUT;
}

export type BriefPart = {
  kind: "text" | "heading" | "user" | "assistant";
  text: string;
};
/** A part and its exact text in the brief. */
export type BriefBlock = BriefPart & { source: string };

type HandoffSource = Pick<CodingRunState, "rows" | "native">;

/** The brief's pieces, in order. Tool output, reasoning and attachments stay
 * with the source conversation. */
export function handoffBlocks(state: HandoffSource): BriefBlock[] {
  const text = (source: string): BriefBlock => ({ kind: "text", text: source, source });
  const heading = (name: string): BriefBlock => ({ kind: "heading", text: name, source: `## ${name}` });
  const blocks: BriefBlock[] = [];
  const plan = state.native?.plan;
  if (plan?.markdown && plan.status !== "abandoned")
    blocks.push(
      heading(`Plan (${plan.status.replaceAll("_", " ")})`),
      text(`${plan.markdown}${plan.clipped ? CUT : ""}`),
    );
  const messages = state.rows.filter((row) =>
    (row.kind === "user" || row.kind === "assistant") && row.text?.trim(),
  ).slice(-6).map((row): BriefBlock => {
    const kind = row.kind === "user" ? "user" : "assistant";
    const said = excerpt(row.text ?? "", 1200, row.clipped);
    return { kind, text: said, source: `**${kind === "user" ? "User" : "Assistant"}**\n\n${said}` };
  });
  if (messages.length) blocks.push(heading(RECENT), ...messages);
  return blocks.length ? [text(OPENING), ...blocks] : [];
}

/** Seed the editable first message with visible conversation text. */
export function handoffContext(state: HandoffSource): string {
  return excerpt(handoffBlocks(state).map(({ source }) => source).join("\n\n"), MAX_HANDOFF_BYTES);
}

/** The brief as its blocks, for display only. What was edited or cut stays as
 * written: marks in the text may be the person's own. */
export function briefParts(brief: string, blocks: readonly BriefBlock[]): BriefPart[] {
  const parts: BriefPart[] = [];
  let from = 0;
  const add = (kind: BriefPart["kind"], raw: string) => {
    const text = raw.trim();
    if (text) parts.push({ kind, text });
  };
  for (const block of blocks) {
    const at = blockStart(brief, block.source, from);
    if (at < 0) continue;
    add("text", brief.slice(from, at));
    add(block.kind, block.text);
    from = at + block.source.length;
  }
  add("text", brief.slice(from));
  return parts;
}

/** Where `source` stands as whole paragraphs, at or after `from`. */
function blockStart(brief: string, source: string, from: number): number {
  for (let at = brief.indexOf(source, from); at >= 0; at = brief.indexOf(source, at + 1)) {
    const rest = brief.slice(at + source.length);
    if ((!at || brief.startsWith("\n\n", at - 2)) && (!rest || rest.startsWith("\n\n"))) return at;
  }
  return -1;
}

/** A stretch of a sent brief under one of its labels. */
export type SentBriefPart = { label: string | null; text: string };

const LABEL = /^(?:## (Recent messages|Plan \([a-z ]+\))|\*\*(User|Assistant)\*\*)$/;
const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/;

/** A handed-over chat's first message as a brief or a reviewed plan, or null when it was
 * rewritten into neither. Only its text is saved, so each
 * label stays visible: a message that quotes a chat reads the same as it was sent. */
export function sentBrief(message: string): SentBriefPart[] | null {
  // A plan is one document: nothing in it is a label of ours.
  if (message.startsWith(`${PLAN_OPENING}\n\n`)) return [{ label: null, text: message }];
  const lines = message.split("\n");
  const label = (index: number) => {
    const found = LABEL.exec(lines[index]);
    return found && !lines[index - 1] && lines[index + 1] === "" ? (found[1] ?? found[2]) : null;
  };
  if (!message.startsWith(`${OPENING}\n\n`) &&
      !lines.some((_, index) => label(index) === RECENT && label(index + 2)))
    return null;
  const parts: SentBriefPart[] = [];
  let current: { label: string | null; lines: string[] } = { label: null, lines: [] };
  let fence: string | null = null;
  const flush = () => {
    const text = current.lines.join("\n").trim();
    if (text || current.label) parts.push({ label: current.label, text });
  };
  lines.forEach((line, index) => {
    const next = label(index);
    // A label inside a code block is that code, unless the message was cut before the block closed.
    if (next && (!fence || current.lines.join("\n").trimEnd().endsWith(CUT))) {
      flush();
      current = { label: next, lines: [] };
      fence = null;
      return;
    }
    const [, ticks, rest] = FENCE.exec(line) ?? [];
    if (ticks && !fence) fence = ticks;
    else if (ticks && fence && ticks.startsWith(fence) && !rest.trim()) fence = null;
    current.lines.push(line);
  });
  flush();
  return parts;
}

/** The most characters the server saves in a chat's name. */
const MAX_TITLE = 160;

/** The source chat's name, numbered, for the chat that continues it: "Fix the tests (2)". */
export function handoffTitle(name: string | null, taken: readonly (string | null)[] = []): string | null {
  const base = (name ?? "").replace(/[\p{Cc}\p{Zl}\p{Zp}]+/gu, " ").replace(/ \(\d{1,2}\)\s*$/, "").trim();
  if (!base) return null;
  const chars = [...base];
  for (let copy = 2; ; copy++) {
    const number = ` (${copy})`;
    const room = MAX_TITLE - number.length;
    const title = (chars.length > room ? `${chars.slice(0, room - 1).join("").trimEnd()}…` : base) + number;
    if (title !== name && !taken.includes(title)) return title;
  }
}
