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

function excerpt(text: string, maxBytes: number, clipped = false): string {
  const bytes = utf8.encode(text);
  if (bytes.length <= maxBytes && !clipped) return text;
  const mark = " […]";
  const prefix = bytes.subarray(0, maxBytes - utf8.encode(mark).length);
  // Streaming decode leaves an incomplete UTF-8 scalar at the cut undisplayed.
  return new TextDecoder().decode(prefix, { stream: true }) + mark;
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
      text(`${plan.markdown}${plan.clipped ? " […]" : ""}`),
    );
  const messages = state.rows.filter((row) =>
    (row.kind === "user" || row.kind === "assistant") && row.text?.trim(),
  ).slice(-6).map((row): BriefBlock => {
    const kind = row.kind === "user" ? "user" : "assistant";
    const said = excerpt(row.text ?? "", 1200, row.clipped);
    return { kind, text: said, source: `**${kind === "user" ? "User" : "Assistant"}**\n\n${said}` };
  });
  if (messages.length) blocks.push(heading("Recent messages"), ...messages);
  return blocks.length ? [text("Continue this work from the following context."), ...blocks] : [];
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
