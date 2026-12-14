// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { fileMentionToken } from "./input.ts";

/** Picked lines, numbered in the file they belong to. Removed lines exist only in the old file. */
export interface LineRange {
  side: "new" | "old";
  start: number;
  end: number;
}

export function patchRows(text: string) {
  const lines = text.replace(/\n$/, "").split("\n");
  let oldNumber = 0;
  let newNumber = 0;
  let inHunk = false;
  return lines.map((raw, index) => {
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(raw);
    let before: number | undefined;
    let after: number | undefined;
    if (hunk) {
      oldNumber = Number(hunk[1]);
      newNumber = Number(hunk[2]);
      inHunk = true;
    } else if (inHunk) {
      if (raw[0] === "-" || raw[0] === " ") before = oldNumber++;
      if (raw[0] === "+" || raw[0] === " ") after = newNumber++;
    }
    return { raw, index, before, after, hunk: Boolean(hunk), inHunk };
  });
}
export type PatchRow = ReturnType<typeof patchRows>[number];

const isLine = (row: PatchRow) =>
  row.before !== undefined || row.after !== undefined;

/** Rows from `anchor` to `index`; a range that would cross a hunk header shrinks to `index`. */
export function selectDiffLines(
  rows: readonly PatchRow[],
  index: number,
  anchor = index,
) {
  const span = rows.slice(Math.min(anchor, index), Math.max(anchor, index) + 1);
  const kept = span.every(isLine) ? anchor : index;
  const first = Math.min(index, kept);
  const last = Math.max(index, kept);
  const selected = rows.slice(first, last + 1);
  const added = selected.flatMap((row) =>
    row.after === undefined ? [] : [row.after],
  );
  const numbers = added.length
    ? added
    : selected.flatMap((row) => (row.before === undefined ? [] : [row.before]));
  const start = numbers[0];
  const end = numbers.at(-1);
  if (start === undefined || end === undefined) return null;
  const range: LineRange = { side: added.length ? "new" : "old", start, end };
  return { anchor: kept, first, last, range };
}

/** New-file line numbers that a patch adds or rewrites. */
export function changedLines(patch: string): Set<number> {
  const lines = new Set<number>();
  for (const row of patchRows(patch))
    if (row.raw[0] === "+" && row.after !== undefined) lines.add(row.after);
  return lines;
}

/** What "Add to chat" writes: `@path:44-46`, or the removed lines of `@path`. */
export function lineReference(path: string, range: LineRange): string {
  const token = fileMentionToken({ path, kind: "file" }) ?? path;
  const single = range.start === range.end;
  const lines = single ? `${range.start}` : `${range.start}-${range.end}`;
  return range.side === "new"
    ? `${token}:${lines}`
    : `${token} (removed ${single ? "line" : "lines"} ${lines})`;
}
