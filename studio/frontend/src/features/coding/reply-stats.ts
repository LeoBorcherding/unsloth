// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import type { CodingRow, ReplyTimings } from "./run-types.ts";

/** The figures of one finished turn. A figure that isn't known is null. */
export interface ReplyStats {
  /** Generated tokens over generation time, so tools between requests never count. */
  rate: number;
  promptMs: number | null;
  /** Prompt time measured from outside the server. */
  promptApprox: boolean;
  promptRate: number | null;
  generationMs: number | null;
  answerTokens: number | null;
  tokens: number | null;
  draftN: number | null;
  draftAccepted: number | null;
  firstTokenMs: number | null;
  cacheHits: number | null;
  chunks: number | null;
  stopReason: string | null;
}

const isPrompt = (row: CodingRow) =>
  row.kind === "user" && !row.answer &&
  Boolean(row.text?.trim() || row.image_count || row.clipped);

/** Rates weighted by the time each covers: total tokens over total time. */
function combinedRate(parts: { rate?: number; ms?: number }[]): number | null {
  let tokens = 0;
  let time = 0;
  for (const { rate, ms } of parts) {
    if (!rate || !ms || !(rate > 0 && ms > 0) || !Number.isFinite(rate * ms)) continue;
    tokens += rate * ms;
    time += ms;
  }
  return time > 0 ? tokens / time : null;
}

/** The last row of the saved message that has the row at `index`. */
export function messageEnd(rows: readonly CodingRow[], index: number): number {
  const entry = rows[index].entry_id;
  let last = index;
  while (entry && rows[last + 1]?.entry_id === entry) last++;
  return last;
}

/** The turn that ends with the message at `end`, one model request per saved message.
 * `whole`: no earlier history is missing before these rows.
 * `after`: the last row of the finished reply before this one, or -1. */
export function replyStats(
  rows: readonly CodingRow[],
  end: number,
  whole: boolean,
  after: number,
): ReplyStats | null {
  let first = end;
  while (first > after && !isPrompt(rows[first])) first--;
  const turn = rows.slice(first + 1, end + 1);
  const replies = turn.flatMap((row) => row.reply ?? []);
  const timed = replies.flatMap((reply) => reply.timings ?? []);
  const rate = combinedRate(
    timed.map((item) => ({
      rate: (item.predicted_n ?? 0) >= 1 ? item.predicted_per_second : undefined,
      ms: item.predicted_ms,
    })),
  );
  if (rate === null) return null;
  // A request without figures, or one outside these rows, would make every total too small.
  const complete =
    (first >= 0 || whole) &&
    timed.length === replies.length &&
    !turn.some((row) => row.kind === "content_ref");
  const total = (key: Exclude<keyof ReplyTimings, "source">) => {
    const known = timed.flatMap((item) => item[key] ?? []);
    return complete && known.length === timed.length
      ? known.reduce((sum, value) => sum + value, 0)
      : null;
  };
  const tokens =
    complete && replies.every((reply) => reply.tokens != null)
      ? replies.reduce((sum, reply) => sum + (reply.tokens ?? 0), 0)
      : null;
  // Figures measured outside the server can cover only the answer, not the thinking.
  const approx = timed.some((item) => item.source === "studio");
  const answer = approx ? total("predicted_n") : null;
  // A request that drafted nothing reports no draft counts.
  const drafted = complete ? timed.filter((item) => item.draft_n) : [];
  const drafts = (key: "draft_n" | "draft_n_accepted") =>
    drafted.length ? drafted.reduce((sum, item) => sum + (item[key] ?? 0), 0) : null;
  return {
    rate,
    promptMs: total("prompt_ms"),
    promptApprox: approx,
    promptRate: complete
      ? combinedRate(
          timed.map((item) => ({
            rate: (item.prompt_n ?? 0) > 1 ? item.prompt_per_second : undefined,
            ms: item.prompt_ms,
          })),
        )
      : null,
    generationMs: total("predicted_ms"),
    answerTokens: answer !== null && tokens !== null && answer < tokens ? answer : null,
    tokens,
    draftN: drafts("draft_n"),
    draftAccepted: drafts("draft_n_accepted"),
    firstTokenMs: complete ? (timed[0].first_token_ms ?? null) : null,
    cacheHits: total("cache_n"),
    chunks: total("chunks"),
    stopReason: replies.at(-1)?.stop_reason ?? null,
  };
}

export const sameReplyStats = (a: ReplyStats | null, b: ReplyStats | null) =>
  a === b ||
  (a !== null && b !== null &&
    (Object.keys(a) as (keyof ReplyStats)[]).every((key) => a[key] === b[key]));
