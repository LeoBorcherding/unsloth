// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import type {
  CodingRow,
  ReplyRecord,
  ReplyTimings,
} from "../src/features/coding/run-types.ts";
import {
  createTranscriptProjection,
  latestWindow,
  projectTranscript,
  type TranscriptWindow,
} from "../src/features/coding/transcript-model.ts";

const prompt = (id: string): CodingRow => ({
  id,
  entry_id: id,
  kind: "user",
  text: "Prompt",
});
const answer = (id: string, reply?: ReplyRecord): CodingRow => ({
  id: `${id}:0`,
  entry_id: id,
  kind: "assistant",
  text: "Answer",
  ...(reply ? { reply } : {}),
});
/** A message that only called a tool, merged with that call's result. */
const call = (id: string, reply?: ReplyRecord): CodingRow => ({
  id: `${id}:0`,
  entry_id: id,
  kind: "tool",
  tool: {
    invocation_id: id,
    call_id: id,
    request_id: null,
    name: "shell",
    title: "Run",
    status: "completed",
    output: "ok",
    clipped: false,
    quiet: false,
    row_group: null,
  },
  ...(reply ? { reply } : {}),
});
const reply = (
  timings: ReplyTimings | null,
  tokens = timings?.predicted_n ?? 7,
  stop_reason = "stop",
): ReplyRecord => ({ stop_reason, tokens, timings });

const first: ReplyTimings = {
  cache_n: 0,
  prompt_n: 1000,
  prompt_ms: 500,
  prompt_per_second: 2000,
  predicted_n: 100,
  predicted_ms: 1000,
  predicted_per_second: 100,
  draft_n: 40,
  draft_n_accepted: 30,
  first_token_ms: 620,
  chunks: 70,
};
const second: ReplyTimings = {
  cache_n: 1100,
  prompt_n: 100,
  prompt_ms: 100,
  prompt_per_second: 1000,
  predicted_n: 60,
  predicted_ms: 3000,
  predicted_per_second: 20,
  first_token_ms: 150,
  chunks: 60,
};

function stats(rows: CodingRow[], window: TranscriptWindow = latestWindow()) {
  return projectTranscript(rows, window).flatMap((block) =>
    block.kind === "prose" ? [block.stats] : [],
  );
}

test("a reply from one request shows that request's own figures", () => {
  assert.deepEqual(stats([prompt("u"), answer("a", reply(first))]), [
    {
      rate: 100,
      promptMs: 500,
      promptApprox: false,
      promptRate: 2000,
      generationMs: 1000,
      answerTokens: null,
      tokens: 100,
      draftN: 40,
      draftAccepted: 30,
      firstTokenMs: 620,
      cacheHits: 0,
      chunks: 70,
      stopReason: "stop",
    },
  ]);
});

test("a turn with several requests totals them and never counts the tools between", () => {
  const [shown] = stats([
    prompt("before"),
    answer("earlier", reply({ ...first, predicted_per_second: 999 })),
    prompt("u"),
    call("one", reply(first, 100, "tool_calls")),
    answer("a", reply(second)),
  ]).slice(1);
  // 160 tokens in 4 s, not the mean of 100 and 20 tok/s.
  assert.equal(shown?.rate, 40);
  assert.equal(shown?.generationMs, 4000);
  assert.equal(shown?.tokens, 160);
  assert.equal(shown?.promptMs, 600);
  assert.equal(shown?.promptRate?.toFixed(3), (1100 / 0.6).toFixed(3));
  assert.equal(shown?.cacheHits, 1100);
  assert.equal(shown?.chunks, 130);
  assert.equal(shown?.draftN, 40, "a request that drafted nothing adds nothing");
  assert.equal(shown?.firstTokenMs, 620, "from the first request");
  assert.equal(shown?.stopReason, "stop", "from the last request");
});

test("two replies in a row each count only their own requests", () => {
  const rows = [
    prompt("u"),
    call("one", reply(first)),
    answer("a", reply(second)),
    // The follow-up's own prompt is hidden.
    answer("b", reply(first)),
    answer("status", reply(null, 0)),
  ];
  const shown = stats(rows);
  assert.deepEqual(shown.map((item) => item?.tokens ?? null), [160, 100, null]);
  assert.deepEqual(shown.map((item) => item?.rate ?? null), [40, 100, null]);
  // The earlier reply marks the start, so the totals don't need older history.
  assert.equal(stats(rows.slice(1), latestWindow(null, true))[1]?.tokens, 100);
});

test("replies without a model server's own timings show nothing", () => {
  assert.deepEqual(stats([prompt("u"), answer("cloud", reply(null))]), [null]);
  assert.deepEqual(stats([prompt("u"), answer("saved-earlier")]), [null]);
  // llama.cpp reports 0 ms when it generated nothing.
  assert.deepEqual(
    stats([
      prompt("u"),
      answer("a", reply({ predicted_n: 0, predicted_ms: 0, predicted_per_second: 0 })),
    ]),
    [null],
  );
});

test("totals are left out when part of the turn is unknown", () => {
  const partial = (rows: CodingRow[], window?: TranscriptWindow) => {
    const [shown] = stats(rows, window);
    assert.ok(shown);
    const { rate, stopReason, promptApprox, ...totals } = shown;
    assert.equal(promptApprox, false);
    assert.deepEqual(new Set(Object.values(totals)), new Set([null]));
    return [rate, stopReason];
  };
  // One request of the turn went to a cloud model.
  assert.deepEqual(
    partial([prompt("u"), call("one", reply(null)), answer("a", reply(second))]),
    [20, "stop"],
  );
  // The turn began before the rows that are loaded.
  const tail = [call("one", reply(first)), answer("a", reply(second))];
  assert.deepEqual(partial(tail, latestWindow(null, true)), [40, "stop"]);
  assert.equal(stats(tail, latestWindow(null, false))[0]?.tokens, 160);
  // An entry too large to load inline has no figures yet.
  assert.deepEqual(
    partial([
      prompt("u"),
      { id: "big", entry_id: "big", kind: "content_ref" },
      answer("a", reply(second)),
    ]),
    [20, "stop"],
  );
});

test("a figure one request lacks is left out instead of undercounted", () => {
  const { chunks: _chunks, ...without } = second;
  const [shown] = stats([
    prompt("u"),
    call("one", reply(first)),
    answer("a", reply(without)),
  ]);
  assert.equal(shown?.chunks, null);
  assert.equal(shown?.tokens, 160);
});

test("figures measured outside the server say so and keep hidden thinking apart", () => {
  const [shown] = stats([
    prompt("u"),
    answer("a", reply({ ...second, source: "studio" }, 200)),
  ]);
  assert.equal(shown?.promptApprox, true);
  assert.equal(shown?.answerTokens, 60);
  assert.equal(shown?.tokens, 200);
});

test("only a finished reply has figures, and they reach a block shown before them", () => {
  const live = [prompt("u"), answer("a", reply(first))];
  assert.deepEqual(stats(live, latestWindow("request")), [null]);

  const projection = createTranscriptProjection();
  const tail = [call("one", reply(first)), answer("a", reply(second))];
  const older = projection.project(tail, latestWindow(null, true)).at(-1);
  const same = projection.project([...tail], latestWindow(null, true)).at(-1);
  assert.equal(same, older, "unchanged figures keep the block's identity");
  const whole = projection.project([prompt("u"), ...tail], latestWindow()).at(-1);
  assert.ok(whole?.kind === "prose");
  assert.equal(whole.stats?.tokens, 160, "loading the turn's start fills the totals");
});
