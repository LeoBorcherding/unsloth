// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** GRPO sample answers: the stream field, the runtime store and the best-first ordering the card shows. */

import assert from "node:assert/strict";
import test from "node:test";

import {
  formatSampleScore,
  rankSampleItems,
  rlRewardLabel,
  sampleScoreTone,
} from "../src/features/studio/sections/charts/grpo-sample-items.ts";
import {
  consumeTrainingProgressStream,
  parseRlSample,
} from "../src/features/training/lib/training-sse-stream.ts";
import { newerRlSample } from "../src/features/training/stores/training-runtime-store.ts";
import type { RlSample } from "../src/features/training/types/runtime.ts";

const SAMPLE = {
  seq: 2,
  step: 5,
  prompt: "What is 48 + 24?",
  answer: "72",
  items: [
    { completion: "70", total: 0.5, rewards: { numeric_match: 0, xml_format: 0.5 } },
    { completion: "72", total: 2.5, rewards: { numeric_match: 1, xml_format: 0.5 } },
    { completion: "", total: 0, rewards: { numeric_match: 0, xml_format: null } },
  ],
};

test("parseRlSample keeps a well-formed group", () => {
  assert.deepEqual(parseRlSample(SAMPLE), SAMPLE);
});

test("parseRlSample drops malformed items and nulls bad scores", () => {
  const parsed = parseRlSample({
    seq: 1,
    step: "3",
    prompt: 7,
    items: [
      null,
      { completion: 12, total: 1 },
      { completion: "ok", total: Number.NaN, rewards: { a: "x", b: 1 } },
    ],
  });
  assert.deepEqual(parsed, {
    seq: 1,
    step: null,
    prompt: "",
    answer: null,
    items: [{ completion: "ok", total: 0, rewards: { a: null, b: 1 } }],
  });
});

test("parseRlSample is null without a seq or any completion", () => {
  assert.equal(parseRlSample(undefined), null);
  assert.equal(parseRlSample(null), null);
  assert.equal(parseRlSample([]), null);
  assert.equal(parseRlSample({ items: SAMPLE.items }), null);
  assert.equal(parseRlSample({ seq: 1, items: [] }), null);
});

test("a progress frame carries rl_sample; one without it parses to null", async () => {
  const base = {
    job_id: "job",
    step: 5,
    total_steps: 10,
    loss: 0.1,
    learning_rate: null,
    progress_percent: 50,
    epoch: null,
    elapsed_seconds: null,
    eta_seconds: null,
    grad_norm: null,
    num_tokens: null,
    eval_loss: null,
  };
  const frames = [
    `event: progress\nid: 5\ndata: ${JSON.stringify({ ...base, rl_sample: SAMPLE })}\n\n`,
    `event: progress\nid: 6\ndata: ${JSON.stringify({ ...base, step: 6 })}\n\n`,
  ].join("");
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(frames));
      controller.close();
    },
  });
  const seen: (RlSample | null | undefined)[] = [];
  await consumeTrainingProgressStream({
    body,
    signal: new AbortController().signal,
    onEvent: (event) => seen.push(event.payload.rl_sample),
  });
  assert.deepEqual(seen, [SAMPLE, null]);
});

test("the store keeps the shown group until a different one arrives", () => {
  const first = parseRlSample(SAMPLE);
  const second = parseRlSample({ ...SAMPLE, seq: 3 });
  assert.equal(newerRlSample(null, null), null);
  assert.equal(newerRlSample(first, null), first);
  assert.equal(newerRlSample(first, parseRlSample(SAMPLE)), first);
  assert.equal(newerRlSample(first, second), second);
});

test("rankSampleItems puts the best total first and marks it", () => {
  const ranked = rankSampleItems(SAMPLE.items);
  assert.deepEqual(
    ranked.map((item) => [item.completion, item.index, item.best]),
    [
      ["72", 1, true],
      ["70", 0, false],
      ["", 2, false],
    ],
  );
});

test("rankSampleItems keeps generation order on ties and marks no best when all tie", () => {
  const tied = [
    { completion: "a", total: 1, rewards: {} },
    { completion: "b", total: 2, rewards: {} },
    { completion: "c", total: 2, rewards: {} },
  ];
  assert.deepEqual(
    rankSampleItems(tied).map((item) => [item.completion, item.best]),
    [
      ["b", true],
      ["c", true],
      ["a", false],
    ],
  );
  const flat = tied.map((item) => ({ ...item, total: 0 }));
  assert.ok(rankSampleItems(flat).every((item) => !item.best));
  assert.deepEqual(rankSampleItems([]), []);
});

test("scores format with a sign and tone by sign", () => {
  assert.equal(formatSampleScore(2.5), "+2.5");
  assert.equal(formatSampleScore(-0.333), "-0.33");
  assert.equal(formatSampleScore(0), "0");
  assert.equal(formatSampleScore(null), "–");
  assert.equal(sampleScoreTone(1), "positive");
  assert.equal(sampleScoreTone(-1), "negative");
  assert.equal(sampleScoreTone(0), "neutral");
  assert.equal(sampleScoreTone(null), "neutral");
});

test("reward labels translate known types and keep a duplicate's number", () => {
  const t = (key: string) => `[${key}]`;
  assert.equal(rlRewardLabel("xml_format", t), "[studio.params.grpoRewardXmlFormat]");
  assert.equal(
    rlRewardLabel("xml_format_2", t),
    "[studio.params.grpoRewardXmlFormat] 2",
  );
  assert.equal(rlRewardLabel("custom", t), "custom");
});
