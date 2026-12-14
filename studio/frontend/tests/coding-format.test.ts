// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  duration,
  shortAge,
  shortDuration,
  tokenCount,
} from "../src/features/coding/format.ts";

test("durations read as the design writes them", () => {
  assert.deepEqual(
    [38_000, 72_000, 120_000, 303_000, 552_000, 720_000, 3_900_000].map(
      duration,
    ),
    ["38s", "1m 12s", "2m", "5m 03s", "9m 12s", "12m", "1h 5m"],
  );
});

test("a pill reads the same rounded time as its card, without the seconds past a minute", () => {
  assert.deepEqual(
    [12_600, 552_000, 3_900_000].map((ms) => [shortDuration(ms), duration(ms)]),
    [
      ["13s", "13s"],
      ["9m", "9m 12s"],
      ["1h 5m", "1h 5m"],
    ],
  );
});

test("list ages keep one unit and can read now below a minute", () => {
  assert.deepEqual(
    [38_000, 120_000, 3_700_000, 3 * 86_400_000].map((ms) => shortAge(ms)),
    ["38s", "2m", "1h", "3d"],
  );
  assert.equal(shortAge(38_000, { nowBelowMinute: true }), "now");
});

test("token counts shorten to thousands and millions", () => {
  assert.deepEqual([900, 126_400, 1_240_000].map(tokenCount), [
    "900",
    "126k",
    "1.2M",
  ]);
});
