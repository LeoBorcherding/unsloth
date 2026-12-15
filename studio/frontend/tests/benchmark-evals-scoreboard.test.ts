// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./bundler-resolver.mjs", import.meta.url);

const libUrl = new URL(
  "../src/features/benchmark/lib/scoreboard.ts",
  import.meta.url,
);

type Run = {
  id: string;
  task: string;
  model: string;
  created_at: string;
  default_metric: string | null;
  metrics: { name: string; score: number; stderr: string | null }[];
};

const run = (
  i: number,
  model: string,
  metric: string,
  score: number,
  task = "arc_easy",
): Run => ({
  id: `r${i}`,
  task,
  model,
  created_at: `2026-12-${String(i + 1).padStart(2, "0")}T00:00:00Z`,
  default_metric: metric,
  metrics: [{ name: metric, score, stderr: null }],
});

async function load() {
  assert.ok(existsSync(libUrl), "scoreboard logic lives in lib/scoreboard.ts");
  return (await import(libUrl.href)) as {
    scoreboardData: (
      runs: Run[],
      maxModels: number,
    ) => {
      groups: { task: string; bars: { model: string; score: number }[] }[];
      models: string[];
      best: { model: string; score: number } | undefined;
    };
  };
}

test("bits_per_byte in [0,1] is not drawn as a percent and cannot win Best score", async () => {
  const { scoreboardData } = await load();
  const data = scoreboardData(
    [
      run(0, "a", "acc,none", 0.4),
      run(1, "b", "bits_per_byte,none", 0.71, "wikitext"),
    ],
    7,
  );
  assert.deepEqual(
    data.groups.map((g) => g.task),
    ["arc_easy"],
  );
  assert.equal(data.best?.model, "a");
});

test("the seven most recently evaluated models are shown, not the first seven ever", async () => {
  const { scoreboardData } = await load();
  const runs = Array.from({ length: 9 }, (_, i) =>
    run(i, `m${i}`, "acc,none", 0.5),
  );
  const data = scoreboardData(runs, 7);
  assert.equal(data.models.length, 7);
  assert.ok(data.models.includes("m8"), "the newest model shows");
  assert.ok(!data.models.includes("m0") && !data.models.includes("m1"));
  // Colours follow first appearance among the shown models, so they stay put until one drops off.
  assert.deepEqual(data.models, ["m2", "m3", "m4", "m5", "m6", "m7", "m8"]);
});

test("the scoreboard component uses the shared logic", () => {
  const board = readFileSync(
    new URL(
      "../src/features/benchmark/components/eval-scoreboard.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(board, /scoreboardData\(runs, palette\.length\)/);
  assert.doesNotMatch(board, /m\.score < 0 \|\| m\.score > 1/);
});
