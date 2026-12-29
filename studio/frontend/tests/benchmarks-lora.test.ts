// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const lora = (name: string, scale = 1, path = `/loras/${name}.gguf`): math.BenchLora => ({ path, name, scale });
const labels = (loras: math.BenchLora[]) => math.sweepVariants("lora", null, null, loras).map((v) => v.label);

const TLDR = lora("org/qwen3-0.6b-tldr-GGUF");
const ALPACA = lora("org/qwen3-0.6b-alpaca-GGUF", 0.5);

test("the rows are no adapter, each one alone, and the stack", () => {
  assert.deepEqual(labels([]), []);
  assert.deepEqual(labels([TLDR]), ["No adapter", "qwen3-0.6b-tldr"]);
  const rows = math.sweepVariants("lora", null, null, [TLDR, ALPACA]);
  assert.deepEqual(rows.map((v) => v.label), [
    "No adapter",
    "qwen3-0.6b-tldr",
    "qwen3-0.6b-alpaca \u00d70.5",
    "tldr + alpaca",
  ]);
  assert.deepEqual(rows.map((v) => v.load.loras), [[], [TLDR], [ALPACA], [TLDR, ALPACA]]);
  assert.equal(math.defaultBaseline(rows), "No adapter");
});

test("three adapters add every pair and all of them together", () => {
  assert.deepEqual(labels([lora("a"), lora("b"), lora("c")]), [
    "No adapter", "a", "b", "c", "a + b", "a + c", "b + c", "All 3 stacked",
  ]);
  assert.equal(labels(["a", "b", "c", "d"].map((n) => lora(n))).length, 12);
});

test("labels stay distinct and short, so results never land on another row", () => {
  const same = [lora("org/a", 1, "/x/adapter.gguf"), lora("org/a", 1, "/y/adapter.gguf")];
  assert.deepEqual(labels(same), ["No adapter", "a", "a (2)", "a + a (2)"]);
  assert.deepEqual(labels([lora("No adapter")]), ["No adapter", "No adapter (2)"]);
  const long = [1, 2, 3, 4].map((n) => lora(`${"a-very-long-adapter-name-".repeat(6)}${n}`, 0.25));
  const got = labels(long);
  assert.equal(new Set(got).size, got.length);
  for (const label of got) assert.ok(label.length <= 48, label);
});

test("a row replaces chat's adapters however they were written, and nothing else", () => {
  const sent = (args: string[], loras: math.BenchLora[]) =>
    math.variantLoad({ model_path: "m", llama_extra_args: args }, { label: "row", load: { loras } }).llama_extra_args;
  for (const own of [
    ["--lora", "/a.gguf,/b.gguf"],
    ["--lora=/a.gguf", "--lora-scaled=/b.gguf:0.5"],
    ["--lora-scaled", "/a.gguf", "0.5"],
    ["--lora_scaled", "/a.gguf:0.5"],
    ["--lora_scaled=/a.gguf:0.5"],
  ])
    assert.deepEqual(sent(["--threads", "8", ...own, "--mlock"], []), ["--threads", "8", "--mlock"], own.join(" "));
  assert.deepEqual(sent([], [lora("z", 0)]), ["--lora-scaled", "/loras/z.gguf:0"]);
});

test("the sweep starts from the adapters chat has loaded, at their scales", () => {
  assert.deepEqual(math.lorasFromArgs(null), []);
  assert.deepEqual(math.lorasFromArgs(["--threads", "8", "--lora", "/x/a.gguf", "--lora-scaled", "C:\\l\\b.gguf:0.5"]), [
    { path: "/x/a.gguf", name: "a", scale: 1 },
    { path: "C:\\l\\b.gguf", name: "b", scale: 0.5 },
  ]);
  assert.equal(math.lorasFromArgs(["--lora", "/1,/2,/3,/4,/5"]).length, math.MAX_LORAS);
});

test("the chart's fine print gives every adapter's scale, by name and not by path", () => {
  const variants = math.sweepVariants("lora", null, null, [TLDR, ALPACA]);
  const run = {
    model: "m", ggufVariant: null, kv: null, context: null, createdAt: 0, meta: {},
    config: { sweep: "lora", variants, repetitions: 1, warmup: 0, maxTokens: 8, rotatePrompts: false },
    base: [{ field: "llama_extra_args", label: "Extra llama-server args", value: "--lora /mine.gguf" }],
  } as unknown as math.BenchRun;
  const lines = math.footerLines(run).join("\n");
  assert.match(lines, /LoRA adapters: qwen3-0\.6b-tldr \u00d71, qwen3-0\.6b-alpaca \u00d70\.5/);
  // Every row sets its own adapters, so chat's are not what ran.
  assert.match(lines, /Extra llama-server args varied/);
  assert.doesNotMatch(lines, /\.gguf/);
});

test("adapters that tie with no adapter leave no adapter as the pick", () => {
  const rows = math.sweepVariants("lora", null, null, [TLDR, ALPACA]);
  const speed = [50, 50.5, 50.2, 50.9];
  const spread = rows.map((v, i) => ({ label: v.label, mean: speed[i], min: speed[i], max: speed[i] }));
  assert.equal(math.simplestTied(spread, rows)?.pick.label, "No adapter");
});

test("changing a scale or adding an adapter keeps the rows switched off and the baseline", async () => {
  const { useBenchmarksStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmarks/stores/benchmarks-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "zustand/middleware": { persist: (create: unknown) => create },
      "@/features/auth": {},
      "@/lib/toast": {},
      "../api/apply-to-chat": {},
      "../api/bench-runner": {},
      "../api/bench-runs-api": {},
      "../lib/bench-math": math,
    },
  );
  const store = useBenchmarksStore.getState;
  store().choosePreset("lora");
  assert.deepEqual(store().config.variants, []);
  store().setLoras([lora("a"), lora("b")]);
  assert.equal(store().config.baseline, "No adapter");
  store().toggleVariant("b");
  store().setConfig({ baseline: "a" });
  store().setLoras([lora("a", 0.5), lora("b", 0.25), lora("c")]);
  assert.equal(store().config.baseline, "a \u00d70.5");
  assert.deepEqual(store().disabled, ["b \u00d70.25"]);
  // Another sweep and back keeps the adapters.
  store().choosePreset("kv");
  store().choosePreset("lora");
  assert.equal(store().config.variants.length, 8);
  // The starred adapter is gone, so the default comes back.
  store().setConfig({ baseline: "c" });
  store().setLoras([lora("a")]);
  assert.equal(store().config.baseline, "No adapter");
});
