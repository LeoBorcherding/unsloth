// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const lora = (name: string, scale = 1, path = `/loras/${name}.gguf`): math.BenchLora => ({ path, name, scale });
const labels = (loras: math.BenchLora[]) => math.loraVariants(loras).map((v) => v.label);

const TLDR = lora("org/qwen3-0.6b-tldr-GGUF");
const ALPACA = lora("org/qwen3-0.6b-alpaca-GGUF", 0.5);

test("the rows are no adapter, each one alone, and the stack", () => {
  assert.deepEqual(labels([]), ["No adapter"]);
  assert.deepEqual(math.loraVariants([], { none: false }), []);
  assert.deepEqual(labels([TLDR]), ["No adapter", "qwen3-0.6b-tldr"]);
  const rows = math.loraVariants([TLDR, ALPACA]);
  assert.deepEqual(rows.map((v) => v.label), [
    "No adapter",
    "tldr",
    "alpaca \u00d70.5",
    "tldr + alpaca",
  ]);
  assert.deepEqual(rows.map((v) => v.load.loras), [[], [TLDR], [ALPACA], [TLDR, ALPACA]]);
  assert.equal(math.defaultBaseline(rows), "No adapter");
  const alone = math.loraVariants([TLDR, ALPACA], { none: false, stacks: false });
  assert.deepEqual(alone.map((v) => v.load.loras), [[TLDR], [ALPACA]]);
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
});

test("an adapter chat loaded with the older --lora_scaled spelling is still chat's", () => {
  for (const args of [["--lora_scaled", "/x/a.gguf:0.5"], ["--lora_scaled=/x/a.gguf:0.5"]])
    assert.deepEqual(math.lorasFromArgs(args), [{ path: "/x/a.gguf", name: "a", scale: 0.5 }]);
});

test("chat's own adapters are never dropped to make room for another", () => {
  assert.equal(math.lorasFromArgs(["--lora", "/1,/2,/3,/4,/5"]).length, 5);
  const full = math.lorasFromArgs(["--lora", "/1,/2,/3,/4"]);
  assert.equal(math.canPickLora(full, "/5"), false);
  assert.equal(math.canPickLora(full, "/1"), true);
  assert.equal(math.canPickLora(full.slice(1), "/5"), true);
});

test("the chart's fine print gives every adapter's scale, by name and not by path", () => {
  const variants = math.loraVariants([TLDR, ALPACA]);
  const run = {
    model: "m", ggufVariant: null, kv: null, context: null, createdAt: 0, meta: {},
    config: { sweep: "none", variants, repetitions: 1, warmup: 0, maxTokens: 8, rotatePrompts: false },
    base: [{ field: "llama_extra_args", label: "Extra llama-server args", value: "--lora /mine.gguf" }],
  } as unknown as math.BenchRun;
  const lines = math.footerLines(run).join("\n");
  assert.match(lines, /LoRA adapters: qwen3-0\.6b-tldr \u00d71, qwen3-0\.6b-alpaca \u00d70\.5/);
  // Every row sets its own adapters, so chat's are not what ran.
  assert.match(lines, /Extra llama-server args varied/);
  assert.doesNotMatch(lines, /\.gguf/);
  // One choice for every row isn't chat's either.
  const kv = math.combineRows([math.loraVariants([ALPACA], { none: false }), math.sweepVariants("kv")]);
  const one = math.footerLines({ ...run, config: { ...run.config, sweep: "kv", variants: kv } }).join("\n");
  assert.match(one, /LoRA adapters: qwen3-0\.6b-alpaca \u00d70\.5/);
  assert.doesNotMatch(one, /\.gguf|object Object/);
});

test("a run's title says it compared adapters", () => {
  const loras = math.loraVariants([TLDR, ALPACA]);
  const quants = math.quantVariants([{ quant: "Q8_0", label: "Q8_0", sizeBytes: 2 }, { quant: "Q4", label: "Q4", sizeBytes: 1 }]);
  const title = (sweep: math.SweepKind, ...lists: math.Variant[][]) =>
    math.runTitle({ sweep, variants: math.combineRows([...lists, math.sweepVariants(sweep)]) });
  assert.equal(title("none", loras), "LoRA Adapters");
  assert.equal(title("none", quants, loras), "Quants \u00b7 LoRA Adapters");
  assert.equal(title("kv", quants, loras), "KV Cache Dtype \u00b7 2 quants \u00b7 4 LoRA choices");
  // Two scales of one adapter can't be compared, so one choice is no comparison.
  assert.equal(title("kv", math.loraVariants([TLDR], { none: false })), "KV Cache Dtype");
});

test("adapters that tie with no adapter leave no adapter as the pick", () => {
  const rows = math.loraVariants([TLDR, ALPACA]);
  const speed = [50, 50.5, 50.2, 50.9];
  const spread = rows.map((v, i) => ({ label: v.label, mean: speed[i], min: speed[i], max: speed[i] }));
  assert.equal(math.simplestTied(spread, rows)?.pick.label, "No adapter");
});

async function openStore() {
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
  return useBenchmarksStore.getState;
}
const QUANTS = ["Q8_0", "Q4_K_M"].map((q, i) => ({ quant: q, label: q, sizeBytes: 2 - i }));
const rows = (s: { config: math.BenchConfig }) => s.config.variants.map((v) => v.label);

test("with nothing picked every sweep's rows run what chat has loaded", async () => {
  const store = await openStore();
  for (const kind of math.SWEEP_KINDS) {
    store().choosePreset(kind, 32768);
    assert.deepEqual(store().config.variants, math.sweepVariants(kind, 32768), kind);
  }
});

test("quants, adapters and a setting combine, one quant at a time", async () => {
  const store = await openStore();
  store().choosePreset("kv");
  store().setQuants("org/m-GGUF", QUANTS, "Q8_0");
  store().pickLoras({ loras: [lora("a"), lora("b")], noAdapter: true });
  // Several choices compare the adapters alone until a setting is picked, as with quants.
  assert.equal(store().config.sweep, "none");
  assert.deepEqual(rows(store()), ["No adapter", "a", "b", "a + b"]);
  store().toggleQuant("Q4_K_M");
  assert.deepEqual(rows(store()).slice(0, 5), [
    "Q4_K_M \u00b7 No adapter", "Q4_K_M \u00b7 a", "Q4_K_M \u00b7 b", "Q4_K_M \u00b7 a + b", "Q8_0 \u00b7 No adapter",
  ]);
  store().choosePreset("parallel");
  assert.equal(store().config.variants.length, 2 * 4 * math.sweepVariants("parallel").length);
  store().pickLoras({ stackLoras: false });
  assert.equal(store().config.sweep, "parallel");
  assert.equal(store().config.variants.length, 2 * 3 * math.sweepVariants("parallel").length);
  // Auto-tune is about one model's settings.
  store().chooseKind("tune");
  assert.deepEqual(store().config.variants, math.sweepVariants("tune"));
});

test("one adapter runs on every row without changing the names", async () => {
  const store = await openStore();
  store().choosePreset("kv");
  store().pickLoras({ loras: [ALPACA] });
  assert.deepEqual(rows(store()), math.sweepVariants("kv").map((v) => v.label));
  assert.ok(store().config.variants.every((v) => v.load.loras?.[0] === ALPACA));
});

test("changing a scale or adding an adapter keeps the rows switched off and the baseline", async () => {
  const store = await openStore();
  store().pickLoras({ loras: [lora("a"), lora("b")], noAdapter: true });
  assert.equal(store().config.baseline, "No adapter");
  store().toggleVariant("b");
  store().setConfig({ baseline: "a" });
  store().pickLoras({ loras: [lora("a", 0.5), lora("b", 0.25), lora("c")] });
  assert.equal(store().config.baseline, "a \u00d70.5");
  assert.deepEqual(store().disabled, ["b \u00d70.25"]);
  // Another sweep keeps the adapters.
  store().choosePreset("kv");
  store().choosePreset("none");
  assert.equal(store().config.variants.length, 8);
  // The starred adapter is gone, so the default comes back.
  store().setConfig({ baseline: "c" });
  store().pickLoras({ loras: [lora("a")] });
  assert.equal(store().config.baseline, "No adapter");
});

test("another model starts over with its own adapters, a new look at the disk doesn't", async () => {
  const store = await openStore();
  store().pickLoras({ loras: [lora("a")], noAdapter: true });
  store().setQuants("org/m-GGUF", QUANTS, "Q8_0");
  store().setQuants("org/m-GGUF", QUANTS, "Q4_K_M");
  assert.equal(store().loras.length, 1);
  store().setQuants("org/other-GGUF", QUANTS, "Q8_0");
  assert.deepEqual([store().loras, store().noAdapter], [[], false]);
  assert.ok(store().config.variants.every((v) => !v.load.loras));
});

test("the last model's picks are gone before the new model's quants are read, or when they can't be", async () => {
  const store = await openStore();
  store().followModel("org/m-GGUF", "Q8_0");
  store().setQuants("org/m-GGUF", QUANTS, "Q8_0");
  store().pickLoras({ loras: [lora("a")], noAdapter: true });
  store().toggleQuant("Q4_K_M");
  store().followModel("org/m-GGUF", "Q4_K_M");
  assert.deepEqual([store().loras.length, store().tickedQuants.length], [1, 2]);
  store().followModel("org/other-GGUF", "Q8_0");
  assert.deepEqual([store().loras, store().noAdapter, store().tickedQuants], [[], false, []]);
  assert.ok(store().config.variants.every((v) => !v.load.loras && !v.load.gguf_variant));
});
