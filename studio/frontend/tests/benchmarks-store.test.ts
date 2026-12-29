// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("logging out stops a run first, and its lease goes after a renewal still on its way", async () => {
  const order: string[] = [];
  let renew = () => {};
  globalThis.window = Object.assign(new EventTarget(), {
    setInterval: (fn: () => void) => {
      renew = fn;
      return 1;
    },
    clearInterval() {},
  }) as unknown as Window & typeof globalThis;
  let answer = () => {};
  let takes = 0;
  let finish = () => {};
  let running: AbortSignal | undefined;
  const signOut = () => window.dispatchEvent(new Event("session-ending", { cancelable: true }));
  const { useBenchmarksStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmarks/stores/benchmarks-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "zustand/middleware": { persist: (create: unknown) => create },
      "@/features/auth": { AUTH_SESSION_ENDING_EVENT: "session-ending" },
      "@/lib/toast": { toast: { info() {} } },
      "../api/apply-to-chat": {},
      "../api/bench-runner": {
        BenchSetupError: Error,
        runBenchmark: (_config: unknown, _events: unknown, signal: AbortSignal) =>
          new Promise((_, reject) => {
            running = signal;
            finish = () => reject(new Error("stopped"));
          }),
      },
      "../api/bench-runs-api": {
        BenchLeaseHeldError: class extends Error {},
        takeBenchLease: async () => {
          if (++takes === 1) return 0;
          await new Promise<void>((resolve) => {
            answer = resolve;
          });
          order.push("renewed");
          return 0;
        },
        releaseBenchLease: async () => void order.push("released"),
      },
      "../lib/bench-math": math,
    },
  );
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  const run = useBenchmarksStore.getState().start();
  await settle();
  renew();
  // Logging out waits for the restore, which needs the session.
  assert.equal(signOut(), false);
  assert.equal(running?.aborted, true);
  finish();
  await run;
  assert.equal(signOut(), true);
  await settle();
  assert.deepEqual(order, []);
  answer();
  await settle();
  assert.deepEqual(order, ["renewed", "released"]);
});

/** The store alone, optionally opened on what an earlier visit saved. */
async function openStore(saved?: unknown) {
  const { useBenchmarksStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmarks/stores/benchmarks-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "zustand/middleware": {
        persist:
          (create: (...a: unknown[]) => object, options: { merge: (saved: unknown, current: object) => object }) =>
          (...args: unknown[]) => {
            const current = create(...args);
            return saved ? options.merge(saved, current) : current;
          },
      },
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
const QUANTS = ["Q8_0", "Q6_K", "Q4_K_M"].map((q, i) => ({ quant: q, label: q, sizeBytes: 3 - i }));
const labels = (s: { config: math.BenchConfig }) => s.config.variants.map((v) => v.label);

test("with one quant ticked the rows are the sweep's own", async () => {
  const store = await openStore();
  for (const kind of math.SWEEP_KINDS) {
    store().choosePreset(kind, 32768);
    store().setQuants("org/a-GGUF", QUANTS, "Q8_0");
    assert.deepEqual(store().config.variants, math.sweepVariants(kind, 32768), kind);
  }
  // The last one stays on: a run needs something to load.
  store().toggleQuant("Q8_0");
  assert.deepEqual(store().tickedQuants, []);
});

test("a second quant switches the sweep to None, and a setting can still be picked after", async () => {
  const store = await openStore();
  store().setQuants("org/a-GGUF", QUANTS, "q8_0");
  store().toggleQuant("Q4_K_M");
  assert.equal(store().config.sweep, "none");
  assert.deepEqual(labels(store()), ["Q4_K_M", "Q8_0"]);
  assert.equal(store().config.baseline, "Q8_0");
  store().choosePreset("kv");
  const settings = math.sweepVariants("kv").length;
  assert.equal(store().config.variants.length, 2 * settings);
  assert.ok(store().config.baseline?.startsWith("Q8_0 \u00b7 "));
  // A third keeps the setting.
  store().toggleQuant("Q6_K");
  assert.equal(store().config.sweep, "kv");
  assert.equal(store().config.variants.length, 3 * settings);
  // Auto-tune is about one model's settings.
  store().chooseKind("tune");
  assert.deepEqual(store().config.variants, math.sweepVariants("tune"));
});

test("back on one quant the rows follow the one chat has loaded", async () => {
  const store = await openStore();
  store().setQuants("org/a-GGUF", QUANTS, "Q8_0");
  store().toggleQuant("Q4_K_M");
  store().toggleQuant("Q4_K_M");
  store().setQuants("org/a-GGUF", QUANTS, "Q6_K");
  assert.deepEqual(store().config.variants, math.sweepVariants("none"));
  // Another quant on its own is named in its load, not in every label.
  store().toggleQuant("Q4_K_M");
  store().toggleQuant("Q6_K");
  assert.deepEqual(math.rowQuants(store().config.variants), ["Q4_K_M"]);
  assert.deepEqual(labels(store()), ["Current Settings"]);
});

test("ticks and the star survive a new look at the disk, and start over for another model", async () => {
  const store = await openStore();
  store().setQuants("org/a-GGUF", QUANTS, "Q8_0");
  store().toggleQuant("Q4_K_M");
  store().toggleQuant("Q6_K");
  store().toggleVariant("Q6_K");
  store().setConfig({ baseline: "Q4_K_M" });
  store().setQuants("org/a-GGUF", QUANTS, "Q8_0");
  assert.deepEqual([store().config.baseline, store().disabled], ["Q4_K_M", ["Q6_K"]]);
  store().setQuants("org/a-GGUF", QUANTS.slice(0, 2), "Q8_0");
  assert.deepEqual([labels(store()), store().config.baseline], [["Q6_K", "Q8_0"], "Q8_0"]);
  store().setQuants("org/b-GGUF", QUANTS, "Q8_0");
  assert.deepEqual([store().tickedQuants, store().disabled], [[], []]);
  assert.equal(math.rowQuants(store().config.variants).length, 0);
});

test("more rows than the limit don't start, and say why", async () => {
  const store = await openStore();
  const many = Array.from({ length: 12 }, (_, i) => ({ quant: `Q${i}`, label: `Q${i}`, sizeBytes: i + 1 }));
  store().setQuants("org/a-GGUF", many, "Q0");
  for (const q of many.slice(1)) store().toggleQuant(q.quant);
  store().choosePreset("spec");
  assert.ok(store().config.variants.length > math.MAX_ROWS);
  await store().start();
  assert.match(store().error ?? "", /over the limit of 48/);
});

test("a page last left on a sweep this build doesn't have opens on the default one", async () => {
  const old = { sweep: "quant", variants: [{ label: "Q8_0", load: { gguf_variant: "Q8_0" } }] };
  const store = await openStore({ config: old, disabled: ["Q8_0"] });
  assert.equal(store().config.sweep, "spec");
  assert.deepEqual(store().config.variants, math.sweepVariants("spec"));
  // Rows saved before quants could be combined are kept as they were.
  const kv = math.sweepVariants("kv").slice(0, 2);
  const kept = await openStore({ config: { sweep: "kv", variants: kv } });
  assert.deepEqual(kept().sweepRows, kv);
});
