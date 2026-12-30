// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type * as Store from "../src/features/benchmarks/stores/benchmarks-store.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import * as sweeps from "../src/features/benchmarks/lib/engine-sweeps.ts";
import type * as Engine from "../src/features/benchmarks/lib/bench-engine.ts";
import * as managedEngine from "../src/lib/managed-engine.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const engine = loadWithStubs<typeof Engine>(
  new URL("../src/features/benchmarks/lib/bench-engine.ts", import.meta.url),
  { "@/lib/managed-engine": managedEngine },
);

test("there is a tab per engine, plus the loaded model's own if the list lacks it", () => {
  const list = [
    { engine: "llama.cpp", name: "llama.cpp", formats: ["gguf"] },
    { engine: "vllm", name: "vLLM", formats: ["safetensors"] },
  ];
  const ids = (status: Parameters<typeof engine.engineTabs>[1], rows = list) =>
    engine.engineTabs(rows, status).map((e) => e.engine);
  assert.deepEqual(ids(null), ["llama.cpp", "vllm"]);
  assert.deepEqual(ids({ active_model: "m", is_gguf: false, engine: "vllm" }), ["llama.cpp", "vllm"]);
  assert.deepEqual(ids({ active_model: "m", is_gguf: false, is_mlx: true, engine: "auto" }), [
    "llama.cpp",
    "vllm",
    "mlx",
  ]);
  assert.deepEqual(ids({ active_model: "m", is_gguf: true, engine: "auto" }, []), ["llama.cpp"]);
});

test("the picked engine keeps its tab while the engine list loads, and loses it if it was removed", () => {
  const status = { active_model: "m", is_gguf: true, engine: "auto" };
  const tab = (list: Engine.BenchEngine[] | null, picked: string) =>
    engine.engineTabs(list, status, picked).find((e) => e.engine === picked)?.name;
  assert.equal(tab(null, "strata"), "Strata");
  assert.equal(tab(null, "tabbyapi"), "ExLlamaV3");
  assert.equal(tab(null, "vllm"), "vLLM");
  assert.equal(tab(null, "npu"), "AMD NPU");
  assert.deepEqual(
    engine.engineTabs(null, status, "llama.cpp").map((e) => e.engine),
    ["llama.cpp"],
  );
  assert.equal(tab([{ engine: "llama.cpp", name: "llama.cpp", formats: ["gguf"] }], "strata"), undefined);
});

test("a removed engine never turns into llama.cpp before the loaded model is known, and can't run", () => {
  const list = [{ engine: "llama.cpp", name: "llama.cpp", formats: ["gguf"] }];
  const ids = (status: Parameters<typeof engine.engineTabs>[1]) =>
    engine.engineTabs(list, status, "vllm").map((e) => e.engine);
  assert.deepEqual(ids(null), ["llama.cpp", "vllm"]);
  assert.deepEqual(ids({ active_model: null, is_gguf: false, engine: "auto" }), ["llama.cpp"]);
  assert.equal(engine.engineConfirmed(list, null, "vllm"), false);
  assert.equal(engine.engineConfirmed(null, null, "vllm"), false);
  assert.equal(engine.engineConfirmed(null, "vllm", "vllm"), true);
  assert.equal(engine.engineConfirmed([...list, { engine: "vllm", name: "vLLM", formats: [] }], null, "vllm"), true);
  assert.equal(engine.engineConfirmed(null, null, "llama.cpp"), true);
  // Fallen back to llama.cpp while the removed engine's model is still picked.
  assert.equal(engine.engineConfirmed(list, null, "llama.cpp", "vllm"), false);
  assert.equal(engine.engineConfirmed(list, null, "llama.cpp", "llama.cpp"), true);
});

test("a tab shows its own engine's runs, and picks move only between engines that load the same files", () => {
  const vllm = { engine: "vllm", name: "vLLM", formats: [] };
  const llama = { engine: "llama.cpp", name: "llama.cpp", formats: [] };
  assert.equal(engine.ranOn({ meta: { engine: "vLLM" } }, vllm), true);
  assert.equal(engine.ranOn({ meta: { engine: "vLLM" } }, llama), false);
  assert.equal(engine.ranOn({ meta: {} }, llama), true);
  assert.equal(engine.sameFiles("llama.cpp", "strata"), true);
  assert.equal(engine.sameFiles("vllm", "transformers"), true);
  assert.equal(engine.sameFiles("vllm", "llama.cpp"), false);
  assert.equal(engine.sameFiles("npu", "vllm"), false);
});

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
      "../lib/bench-engine": engine,
      "../lib/bench-math": math,
      "../lib/engine-sweeps": sweeps,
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

test("context rows never keep a larger window from the model or engine before", async () => {
  globalThis.window = new EventTarget() as unknown as Window & typeof globalThis;
  const { useBenchmarksStore } = loadWithStubs<typeof Store>(
    new URL("../src/features/benchmarks/stores/benchmarks-store.ts", import.meta.url),
    {
      zustand: await import("zustand"),
      "zustand/middleware": { persist: (create: unknown) => create },
      "@/features/auth": { AUTH_SESSION_ENDING_EVENT: "session-ending" },
      "@/lib/toast": {},
      "../api/apply-to-chat": {},
      "../api/bench-runner": {},
      "../api/bench-runs-api": {},
      "../lib/bench-engine": engine,
      "../lib/bench-math": math,
      "../lib/engine-sweeps": sweeps,
    },
  );
  const store = useBenchmarksStore.getState;
  const sizes = () => store().config.variants.map((v) => v.load.max_seq_length);
  const offer = { engine: "strata", name: "Strata", sweeps: [{ field: "max_seq_length", values: null }] };
  const large = [8192, 16384, 32768, 65536, 131072];
  store().choosePreset("context", 131072);
  store().followContext("llama.cpp", 131072, null);
  assert.deepEqual(sizes(), large);

  // An engine whose model holds 8K: its window is known first, then it answers.
  store().chooseEngine("strata", false);
  store().followContext("strata", undefined, null);
  store().followContext("strata", 8192, null);
  store().followContext("strata", 8192, offer);
  assert.deepEqual(sizes(), [4096, 8192]);

  // A later answer for the same window keeps what the user unticked.
  store().toggleVariant("Context 4K");
  store().followContext("strata", 8192, null);
  store().followContext("strata", 8192, { ...offer });
  assert.deepEqual(store().disabled, ["Context 4K"]);

  // The same goes for another model on llama.cpp, and for one that never says its window.
  store().followContext("llama.cpp", 131072, null);
  assert.deepEqual(sizes(), large);
  store().followContext("llama.cpp", undefined, null);
  store().followContext("llama.cpp", 8192, null);
  assert.deepEqual(sizes(), [4096, 8192]);
  store().followContext("llama.cpp", 131072, null);
  store().followContext("vllm", null, { ...offer, engine: "vllm" });
  assert.deepEqual(sizes(), [4096, 8192, 16384, 32768]);
});
