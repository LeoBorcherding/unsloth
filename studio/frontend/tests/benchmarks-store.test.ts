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
  const exl = { engine: "tabbyapi", name: "ExLlamaV3", formats: ["exl3", "safetensors"] };
  const own = { engine: "transformers", name: "Transformers", formats: ["safetensors"] };
  assert.equal(engine.canMove("org/model-exl3", "tabbyapi", own), false);
  assert.equal(engine.canMove("org/model-exl3", "tabbyapi", exl), true);
  assert.equal(engine.canMove("org/model", "tabbyapi", own), true);
  assert.equal(engine.canMove("org/model", "transformers", exl), true);
  assert.equal(engine.canMove("org/model-GGUF", "llama.cpp", own), false);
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
