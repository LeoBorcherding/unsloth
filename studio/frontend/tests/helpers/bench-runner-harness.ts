// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as benchMath from "../../src/features/benchmarks/lib/bench-math.ts";
import { loadWithStubs } from "./module-stubs.ts";

type Payload = Record<string, unknown>;
export type BenchRunner = {
  runBenchmark: (
    config: unknown,
    events: unknown,
    signal: AbortSignal,
  ) => Promise<{ outcomes: { state: string; reason?: string }[] }>;
};

/**
 * bench-runner with the backend stubbed. A load sent with an abort signal (a sweep row or a model
 * swap) hangs until that signal aborts, like a load stuck on the server; the restore is sent
 * without one and settles at once. Every unload POST is recorded.
 */
export function benchRunnerHarness(chatState: Payload = {}) {
  const loads: Payload[] = [];
  const unloads: Payload[] = [];
  const status = {
    active_model: "org/model-GGUF",
    is_gguf: true,
    gguf_variant: "Q4_K_M",
  };
  const state = {
    hydratePersistedSettings: async () => undefined,
    reasoningBudget: -1,
    params: {
      temperature: 0,
      topP: 1,
      topK: 0,
      minPMode: "server-default",
      minP: 0,
      repetitionPenalty: 1,
      presencePenalty: 0,
    },
    ...chatState,
  };
  const store = { getState: () => state };
  const chat = {
    getInferenceStatus: async () => status,
    loadModel: (payload: Payload, opts: { signal?: AbortSignal }) => {
      loads.push(payload);
      if (!opts.signal)
        return Promise.resolve({ model: String(payload.model_path) });
      return new Promise((_, reject) =>
        opts.signal?.addEventListener("abort", () => reject(opts.signal?.reason)),
      );
    },
    useChatRuntimeStore: store,
    GPU_LAYERS_AUTO: -1,
  };
  const chatBase = loadWithStubs<Payload>(
    new URL("../../src/features/benchmarks/api/chat-base.ts", import.meta.url),
    {
      "@/features/chat": chat,
      "zustand/react/shallow": { useShallow: (f: unknown) => f },
      "../lib/bench-math": benchMath,
    },
  );
  const runner = loadWithStubs<BenchRunner>(
    new URL("../../src/features/benchmarks/api/bench-runner.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (url: string, init?: { body?: string }) => {
          if (url === "/api/inference/unload")
            unloads.push(init?.body ? JSON.parse(init.body) : {});
          return new Response("{}", { status: 200 });
        },
      },
      "@/features/chat": chat,
      "@/hooks/gpu-memory-display": { gpuMemoryDisplay: () => ({ usageGpu: null }) },
      "@/hooks/gpu-vram": { resolveGpuVramUsedGb: () => null },
      "./chat-session": {},
      "../lib/chat-hold": { holdChatSettings: () => ({ release: () => undefined }) },
      "./chat-base": chatBase,
      "../lib/bench-math": benchMath,
    },
  );
  const config = {
    sweep: "context",
    variants: [{ label: "ctx 4096", load: { max_seq_length: 4096 } }],
    baseline: null,
    promptSet: "",
    customPrompt: "hi",
    rotatePrompts: false,
    maxTokens: 16,
    warmup: 0,
    repetitions: 1,
    temperature: 0,
    seed: 1,
    restoreAfter: false,
  };
  const events = {
    onStart: () => undefined,
    onOutcome: () => undefined,
    onResult: () => undefined,
    onProgress: () => undefined,
  };
  const loadStarted = async (n = 1) => {
    for (let i = 0; i < 500 && loads.length < n; i++)
      await new Promise((r) => setImmediate(r));
    if (loads.length < n) throw new Error("the load never started");
  };
  return { runner, chatBase, config, events, loads, unloads, loadStarted };
}
