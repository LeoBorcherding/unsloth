// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { benchRunnerHarness } from "./helpers/bench-runner-harness.ts";

// 8K / f16 / no speculation is resident; the sheet holds 32K / q4_0 / ngram, not applied yet.
const chatState = {
  activeGgufVariant: "Q4_K_M",
  customContextLength: 32768,
  loadedCustomContextLength: 8192,
  kvCacheDtype: "q4_0",
  loadedKvCacheDtype: "f16",
  speculativeType: "ngram",
  loadedSpeculativeType: "off",
  specDraftNMax: 8,
  loadedSpecDraftNMax: null,
  nParallel: 4,
  loadedNParallel: 1,
  reasoningBudget: 512,
  loadedReasoningBudgetRequested: null,
  reasoningBudgetMessage: "edited",
  loadedReasoningBudgetMessageRequested: null,
  loadedLlamaExtraArgs: null,
  tensorParallel: true,
  loadedTensorParallel: false,
  disableVision: true,
  loadedDisableVision: false,
  gpuMemoryMode: "manual",
  loadedGpuMemoryMode: "auto",
  gpuLayers: 20,
  loadedGpuLayers: null,
  nCpuMoe: 8,
  loadedNCpuMoe: null,
  nBatch: 4096,
  loadedNBatch: null,
  cacheRam: 2048,
  loadedCacheRam: null,
  selectedGpuIds: [1],
  loadedGpuIds: null,
};

const resident = {
  model_path: "org/model-GGUF",
  max_seq_length: 8192,
  cache_type_kv: "f16",
  speculative_type: "off",
  spec_draft_n_max: null,
  n_parallel: 1,
  reasoning_budget: -1,
  reasoning_budget_message: "",
  tensor_parallel: false,
  disable_vision: false,
  gpu_memory_mode: "auto",
  gpu_layers: -1,
  n_cpu_moe: 0,
};

test("the restore after a sweep reloads what was resident, not unapplied sheet edits", async () => {
  (globalThis as { window?: unknown }).window = globalThis;
  const h = benchRunnerHarness(chatState);
  const ctl = new AbortController();
  const running = h.runner.runBenchmark({ ...h.config, restoreAfter: true }, h.events, ctl.signal);
  await h.loadStarted();
  // The row itself starts from the sheet as it stands.
  assert.equal(h.loads[0].max_seq_length, 4096);
  assert.equal(h.loads[0].cache_type_kv, "q4_0");
  ctl.abort();
  await running;

  const restore = h.loads.at(-1) ?? {};
  assert.equal(restore.force_reload, true);
  for (const [field, value] of Object.entries(resident))
    assert.deepEqual(restore[field], value, field);
  for (const unset of ["n_batch", "cache_ram", "gpu_ids", "tensor_split"])
    assert.equal(unset in restore, false, `${unset} carried a pending edit`);
});
