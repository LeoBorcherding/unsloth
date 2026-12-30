// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { SWEEP_KINDS, sweepVariants } from "../src/features/benchmarks/lib/bench-math.ts";
import {
  type EngineOffer,
  engineMismatch,
  engineTitle,
  engineVariants,
  offeredKinds,
  offerHold,
  rowsUnread,
  sweepFits,
  settingText,
  shortValue,
} from "../src/features/benchmarks/lib/engine-sweeps.ts";

const strata: EngineOffer = {
  engine: "strata",
  name: "Strata",
  sweeps: [
    { field: "engine_mtp", values: ["off", "on"] },
    { field: "engine_parallel_requests", values: [1, 2, 4] },
    { field: "max_seq_length", values: null },
  ],
};
const mlx: EngineOffer = {
  engine: "mlx",
  name: "MLX",
  sweeps: [{ field: "speculative_type", values: ["off", "mtp"] }],
};
const config = (sweep: (typeof SWEEP_KINDS)[number], offer?: EngineOffer) => ({
  sweep,
  variants: offer ? engineVariants(sweep, offer, 16384) : sweepVariants(sweep),
});

test("an engine offers what the server says it takes, and an unknown setting is left out", () => {
  assert.deepEqual(offeredKinds(strata), ["loaded", "drafter", "parallel", "context"]);
  const later = { engine: "later", name: "Later", sweeps: [{ field: "engine_new", values: [1, 2] }] };
  assert.deepEqual(offeredKinds(later), ["loaded"]);
  assert.deepEqual(engineVariants("context", strata, 16384).map((v) => v.load), [
    { max_seq_length: 4096 },
    { max_seq_length: 8192 },
    { max_seq_length: 16384 },
  ]);
  const labels = engineVariants("parallel", strata).map((v) => v.label);
  assert.deepEqual(labels, ["1 parallel request", "2 parallel requests", "4 parallel requests"]);
  assert.equal(engineTitle("parallel", strata), "Parallel Requests");
  assert.equal(engineTitle("parallel", null), "Parallel Slots");
});

test("rows built for one engine don't stay on another", () => {
  assert.equal(sweepFits(config("parallel", strata), strata), true);
  assert.equal(sweepFits(config("parallel", strata), null), false);
  assert.equal(sweepFits(config("parallel"), strata), false);
  assert.equal(sweepFits(config("spec"), mlx), false);
  assert.equal(sweepFits(config("spec", mlx), mlx), true);
  for (const kind of SWEEP_KINDS) assert.equal(sweepFits(config(kind), null), true, kind);
});

test("a row the server ran differently is not charted under its label", () => {
  const on = { label: "Draft layer on", load: { engine_mtp: "on" as const } };
  assert.equal(engineMismatch(on, { engine_mtp: "on" }, null), null);
  assert.match(engineMismatch(on, { engine_mtp: "off" }, null) ?? "", /draft layer off instead of on/);
  assert.match(
    engineMismatch(on, { engine_mtp: "on", context_length: 4096 }, { context_length: 8192 }) ?? "",
    /context 4096 instead of the 8192/,
  );
  const mtp = { label: "MTP", load: { speculative_type: "mtp" } };
  assert.match(
    engineMismatch(mtp, { speculative_type: "mtp", spec_fallback_reason: "drafter_not_found" }, null) ?? "",
    /no drafter/,
  );
  assert.equal(engineMismatch(mtp, { speculative_type: "mtp", spec_drafter_kind: "mtp" }, null), null);
});

test("a setting reads the way Run Settings words it, not as the server reports it", () => {
  assert.deepEqual(
    [
      settingText("engine_precision", "auto"),
      settingText("engine_precision", "bf16"),
      settingText("engine_kv_cache_dtype", "fp8"),
      settingText("engine_gpu_memory_utilization", 0.8),
      settingText("engine_parallelism", "tensor"),
      settingText("engine_mtp", "off"),
      settingText("mlx_kv_quant", "tq-4"),
      settingText("npu_power_mode", "powersaver"),
      settingText("speculative_type", "auto"),
      settingText("speculative_type", "mtp"),
      settingText("n_parallel", 4),
    ],
    ["As stored", "BF16", "FP8", "80%", "Tensor", "Off", "TurboQuant 4-bit", "Power saver", "Auto", "MTP", "4"],
  );
  assert.deepEqual(
    ["Weights · Full precision", "Context 8K"].map(shortValue),
    ["Full precision", "Context 8K"],
  );
});

test("Run waits for another engine's list, and a failed answer is an error", () => {
  const offer = { engine: "strata", name: "Strata", sweeps: [] };
  assert.deepEqual(offerHold("Strata", null, false), { pending: true, error: null });
  assert.match(offerHold("Strata", null, true).error ?? "", /Couldn't check this model on Strata/);
  assert.deepEqual(offerHold("Strata", offer, false), { pending: false, error: null });
  assert.deepEqual(offerHold(null, null, true), { pending: false, error: null });
});

test("llama.cpp's rows are never shown as another engine's", () => {
  const spec = { sweep: "spec" as const, variants: sweepVariants("spec") };
  const loaded = { sweep: "loaded" as const, variants: sweepVariants("loaded") };
  const offer = { engine: "vllm", name: "vLLM", sweeps: [] };
  assert.equal(rowsUnread("vLLM", spec, null), true);
  assert.equal(rowsUnread("vLLM", spec, offer), true);
  assert.equal(rowsUnread("vLLM", loaded, null), true);
  assert.equal(rowsUnread("vLLM", loaded, offer), false);
  assert.equal(rowsUnread(null, spec, null), false);
});
