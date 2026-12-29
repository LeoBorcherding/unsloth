// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { SWEEP_KINDS, sweepVariants } from "../src/features/benchmarks/lib/bench-math.ts";
import {
  offerHold,
  type EngineOffer,
  engineMismatch,
  engineTitle,
  engineVariants,
  offeredKinds,
  sweepFits,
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

test("Run waits for the engine it would load on, and a failed answer is an error", () => {
  const offer = { engine: "strata", name: "Strata", sweeps: [] };
  assert.deepEqual(offerHold("Strata", null, false), { pending: true, error: null });
  assert.match(offerHold("Strata", null, true).error ?? "", /Couldn't check this model on Strata/);
  assert.deepEqual(offerHold("Strata", offer, false), { pending: false, error: null });
  // Nothing to load: the model already runs there.
  assert.deepEqual(offerHold(null, null, true), { pending: false, error: null });
});
