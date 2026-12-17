// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { mock } from "node:test";
import { benchRunnerHarness } from "./helpers/bench-runner-harness.ts";

(globalThis as { window?: unknown }).window = globalThis;

test("a row load past the time limit is cancelled on the server by its request id", async (t) => {
  mock.timers.enable({ apis: ["setTimeout"] });
  t.after(() => mock.timers.reset());
  const h = benchRunnerHarness();
  const running = h.runner.runBenchmark(h.config, h.events, new AbortController().signal);
  await h.loadStarted();
  mock.timers.tick(8 * 60_000 + 1);
  const run = await running;

  assert.equal(run.outcomes[0].state, "error");
  assert.match(run.outcomes[0].reason ?? "", /Loading took over 8 min/);
  assert.ok(h.loads[0].load_request_id);
  assert.deepEqual(h.unloads, [
    { model_path: "org/model-GGUF", cancel_load_request_id: h.loads[0].load_request_id },
  ]);
});

test("Stop during a row load cancels that load on the server", async () => {
  const h = benchRunnerHarness();
  const ctl = new AbortController();
  const running = h.runner.runBenchmark(h.config, h.events, ctl.signal);
  await h.loadStarted();
  ctl.abort();
  const run = await running;

  assert.equal(run.outcomes[0].state, "cancelled");
  assert.deepEqual(
    h.unloads.map((u) => u.cancel_load_request_id),
    [h.loads[0].load_request_id],
  );
});

test("Stop during the swap to another model cancels that load before the restore", async () => {
  const h = benchRunnerHarness();
  const ctl = new AbortController();
  const running = h.runner.runBenchmark(
    { ...h.config, tuneModel: "org/other-GGUF", tuneVariant: "Q8_0", restoreAfter: true },
    h.events,
    ctl.signal,
  );
  await h.loadStarted();
  ctl.abort();
  await assert.rejects(running, { name: "AbortError" });

  assert.equal(h.loads[0].model_path, "org/other-GGUF");
  assert.deepEqual(h.unloads, [
    { model_path: "org/other-GGUF", cancel_load_request_id: h.loads[0].load_request_id },
  ]);
  // The restore follows the cancel and puts chat's own model back.
  assert.equal(h.loads.length, 2);
  assert.equal(h.loads[1].model_path, "org/model-GGUF");
});
