// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  type ColabLaunchJob,
  type ColabSession,
  colabStageLabel,
  unlistedColabVms,
} from "../src/features/chat/colab-vms.ts";

const vm = (session: string, provider_id: string | null): ColabSession => ({
  session,
  name: session,
  gpu: "L4",
  provider_id,
  created_at: "2026-12-30T00:00:00+00:00",
});
const job = (
  session: string,
  state: ColabLaunchJob["state"],
): ColabLaunchJob => ({
  id: "j",
  name: session,
  gpu: "L4",
  session,
  model: "unsloth/Qwen3.5-9B-GGUF",
  stage: "installing",
  state,
  error: null,
  setup: [],
  provider_id: null,
  started_at: "2026-12-30T00:00:00+00:00",
  finished_at: null,
  log: [],
});

test("a VM without a connection row stays stoppable", () => {
  const sessions = [vm("linked", "p1"), vm("deleted", "gone"), vm("lost", null)];
  const names = (current: ColabLaunchJob | null) =>
    unlistedColabVms(sessions, new Set(["p1"]), current).map((s) => s.session);
  assert.deepEqual(names(null), ["deleted", "lost"]);
  assert.deepEqual(names(job("lost", "running")), ["deleted"]);
  assert.deepEqual(names(job("lost", "failed")), ["deleted", "lost"]);
});

test("stages have labels", () => {
  assert.equal(colabStageLabel("linking"), "Adding the connection");
});

test("deleting a Colab connection stops its VM instead", () => {
  const page = readFileSync(
    new URL("../src/features/chat/chat-providers-dialog.tsx", import.meta.url),
    "utf8",
  );
  assert.match(
    page,
    /colabVm \? colab\.setStopTarget\(colabVm\) : setPendingDeleteProvider\(provider\)/,
  );
});
