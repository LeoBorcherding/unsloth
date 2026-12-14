// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { mock, test } from "node:test";
import {
  TERMINAL_POLL_MS,
  createBackgroundTerminals,
} from "../src/features/coding/background-terminals.ts";
import type { BackgroundTerminalEntry } from "../src/features/coding/run-types.ts";
import { toBackgroundTerminals } from "../src/features/coding/workspace-model.ts";

const settle = () => new Promise((resolve) => setImmediate(resolve));
const entry = (
  launchId: string,
  status: BackgroundTerminalEntry["status"] = "running",
): BackgroundTerminalEntry => ({
  launch_id: launchId,
  command: "pnpm dev",
  status,
  duration_ms: 1_000,
  url: null,
});

function harness(listed: () => BackgroundTerminalEntry[]) {
  const reads: number[] = [];
  const stops: string[] = [];
  let refuse: Error | null = null;
  const terminals = createBackgroundTerminals("chat", {
    async terminals() {
      reads.push(reads.length);
      return { terminals: listed() };
    },
    async stopTerminal(_id, launchId) {
      if (refuse) throw refuse;
      stops.push(launchId);
    },
  });
  return {
    terminals,
    reads,
    stops,
    refuseStops(error: Error) {
      refuse = error;
    },
    async wait(ms: number) {
      mock.timers.tick(ms);
      await settle();
    },
  };
}

test.beforeEach(() => mock.timers.enable({ apis: ["setTimeout"] }));
test.afterEach(() => mock.timers.reset());

test("the list is read only while the card is open, and once when nothing can change", async () => {
  const { terminals, reads, wait } = harness(() => []);
  terminals.watch(false, true);
  await wait(TERMINAL_POLL_MS * 3);
  assert.equal(
    reads.length,
    0,
    "a closed card reads nothing, even during a run",
  );
  terminals.watch(true, false);
  await settle();
  assert.equal(reads.length, 1);
  assert.deepEqual(terminals.getSnapshot().terminals, []);
  await wait(TERMINAL_POLL_MS * 3);
  assert.equal(reads.length, 1, "no run and nothing running: no polling");
});

test("polling continues while a command runs and stops once none does and no run is active", async () => {
  let listed = [entry("vite")];
  const { terminals, reads, wait } = harness(() => listed);
  terminals.watch(true, false);
  await settle();
  await wait(TERMINAL_POLL_MS);
  await wait(TERMINAL_POLL_MS);
  assert.equal(reads.length, 3);
  listed = [entry("vite", "completed")];
  await wait(TERMINAL_POLL_MS);
  assert.deepEqual(
    terminals.getSnapshot().terminals,
    [],
    "a finished command leaves",
  );
  await wait(TERMINAL_POLL_MS * 3);
  assert.equal(reads.length, 4);
});

test("an active run keeps polling, and its end reads once more before stopping", async () => {
  let listed: BackgroundTerminalEntry[] = [];
  const { terminals, reads, wait } = harness(() => listed);
  terminals.watch(true, true);
  await settle();
  await wait(TERMINAL_POLL_MS);
  await wait(TERMINAL_POLL_MS);
  assert.equal(reads.length, 3, "nothing runs yet, but the run may start one");
  listed = [entry("server", "running")];
  terminals.watch(true, false);
  await settle();
  assert.equal(reads.length, 4, "the run's end is read at once");
  assert.equal(terminals.getSnapshot().terminals?.[0].launchId, "server");
  terminals.watch(false, false);
  await wait(TERMINAL_POLL_MS * 3);
  assert.equal(reads.length, 4, "closing the card stops polling");
  assert.equal(terminals.getSnapshot().terminals, null);
});

test("a failed read after the run keeps the last list and is retried while the card is open", async () => {
  let failing = false;
  const { terminals, reads, wait } = harness(() => {
    if (failing) throw new Error("offline");
    return [entry("server")];
  });
  terminals.watch(true, false);
  await settle();
  failing = true;
  await wait(TERMINAL_POLL_MS);
  await wait(TERMINAL_POLL_MS);
  assert.equal(reads.length, 3);
  assert.equal(terminals.getSnapshot().terminals?.[0].launchId, "server");
  failing = false;
  await wait(TERMINAL_POLL_MS);
  assert.equal(reads.length, 4);
  assert.equal(terminals.getSnapshot().terminals?.[0].launchId, "server");
});

test("Stop removes the row once the harness confirms, and a refusal keeps it", async () => {
  let listed = [entry("vite"), entry("api")];
  const { terminals, stops, refuseStops } = harness(() => listed);
  terminals.watch(true, false);
  await settle();
  const stopping = terminals.stop("vite");
  assert.deepEqual(terminals.getSnapshot().stopping, ["vite"]);
  listed = [entry("vite", "terminated"), entry("api")];
  await stopping;
  assert.deepEqual(stops, ["vite"]);
  assert.deepEqual(terminals.getSnapshot().stopping, []);
  assert.deepEqual(
    terminals.getSnapshot().terminals?.map((row) => row.launchId),
    ["api"],
  );
  refuseStops(new Error("This command has already ended."));
  await assert.rejects(terminals.stop("api"), /already ended/);
  await settle();
  assert.deepEqual(terminals.getSnapshot().stopping, []);
  assert.deepEqual(
    terminals.getSnapshot().terminals?.map((row) => row.launchId),
    ["api"],
    "a refused Stop changes nothing until the harness says otherwise",
  );
});

test("only running commands are listed, by their first line, started on this clock, with the subagent that started each", () => {
  const rows = toBackgroundTerminals(
    [
      {
        ...entry("a"),
        command: "\n  cd web && pnpm dev  \nsecond",
        duration_ms: 4_000,
        url: "http://localhost:5173/",
      },
      {
        ...entry("b"),
        duration_ms: null,
        agent: { kind: "child", handle: "agent-7f", attempt: 2 },
      },
      entry("c", "failed"),
    ],
    10_000,
  );
  assert.deepEqual(rows, [
    {
      launchId: "a",
      command: "cd web && pnpm dev",
      startedAt: 6_000,
      url: "http://localhost:5173/",
      owner: null,
    },
    {
      launchId: "b",
      command: "pnpm dev",
      startedAt: null,
      url: null,
      owner: "agent-7f",
    },
  ]);
});
