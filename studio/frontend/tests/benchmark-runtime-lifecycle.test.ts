// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const ACTIVE_POLL_MS = 5_000;
const IDLE_POLL_MS = 30_000;

function stubDocument() {
  const target = new EventTarget();
  const doc = {
    hidden: false,
    addEventListener: target.addEventListener.bind(target),
    removeEventListener: target.removeEventListener.bind(target),
    dispatch: () => target.dispatchEvent(new Event("visibilitychange")),
  };
  (globalThis as { document?: unknown }).document = doc;
  return doc;
}

function harness(initial: Record<string, unknown>) {
  const state: Record<string, unknown> = {
    isRunning: false,
    phase: "idle",
    backendActive: false,
    lastSeq: null,
    applyBackendStatus: () => {},
    setConnected: () => {},
    appendLog: () => {},
    ...initial,
  };
  const listeners = new Set<(s: Record<string, unknown>) => void>();
  const streams: AbortSignal[] = [];
  let statusRequests = 0;
  let cleanup: (() => void) | undefined;
  const lifecycle = loadWithStubs<{ useBenchmarkRuntimeLifecycle: () => void }>(
    new URL(
      "../src/features/benchmark/hooks/use-benchmark-runtime-lifecycle.ts",
      import.meta.url,
    ),
    {
      react: {
        useEffect: (effect: () => (() => void) | undefined) => {
          cleanup = effect();
        },
      },
      "@/features/auth": { hasAuthToken: () => true },
      "../api/benchmark-api": {
        getBenchmarkStatus: async () => {
          statusRequests += 1;
          return { is_benchmark_active: false };
        },
        streamBenchmarkLogs: ({ signal }: { signal: AbortSignal }) => {
          streams.push(signal);
          return new Promise<void>((resolve) =>
            signal.addEventListener("abort", () => resolve()),
          );
        },
      },
      "../stores/benchmark-runtime-store": {
        useBenchmarkRuntimeStore: {
          getState: () => state,
          subscribe: (fn: (s: Record<string, unknown>) => void) => {
            listeners.add(fn);
            return () => listeners.delete(fn);
          },
        },
      },
    },
  );
  return {
    state,
    streams,
    statusRequests: () => statusRequests,
    set(patch: Record<string, unknown>) {
      Object.assign(state, patch);
      for (const fn of listeners) fn(state);
    },
    mount: () => lifecycle.useBenchmarkRuntimeLifecycle(),
    cleanup: () => cleanup?.(),
  };
}

const settle = () => new Promise<void>((resolve) => setImmediate(resolve));
const openStreams = (s: AbortSignal[]) => s.filter((x) => !x.aborted).length;

test("a finished run left on screen keeps no log stream open", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  stubDocument();
  const h = harness({ phase: "success", isRunning: false });
  try {
    h.mount();
    await settle();
    assert.equal(h.streams.length, 0);
  } finally {
    h.cleanup();
  }
});

test("the stream opens for a run and closes shortly after it ends", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  stubDocument();
  const h = harness({});
  try {
    h.mount();
    await settle();
    h.set({ isRunning: true, phase: "running" });
    await settle();
    assert.equal(openStreams(h.streams), 1);

    h.set({ isRunning: false, phase: "success" });
    await settle();
    assert.equal(openStreams(h.streams), 1, "the tail of the log still drains");
    t.mock.timers.tick(ACTIVE_POLL_MS);
    await settle();
    assert.equal(openStreams(h.streams), 0);
  } finally {
    h.cleanup();
  }
});

test("idle, status is polled slowly and not while hidden; a run polls fast", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  const doc = stubDocument();
  const h = harness({ phase: "error" });
  try {
    h.mount();
    await settle();
    assert.equal(h.statusRequests(), 1);
    t.mock.timers.tick(ACTIVE_POLL_MS);
    await settle();
    assert.equal(
      h.statusRequests(),
      1,
      "idle must not poll at the active cadence",
    );
    t.mock.timers.tick(IDLE_POLL_MS - ACTIVE_POLL_MS);
    await settle();
    assert.equal(h.statusRequests(), 2);

    doc.hidden = true;
    t.mock.timers.tick(IDLE_POLL_MS * 2);
    await settle();
    assert.equal(h.statusRequests(), 2, "a hidden idle tab skips its polls");
    doc.hidden = false;
    doc.dispatch();
    await settle();
    assert.equal(h.statusRequests(), 3, "returning to the tab polls at once");

    h.set({ isRunning: true, phase: "running" });
    t.mock.timers.tick(ACTIVE_POLL_MS);
    await settle();
    assert.equal(h.statusRequests(), 4);
  } finally {
    h.cleanup();
  }
});
