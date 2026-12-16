// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Dictation waits up to 2 s for a retired whisper.cpp pick to settle before recording, then up
// to 15 s before sending a segment; these pin the wait itself, not its source text.

import assert from "node:assert/strict";
import test, { mock } from "node:test";

import { settlesWithin } from "../src/features/chat/adapters/settles-within.ts";

const deferred = () => {
  let resolve: () => void = () => {};
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
};

test("a settle that lands inside the wait reports true", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const settle = deferred();
    const outcome = settlesWithin(settle.promise, 2_000);
    mock.timers.tick(1_999);
    settle.resolve();
    assert.equal(await outcome, true);
  } finally {
    mock.timers.reset();
  }
});

test("a settle slower than the wait reports false and does not hang", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const settle = deferred();
    const outcome = settlesWithin(settle.promise, 2_000);
    mock.timers.tick(2_000);
    assert.equal(await outcome, false);
  } finally {
    mock.timers.reset();
  }
});

test("a settle that never lands still frees the send gate after its bound", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    let released = false;
    const gate = settlesWithin(new Promise(() => {}), 15_000).then(() => {
      released = true;
    });
    mock.timers.tick(14_999);
    await Promise.resolve();
    assert.equal(released, false);
    mock.timers.tick(1);
    await gate;
    assert.equal(released, true);
  } finally {
    mock.timers.reset();
  }
});
