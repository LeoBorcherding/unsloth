// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { clipAroundPause } from "../src/features/chat/voice/clip-around-pause.ts";

const later = (ms: number) => new Promise((r) => setTimeout(r, ms));

function player() {
  const state = { live: true, paused: false, abort: new AbortController(), sent: 0 };
  const reply = {
    live: () => state.live,
    paused: () => state.paused,
    signal: () => state.abort.signal,
  };
  const request = () => {
    state.sent++;
    const { signal } = state.abort;
    return new Promise<string>((resolve, reject) => {
      const done = setTimeout(() => resolve(`clip ${state.sent}`), 60);
      signal.addEventListener("abort", () => {
        clearTimeout(done);
        reject(new DOMException("dropped", "AbortError"));
      });
    });
  };
  const drop = () => {
    const old = state.abort;
    state.abort = new AbortController();
    old.abort();
  };
  return { state, reply, request, drop };
}

test("a clip dropped for a pause is asked for again only once playback resumes", async () => {
  const { state, reply, request, drop } = player();
  const clip = clipAroundPause(reply, request);
  await later(10);
  state.paused = true;
  drop();
  await later(120);
  assert.equal(state.sent, 1);
  state.paused = false;
  assert.equal(await clip, "clip 2");
});

test("a reply cut while paused asks for nothing more", async () => {
  const { state, reply, request } = player();
  state.paused = true;
  const clip = clipAroundPause(reply, request);
  await later(60);
  state.live = false;
  assert.equal(await clip, null);
  assert.equal(state.sent, 0);
});

test("a real failure still surfaces", async () => {
  const { reply } = player();
  await assert.rejects(
    clipAroundPause(reply, () => Promise.reject(new Error("no NPU"))),
    /no NPU/,
  );
});
