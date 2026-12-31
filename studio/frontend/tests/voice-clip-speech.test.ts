// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { inventedTranscript, MIN_SPEECH_MS, speechMs } from "../src/features/chat/voice/clip-speech.ts";

function wav(seconds: number, amp: (i: number) => number): string {
  const n = Math.round(seconds * 16000);
  const bytes = new Uint8Array(44 + n * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < n; i++) view.setInt16(44 + i * 2, Math.round(amp(i)), true);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin);
}

test("a silent or hissing clip has no speech in it", () => {
  assert.equal(speechMs(wav(1, () => 0)), 0);
  assert.ok(speechMs(wav(1, (i) => 60 * Math.sin(i))) < MIN_SPEECH_MS);
});

test("half a second of voice counts as speech", () => {
  const ms = speechMs(wav(1, (i) => (i < 8000 ? 3000 * Math.sin(i / 7) : 0)));
  assert.ok(ms >= 480 && ms <= 520, String(ms));
});

test("the speech model's made-up lines are not taken as the user's words", () => {
  for (const line of [
    "Please transcribe this audio.",
    "Of course! Please share the audio, and I'll do my best to transcribe it for you.",
    "Hello! I'd be happy to transcribe that for you. Could you please provide the audio file?",
  ]) assert.ok(inventedTranscript(line), line);
});

test("real requests, even about transcribing, are kept", () => {
  for (const line of [
    "Can you transcribe this for me?",
    "Write me a Python function that reverses a string.",
    "Tell me a joke.",
    "Add a test for the audio file loader.",
  ]) assert.equal(inventedTranscript(line), false, line);
});

test("an answer with more words than the clip could hold is not the user's words", () => {
  const egypt = "Here's a fun fact about Egypt: The Great Pyramid of Giza is the oldest and largest of the seven Great Pyramids, and it was built around 2560 BCE using over 2.3 million limestone blocks.";
  assert.ok(inventedTranscript(egypt, 2000));
  assert.ok(inventedTranscript("The audio contains no speech, just a brief, soft rustling sound.", 1877));
  assert.equal(inventedTranscript("Tell me something about Egypt.", 2000), false);
  assert.equal(inventedTranscript("Can you write me a Python function that reverses a string, and add a test for it?", 4500), false);
});
