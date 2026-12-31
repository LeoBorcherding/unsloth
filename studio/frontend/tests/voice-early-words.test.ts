// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createEarlyWords } from "../src/features/chat/voice/early-words.ts";
import {
  heardWordsOf,
  noteHeardClips,
  noteWritingClips,
  shownWordsOf,
  withHeardWords,
} from "../src/features/chat/voice/heard-words.ts";
import * as heardTurn from "../src/features/chat/voice/heard-turn.ts";
import { HEARD_TURN_TEXT } from "../src/features/chat/voice/heard-turn.ts";
import { createTurnAudio } from "../src/features/chat/voice/turn-audio.ts";
import * as voiceAgent from "../src/features/chat/voice/voice-agent.ts";
import * as turnRules from "../src/features/chat/voice/voice-turn-rules.ts";
import * as earlyWords from "../src/features/chat/voice/early-words.ts";
import * as clipSpeech from "../src/features/chat/voice/clip-speech.ts";
import { partialTranscript } from "../src/features/chat/voice/voice-agent.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Job = {
  audio: string;
  signal: AbortSignal;
  text: (t: string) => void;
  done: (t: string) => void;
  fail: (e: Error) => void;
};

function writer() {
  const jobs: Job[] = [];
  const early = createEarlyWords(
    (audio, signal, text) =>
      new Promise((done, fail) => {
        signal.addEventListener("abort", () => fail(new Error("dropped")));
        jobs.push({ audio, signal, text, done, fail });
      }),
  );
  return { jobs, early };
}

test("the sent turn picks up the work started at the pause", async () => {
  const { jobs, early } = writer();
  early.start("a");
  jobs[0].text("Hello");
  const shown: string[] = [];
  const words = early.words("a", undefined, (t) => shown.push(t));
  jobs[0].text("Hello there");
  jobs[0].done("Hello there.");
  assert.equal(await words, "Hello there.");
  assert.deepEqual(shown, ["Hello", "Hello there"]);
  assert.equal(jobs.length, 1);
});

test("talking on drops the early work, and the longer clip is written down afresh", async () => {
  const { jobs, early } = writer();
  early.start("a")();
  assert.equal(jobs[0].signal.aborted, true);
  const words = early.words("ab");
  jobs[1].done("the lot");
  assert.equal(await words, "the lot");
});

test("early work that failed is tried once more for the sent turn", async () => {
  const { jobs, early } = writer();
  early.start("a");
  const words = early.words("a");
  jobs[0].fail(new Error("busy"));
  await new Promise((r) => setTimeout(r));
  jobs[1].done("words");
  assert.equal(await words, "words");
  const again = early.words("b");
  jobs[2].fail(new Error("gone"));
  await assert.rejects(again, /gone/);
});

test("a cut run stops waiting but leaves the words for the run after it", async () => {
  const { jobs, early } = writer();
  const run = new AbortController();
  const first = early.words("a", run.signal);
  run.abort(new Error("cut"));
  await assert.rejects(first, /cut/);
  const next = early.words("a");
  jobs[0].done("words");
  assert.equal(await next, "words");
  assert.equal(jobs.length, 1);
});

test("the clip heard at a pause is exactly the one the turn sends", () => {
  const part = (n: number) => Float32Array.from({ length: 4096 }, (_, i) => Math.sin((i * n) / 50) / 2);
  const turn = createTurnAudio();
  const alone = turn.preview(part(1), 48000);
  turn.add(part(1), 48000);
  assert.equal(turn.preview(part(2), 48000).length > alone.length, true);
  const both = turn.preview(part(2), 48000);
  turn.add(part(2), 48000);
  assert.equal(turn.take(), both);
  turn.add(part(1), 48000);
  assert.equal(turn.take(), alone);
  turn.add(part(1), 48000);
  turn.park();
  const parked = turn.preview(part(2), 48000);
  turn.add(part(2), 48000);
  assert.equal(turn.take(), parked);
});

test("words show as they are written down, but only the finished ones are kept", () => {
  const message = (id: string) => ({ id, role: "user", content: [{ type: "text", text: HEARD_TURN_TEXT }] });
  const turns = [message("w1"), message("w2")];
  noteWritingClips(turns, ["", "Fix the"]);
  assert.equal(shownWordsOf("w1"), null);
  assert.equal(shownWordsOf("w2"), "Fix the");
  assert.equal(heardWordsOf("w2"), null);
  assert.equal(withHeardWords(turns[1]), turns[1]);
  noteHeardClips(turns, ["Hello.", "Fix the login bug."]);
  noteWritingClips(turns, null);
  assert.equal(shownWordsOf("w1"), "Hello.");
  assert.equal(shownWordsOf("w2"), "Fix the login bug.");
  noteWritingClips([message("w3")], ["Half"]);
  noteWritingClips([message("w3")], null);
  assert.equal(shownWordsOf("w3"), null);
});

test("a report of the words is held back until it is whole", () => {
  for (const text of ["The", "The us", "The user", 'The user said, "Hi']) assert.equal(partialTranscript(text), "", text);
  for (const text of ["Then", "The login page", "Fix the user"]) assert.equal(partialTranscript(text), text, text);
});

test("only a voice agent clip that passed the speech check is heard ahead", () => {
  const src = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.match(src, /if \(v\?\.kept === false \|\| dropped\) return "";\s+if \(hears\) \{\s+if \(ports\.settings\(\)\.voiceAgent === true\) dropAhead = hearAhead\(turnAudio\.preview\(merged, sampleRate\)\)/);
  assert.match(src, /if \(!analysis\.kept\) dropAhead\?\.\(\)/);
});

function client(serving: () => boolean) {
  const sent: { audio_base64?: string; stream?: boolean }[] = [];
  const mod = loadWithStubs<typeof import("../src/features/chat/voice/voice-agent-client.ts")>(
    new URL("../src/features/chat/voice/voice-agent-client.ts", import.meta.url),
    {
      "@/features/hub": { getHfToken: () => null, hfApiToken: () => null },
      "../external-providers": { isExternalModelId: () => false },
      "../stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ params: { checkpoint: "qwen" } }) } },
      "@/features/settings": {
        useVoiceSettingsStore: { getState: () => ({ voiceAgent: true, voiceAgentModel: "omni", dictationLanguage: "auto" }) },
      },
      "../utils/wav-chunks": { silentWavBase64: () => "" },
      "../api/chat-api": {
        completeChat: () => Promise.reject(new Error("not used")),
        getInferenceStatus: () => Promise.resolve({ serving: serving() ? ["omni"] : [] }),
        loadModel: () => Promise.reject(new Error("not used")),
        async *streamChatCompletions(payload: { audio_base64?: string; stream?: boolean }) {
          sent.push(payload);
          for (const content of ["Fix ", "the ", "bug."]) yield { choices: [{ delta: { content } }] };
        },
      },
      "./early-words": earlyWords,
      "./clip-speech": clipSpeech,
      "./heard-turn": heardTurn,
      "./voice-agent": voiceAgent,
      "./voice-turn-rules": turnRules,
      "./voice-models": { voiceIdServes: (a: string, b: string) => a === b },
      "./voice-trace": { voiceTrace: () => {} },
    },
  );
  return { mod, sent };
}

test("a clip heard ahead is asked for once, streams into its own turn, and is not sent without the speech model", async () => {
  let up = true;
  const { mod, sent } = client(() => up);
  voiceAgent.setVoiceAgentReady(false);
  assert.equal(mod.hearAhead("clip"), null);
  voiceAgent.setVoiceAgentReady(true);
  mod.hearAhead("clip");
  voiceAgent.stashAgentTurn("clip", HEARD_TURN_TEXT);
  const seen: string[][] = [];
  const hop = await mod.decideVoiceTurn(
    { messages: [{ role: "user", content: HEARD_TURN_TEXT }] } as never,
    undefined,
    (said) => seen.push(said),
  );
  assert.deepEqual(hop?.said, ["Fix the bug."]);
  assert.equal(hop?.decision.kind, "task");
  assert.deepEqual(seen.at(-1), ["Fix the bug."]);
  assert.equal(sent.length, 1);
  assert.deepEqual([sent[0].audio_base64, sent[0].stream], ["clip", true]);
  up = false;
  mod.hearAhead("later clip");
  await new Promise((r) => setTimeout(r));
  assert.equal(sent.length, 1);
});

test("a clip with no speech in it is never sent to be written down", async () => {
  const { mod, sent } = client(() => true);
  voiceAgent.setVoiceAgentReady(true);
  const silent = btoa(String.fromCharCode(...new Uint8Array(44 + 16000 * 2)));
  voiceAgent.stashAgentTurn(silent, HEARD_TURN_TEXT);
  const hop = await mod.decideVoiceTurn({ messages: [{ role: "user", content: HEARD_TURN_TEXT }] } as never, undefined);
  assert.equal(sent.length, 0);
  assert.equal(hop?.decision.kind, "say");
  assert.equal(hop?.words, "");
});
