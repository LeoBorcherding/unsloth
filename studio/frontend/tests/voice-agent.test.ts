// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

import {
  AGENT_NOTE,
  agentRun,
  fallbackSummary,
  lastUserText,
  noteAgentRun,
  parseFrontEnd,
  parseInterject,
  stashAgentTurn,
  summarizesReply,
  summaryInput,
  takeAgentRun,
  takeAgentTurn,
  voiceHistory,
  withAgentNote,
  withLastUserText,
} from "../src/features/chat/voice/voice-agent.ts";

test("the front end's marker picks between answering and handing off", () => {
  assert.deepEqual(parseFrontEnd("TASK: add a unit test for parse_args", "uh add a test"), {
    kind: "task",
    text: "add a unit test for parse_args",
  });
  assert.deepEqual(parseFrontEnd("SAY: Hi! What are we building today?", "hey there"), {
    kind: "say",
    text: "Hi! What are we building today?",
  });
  assert.deepEqual(parseFrontEnd("**task:** run the tests", "x"), { kind: "task", text: "run the tests" });
  assert.deepEqual(parseFrontEnd("Sure.\nSAY - Doing well, thanks.", "x"), { kind: "say", text: "Doing well, thanks." });
});

test("an unmarked or empty answer hands the user's words to the agent", () => {
  assert.deepEqual(parseFrontEnd("I think you want the tests run.", " run the tests "), {
    kind: "task",
    text: "run the tests",
  });
  assert.deepEqual(parseFrontEnd("SAY:", "fix the build"), { kind: "task", text: "fix the build" });
  assert.deepEqual(parseFrontEnd("", "fix the build"), { kind: "task", text: "fix the build" });
});

test("a barge-in queues by default and stops only on a clear stop", () => {
  assert.deepEqual(parseInterject("STOP", "stop"), { kind: "stop" });
  assert.deepEqual(parseInterject("QUEUE: also update the README", "and the readme"), {
    kind: "queue",
    text: "also update the README",
  });
  assert.deepEqual(parseInterject("SAY: It's running the tests now.", "how's it going"), {
    kind: "say",
    text: "It's running the tests now.",
  });
  // Model failed or mumbled: words decide, and anything but a stop is kept for later.
  assert.deepEqual(parseInterject("", "Stop, that's the wrong file"), { kind: "stop" });
  assert.deepEqual(parseInterject("", "never mind"), { kind: "stop" });
  assert.deepEqual(parseInterject("hmm", "also add logging"), { kind: "queue", text: "also add logging" });
  assert.deepEqual(parseInterject("", "don't stop, keep going"), { kind: "queue", text: "don't stop, keep going" });
});

test("the summary prompt carries the task and the reply, not its code", () => {
  const input = summaryInput("fix the parser", "Fixed it.\n```py\nprint('x')\n```\nAll 12 tests pass.");
  assert.match(input, /^Task: fix the parser/);
  assert.match(input, /\[code\]/);
  assert.doesNotMatch(input, /print\('x'\)/);
  assert.ok(summaryInput("t", "a".repeat(9000)).length < 4200);
});

test("the fallback summary is the reply's opening without code", () => {
  assert.equal(fallbackSummary("Done. I changed two files. Then more."), "Done. I changed two files.");
  assert.equal(fallbackSummary("```sh\nls\n```"), "Done. The answer is in the chat.");
  assert.ok(fallbackSummary("word ".repeat(200)).length <= 240);
});

test("the agent gets the task line in place of the transcript, with the relay note", () => {
  const messages = [
    { role: "system", content: "Be helpful." },
    { role: "user", content: "uh can you like fix the build" },
  ];
  const out = withAgentNote(withLastUserText(messages, "Fix the failing build."));
  assert.equal(lastUserText(out), "Fix the failing build.");
  assert.equal(out[0].content, `Be helpful.\n\n${AGENT_NOTE}`);
  assert.equal(messages[1].content, "uh can you like fix the build", "input is not mutated");

  const parts = [{ role: "user", content: [{ type: "text", text: "old" }, { type: "image_url", url: "x" }] }];
  const swapped = withLastUserText(parts, "new");
  assert.deepEqual(swapped[0].content, [{ type: "text", text: "new" }, { type: "image_url", url: "x" }]);
  assert.equal(withAgentNote(parts)[0].role, "system");
});

test("the speech model sees recent text turns only", () => {
  const history = voiceHistory([
    { role: "system", content: "s" },
    { role: "user", content: "a" },
    { role: "assistant", content: null },
    { role: "tool", content: "tool output" },
    { role: "assistant", content: "b".repeat(2000) },
  ]);
  assert.deepEqual(history.map((m) => m.role), ["user", "assistant"]);
  assert.ok(history[1].content.length < 700);
});

test("turn audio is handed over once, to the turn it was taken with", () => {
  stashAgentTurn("AUDIO", "fix  the build", 1000);
  assert.equal(takeAgentTurn("Something else", 1001), null);
  assert.equal(takeAgentTurn("fix the build", 1002), null, "taken already");

  stashAgentTurn("AUDIO", "fix the build", 1000);
  assert.equal(takeAgentTurn("earlier bit fix the build", 1500), "AUDIO");

  stashAgentTurn("AUDIO", "fix the build", 1000);
  assert.equal(takeAgentTurn("fix the build", 1000 + 61_000), null, "stale");

  stashAgentTurn(null, "fix the build", 1000);
  assert.equal(takeAgentTurn("fix the build", 1000), null);
});

test("only a handed-off turn is summarized, and its note is taken once", () => {
  noteAgentRun({ kind: "say", task: "hi" });
  assert.equal(summarizesReply(agentRun()), false);
  noteAgentRun({ kind: "task", task: "fix it" });
  assert.equal(summarizesReply(agentRun()), true);
  assert.deepEqual(takeAgentRun(), { kind: "task", task: "fix it" });
  assert.equal(takeAgentRun(), null);
  assert.equal(summarizesReply(null), false);
});

test("the mode is wired through the chat request, the loop, the player and the panel", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  // Once per run: a retried request must not ask the speech model again, its audio is already taken.
  assert.match(adapter, /if \(voiceHop === undefined\) voiceHop = await decideVoiceTurn\(requestPayload, runSignal\);/);
  assert.match(adapter, /if \(voiceShapesRun\(sideChat\) && useVoiceSettingsStore\.getState\(\)\.voiceAgent\)/);
  // The chat model is not told to talk like a voice assistant in this mode.
  assert.match(adapter, /return voiceShapesRun\(sideChat\) && !useVoiceSettingsStore\.getState\(\)\.voiceAgent;/);

  const loop = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.match(loop, /voiceHearsAudio\(rt, ports\.settings\(\)\.micTarget\) \|\| ports\.settings\(\)\.voiceAgent === true/);

  const engine = readSrc("features/chat/voice/voice-engine.tsx");
  assert.match(engine, /if \(agentOn\) stashAgentTurn\(agentAudio, say\);/);
  assert.match(engine, /!typed && voiceAgentOn\(\) && thread\.getState\(\)\.isRunning/);
  assert.match(engine, /&& !agentSummaryRef\.current\) heardCutRecorderRef\.current\(\)/);
  assert.match(engine, /!spokenRunRef\.current && !summarizesReply\(agentRun\(\)\)/);

  const player = readSrc("features/chat/hooks/use-tts-player.ts");
  assert.match(player, /const model = voiceAgent\s*\? voiceAgentModel/);

  const store = readSrc("features/settings/stores/voice-settings-store.ts");
  assert.match(store, /voiceAgent: false,/);
  assert.match(store, /voiceAgent: saved\?\.voiceAgent === true,/);
});
