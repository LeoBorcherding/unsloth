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
  isChat,
  routeMessages,
  taskAck,
  transcribePrompt,
  wantsStop,
  stashAgentTurn,
  summarizesReply,
  summaryInput,
  takeAgentRun,
  takeAgentTurn,
  settleAgentTurn,
  overSpeech,
  plainTranscript,
  withHeardTurns,
  voiceHistory,
  withAgentNote,
  withLastUserText,
} from "../src/features/chat/voice/voice-agent.ts";

test("only a clear CHAT stays with the speech model", () => {
  assert.equal(isChat("CHAT"), true);
  assert.equal(isChat("**Chat.**"), true);
  for (const reply of ["WORK", "", "PARIS", "I think this is CHAT"]) assert.equal(isChat(reply), false, reply);
  assert.deepEqual(routeMessages("fix it").at(-1), { role: "user", content: "fix it" });
});

test("only the user's own stop words stop a run", () => {
  for (const words of ["Stop! Never mind.", "never mind", "okay, stop", "Can you cancel that?", "Stop, that's the wrong file"])
    assert.equal(wantsStop(words), true, words);
  for (const words of ["don't stop, keep going", "How are you doing?", "Now do the same for a list", "add a stop button", "How is it going?"])
    assert.equal(wantsStop(words), false, words);
});

test("the transcription prompt names the language only when one is set", () => {
  assert.equal(transcribePrompt("auto"), "Perform ASR.");
  assert.equal(transcribePrompt("en"), "Perform ASR in English.");
  assert.equal(transcribePrompt("not a tag"), "Perform ASR.");
});

test("the line said as work starts never claims a result", () => {
  for (const r of [0, 0.5, 0.999, 1]) assert.doesNotMatch(taskAck(() => r), /done|finished|fixed/i);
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

const MARK = "(voice message)";

test("turn audio goes only to the turn it was taken with, and stays until the words are written down", () => {
  stashAgentTurn("AUDIO", "fix  the build", 1000);
  assert.deepEqual(takeAgentTurn("Something else", 1001), []);
  assert.deepEqual(takeAgentTurn("fix the build", 1002), [], "dropped by the other turn");

  stashAgentTurn("AUDIO", "fix the build", 1000);
  assert.deepEqual(takeAgentTurn("earlier bit fix the build", 1500), ["AUDIO"]);
  settleAgentTurn(1);
  assert.deepEqual(takeAgentTurn("fix the build", 1500), []);

  stashAgentTurn("AUDIO", "fix the build", 1000);
  assert.deepEqual(takeAgentTurn("fix the build", 1000 + 61_000), [], "stale");

  // A run cut short before the words came out: the next one takes both clips.
  stashAgentTurn("ONE", MARK, 1000);
  assert.deepEqual(takeAgentTurn(MARK, 1001), ["ONE"]);
  stashAgentTurn("TWO", MARK, 1002);
  assert.deepEqual(takeAgentTurn(MARK, 1003), ["ONE", "TWO"]);
  settleAgentTurn(2);

  stashAgentTurn("OLD CHAT", MARK, 1000, 1);
  stashAgentTurn("NEW CHAT", MARK, 1001, 2);
  assert.deepEqual(takeAgentTurn(MARK, 1002), ["NEW CHAT"]);
  stashAgentTurn(null, MARK, 1003, 2);
  assert.deepEqual(takeAgentTurn(MARK, 1003), []);
});

test("every turn still holding the marker gets its own words", () => {
  const user = (content: string) => ({ role: "user", content });
  const chat = [user("typed"), { role: "assistant", content: MARK }, user(MARK), user(MARK)];
  assert.deepEqual(withHeardTurns(chat, ["first", "second"]).map((m) => m.content), ["typed", MARK, "first", "second"]);
  assert.deepEqual(withHeardTurns(chat, ["second"]).map((m) => m.content), ["typed", MARK, MARK, "second"]);
  assert.deepEqual(withHeardTurns([user(MARK)], ["a", "b"]).map((m) => m.content), ["a b"]);
  assert.deepEqual(withHeardTurns([user(`fix it ${MARK}`)], ["and push"]).map((m) => m.content), ["fix it and push"]);
  assert.deepEqual(withHeardTurns(chat, [""]), chat);
});

test("speech over the voice resumes it, quiets it or gets an answer", () => {
  for (const w of ["", "Mmm.", "okay", "Go on.", "Sorry, keep going"]) assert.equal(overSpeech(w, "It works."), "resume", w);
  assert.equal(overSpeech("yes", "Shall I push it?"), "answer");
  assert.equal(overSpeech("Stop.", "x"), "quiet");
  for (const w of ["Stop and fix the tests in utils first", "What about Linux?"]) assert.equal(overSpeech(w, "x"), "answer", w);
});

test("a transcript that reports the words is reduced to them", () => {
  assert.equal(plainTranscript('The audio says: "Fix the build."'), "Fix the build.");
  assert.equal(plainTranscript('The user said, "Mmm."'), "Mmm.");
  assert.equal(plainTranscript(" The user says hi "), " The user says hi ".trim());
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
  assert.match(adapter, /if \(voiceHop === undefined\) \{\s*voiceHop = await decideVoiceTurn\(requestPayload, runSignal\);\s*if \(voiceHop\) noteHeardClips\(/);
  assert.match(adapter, /if \(voiceShapesRun\(sideChat\) && useVoiceSettingsStore\.getState\(\)\.voiceAgent\)/);
  // The chat model is not told to talk like a voice assistant in this mode.
  assert.match(adapter, /return voiceShapesRun\(sideChat\) && !useVoiceSettingsStore\.getState\(\)\.voiceAgent;/);

  const loop = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.match(loop, /voiceHearsAudio\(rt, ports\.settings\(\)\.micTarget\) \|\| ports\.settings\(\)\.voiceAgent === true/);

  const engine = readSrc("features/chat/voice/voice-engine.tsx");
  assert.match(engine, /if \(agentOn\) stashAgentTurn\(agentAudio, say, /);
  // Every turn after the first is appended and run by hand, past sendNow.
  assert.match(engine, /if \(agentOn\) stashAgentTurn\(agentAudio, text, /);
  assert.match(engine, /!typed && voiceAgentOn\(\) && thread\.getState\(\)\.isRunning/);
  assert.match(engine, /&& !agentSummaryRef\.current\) heardCutRecorderRef\.current\(\)/);
  assert.match(engine, /!spokenRunRef\.current && !summarizesReply\(agentRun\(\)\)/);

  const player = readSrc("features/chat/hooks/use-tts-player.ts");
  assert.match(player, /const model = voiceAgent\s*\? voiceAgentModel/);

  const store = readSrc("features/settings/stores/voice-settings-store.ts");
  assert.match(store, /voiceAgent: false,/);
  assert.match(store, /voiceAgent: saved\?\.voiceAgent === true,/);
});
