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
  taskAck,
  transcribePrompt,
  stashAgentTurn,
  summarizesReply,
  summaryInput,
  takeAgentRun,
  takeAgentTurn,
  settleAgentTurn,
  plainTranscript,
  withHeardTurns,
  voiceHistory,
  withAgentNote,
  withLastUserText,
  noteRedirectedTask,
  takeRedirectedTask,
  withRedirectedTask,
  withoutNotes,
} from "../src/features/chat/voice/voice-agent.ts";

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

test("a correction carries the request it cut when the history lost it", () => {
  const lost = [{ role: "user", content: "Use Python instead" }];
  assert.equal(lastUserText(withRedirectedTask(lost, "Write a sort function")), "Write a sort function\n\nUse Python instead");
  const kept = [{ role: "user", content: "Write a  sort function" }, ...lost];
  assert.deepEqual(withRedirectedTask(kept, "Write a sort function"), kept);
  assert.deepEqual(withRedirectedTask(lost, null), lost);
  noteRedirectedTask("x");
  assert.equal(takeRedirectedTask(), "x");
  assert.equal(takeRedirectedTask(), null);
});

test("notes ahead of the words are not taken for words", () => {
  assert.equal(withoutNotes('[Aloud, your reply was given as "Done."]\nThanks'), "Thanks");
  assert.equal(withoutNotes('[Aloud, x.]\n[I cut in before hearing any of your reply.]\nfix it'), "fix it");
  assert.equal(withoutNotes("[1, 2] sort this"), "[1, 2] sort this");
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
  assert.match(adapter, /if \(voiceHop === undefined\) \{\s*try \{\s*voiceHop = await decideVoiceTurn\(requestPayload, runSignal, \(said\) => noteWritingClips\(rawMessages, said\)\);\s*if \(voiceHop\) noteHeardClips\(/);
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
