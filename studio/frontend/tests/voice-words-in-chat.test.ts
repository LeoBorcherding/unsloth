// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { modelVisibleMessage, withHeardNotes } from "../src/features/chat/api/mcp-image.ts";
import { HEARD_TURN_TEXT } from "../src/features/chat/voice/heard-turn.ts";
import {
  noteHeardWords,
  noteSpokenLine,
  noteVoiceAside,
  spokenLineOf,
  subscribeHeardWords,
  withVoiceWords,
} from "../src/features/chat/voice/heard-words.ts";
import {
  BUSY_PROMPT,
  SAY_PROMPT,
  SUMMARY_PROMPT,
  registerAgentAck,
  speakAgentAck,
} from "../src/features/chat/voice/voice-agent.ts";
import { readSrc } from "./helpers/kit.ts";

const user = (id: string, text = HEARD_TURN_TEXT) => ({ id, role: "user", content: [{ type: "text", text }] });

test("a later turn sends the words heard, not the voice message marker", () => {
  const message = user("u1");
  assert.equal(modelVisibleMessage(message), message);
  noteHeardWords("u1", " rename the parser ");
  assert.equal((modelVisibleMessage(message).content[0] as { text: string }).text, "rename the parser");
  // Typed words are never touched, and the marker is never noted as words.
  const typed = user("u2", "typed");
  noteHeardWords("u2", "something else");
  assert.equal(modelVisibleMessage(typed), typed);
  noteHeardWords("u3", HEARD_TURN_TEXT);
  assert.deepEqual(modelVisibleMessage(user("u3")), user("u3"));
});

test("saving keeps the reply's own text and metadata beside the spoken line", () => {
  const reply = { id: "a1", content: [{ type: "text", text: "Full answer" }], metadata: { custom: { revision: 2 } } };
  assert.equal(withVoiceWords(reply), reply);
  let told = 0;
  const stop = subscribeHeardWords(() => told++);
  noteSpokenLine("a1", "I'm on it.");
  noteSpokenLine("a1", "I fixed it.");
  stop();
  assert.equal(told, 2);
  const saved = withVoiceWords(reply);
  assert.deepEqual(saved.metadata, { custom: { revision: 2, voiceSaid: "I fixed it." } });
  assert.deepEqual(saved.content, reply.content);
  assert.equal(withVoiceWords(saved), saved, "nothing left to save");
  assert.equal(spokenLineOf("reloaded", saved.metadata), "I fixed it.");
});

test("the voice speaks as the one doing the work", () => {
  for (const prompt of [BUSY_PROMPT, SAY_PROMPT]) assert.doesNotMatch(prompt, /\bagent\b/i);
  assert.match(SUMMARY_PROMPT, /Do not recite it/);
  const said: string[] = [];
  registerAgentAck((text) => said.push(text));
  speakAgentAck("Looking at it now.");
  registerAgentAck(null);
  speakAgentAck("late");
  assert.deepEqual(said, ["Looking at it now."]);
});

test("the thread draws both lines and saves them only between runs", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /<SpokenLine \/>\s*<PartsWithRoundTail>/);
  assert.match(thread, /marker \? \(\s*<HeardTurnText heard=\{heard\} \/>/);
  const engine = readSrc("features/chat/voice/voice-engine.tsx");
  assert.match(engine, /if \(saving \|\| thread\.getState\(\)\.isRunning\) return later\(500\);/);
});

test("the chat model is told what was said aloud, the same before and after it is saved", () => {
  const reply = { id: "a9", role: "assistant", content: [{ type: "text", text: "Full answer" }], metadata: { custom: {} } };
  const next = user("u9", "What did you mean?");
  assert.deepEqual(withHeardNotes([reply, next]), [reply, next]);
  noteVoiceAside("a9", reply.metadata, { heard: "How's it going?", said: "Nearly [there]." });
  noteSpokenLine("a9", "I fixed it.");
  const [, sent] = withHeardNotes([reply, next]);
  assert.deepEqual(sent.content, [
    {
      type: "text",
      text: '[Aloud, while you worked I said "How\'s it going?" and you answered "Nearly (there)."; your reply was given as "I fixed it.".]',
    },
    { type: "text", text: "What did you mean?" },
  ]);
  const saved = withVoiceWords(reply);
  assert.equal(withVoiceWords(saved), saved);
  assert.deepEqual(withHeardNotes([{ ...saved, id: "reloaded" }, next])[1].content, sent.content);
});
