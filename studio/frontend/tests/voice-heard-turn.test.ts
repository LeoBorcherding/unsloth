// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as heardTurn from "../src/features/chat/voice/heard-turn.ts";
import * as voiceAgent from "../src/features/chat/voice/voice-agent.ts";

import {
  HEARD_TURN_TEXT,
  heardTurnUnfinished,
  isHeardTurn,
  joinHeard,
} from "../src/features/chat/voice/heard-turn.ts";
import {
  heardWords,
  parseFrontEnd,
  parseInterject,
  stashAgentTurn,
  takeAgentTurn,
} from "../src/features/chat/voice/voice-agent.ts";
import { chatModelHearsItself, voiceNeedsTranscriber } from "../src/features/chat/voice/voice-models.ts";

const OMNI = "LiquidAI/LFM3-Omni-2B";
const state = (model: { hasAudioInput?: boolean; speaks?: boolean }, voice = "chat-model-voice", modelLoading = false) => ({
  models: [{ id: OMNI, ...model }],
  params: { checkpoint: OMNI },
  selectedVoiceModelId: voice,
  modelLoading,
});

test("only a chat model that hears and speaks, with its own voice picked, skips the transcriber", () => {
  assert.equal(chatModelHearsItself(state({ hasAudioInput: true, speaks: true })), true);
  // LFM3 GGUF hears through llama.cpp but cannot speak: the transcript path stays.
  assert.equal(chatModelHearsItself(state({ hasAudioInput: true, speaks: false })), false);
  assert.equal(chatModelHearsItself(state({ hasAudioInput: false, speaks: true })), false);
  assert.equal(chatModelHearsItself(state({ hasAudioInput: true, speaks: true }, "unsloth/Kokoro-82M-GGUF")), false);
  assert.equal(chatModelHearsItself(state({ hasAudioInput: true, speaks: true }, "chat-model-voice", true)), false);

  assert.equal(voiceNeedsTranscriber(state({ hasAudioInput: true, speaks: true }), false), false);
  assert.equal(voiceNeedsTranscriber(state({}), false), true);
  // Voice agent mode: the speech model hears the clip, whatever the chat model is.
  assert.equal(voiceNeedsTranscriber(state({}), true), false);
});

test("heard turns fold into one marker, and only Smart-Turn's audio verdict holds one", () => {
  assert.ok(isHeardTurn(HEARD_TURN_TEXT));
  assert.ok(isHeardTurn(`${HEARD_TURN_TEXT} ${HEARD_TURN_TEXT}`));
  assert.ok(!isHeardTurn("hello (voice message)"));
  assert.ok(!isHeardTurn(""));
  assert.equal(joinHeard([HEARD_TURN_TEXT, "", HEARD_TURN_TEXT]), HEARD_TURN_TEXT);
  assert.equal(joinHeard(["typed words", HEARD_TURN_TEXT]), null);
  assert.equal(joinHeard([]), null);

  const ask = (soundedFinished: boolean, smartTurnOpen: boolean, turnEnding = "smartTurn" as const) =>
    heardTurnUnfinished({ turnEnding, soundedFinished, smartTurnOpen });
  assert.equal(ask(false, true), true, "Smart-Turn heard the speaker mid-sentence");
  assert.equal(ask(false, false), false, "no verdict: silence ends the turn");
  assert.equal(ask(true, true), false);
  assert.equal(heardTurnUnfinished({ turnEnding: "wait", soundedFinished: false, smartTurnOpen: true }), false);
});

test("with no transcript the agent's speech model supplies the words", () => {
  assert.equal(heardWords("HEARD: fix the build\nTASK: Fix the failing build.", HEARD_TURN_TEXT), "fix the build");
  assert.equal(heardWords("**Heard:** run the tests", HEARD_TURN_TEXT), "run the tests");
  assert.equal(heardWords("HEARD: ignored", "typed words"), "typed words");
  assert.deepEqual(parseFrontEnd("HEARD: fix the build\nTASK: Fix the failing build.", HEARD_TURN_TEXT), {
    kind: "task",
    text: "Fix the failing build.",
  });
  assert.deepEqual(parseFrontEnd("HEARD: fix the build", HEARD_TURN_TEXT), { kind: "task", text: "fix the build" });
  assert.deepEqual(parseInterject("HEARD: stop, wrong file", HEARD_TURN_TEXT), { kind: "stop" });
  assert.deepEqual(parseInterject("HEARD: also add logging", HEARD_TURN_TEXT), {
    kind: "queue",
    text: "also add logging",
  });
  // Nothing heard and no marker: say so instead of queuing the marker as an instruction.
  assert.equal(parseInterject("", HEARD_TURN_TEXT).kind, "say");

  stashAgentTurn("AUDIO", HEARD_TURN_TEXT, 1000);
  assert.equal(takeAgentTurn(HEARD_TURN_TEXT, 1001), "AUDIO");
});

test("a heard turn keeps its clip with tools on, and the judges sit it out", () => {
  const engine = readSrc("features/chat/voice/voice-engine.tsx");
  assert.match(engine, /const hearsItself = chatModelHearsItself\(rt\);/);
  assert.match(engine, /!agentOn &&\s*\(hearsItself \|\|\s*\(!visual &&\s*!toolsOn &&/);
  assert.match(engine, /const fillerVerdict = usingChatModelVoice\(\) \|\| heardOnly/);
  assert.match(engine, /if \(!typed && !heardOnly && thread\.getState\(\)\.isRunning && \(latestAssistantIsReasoning/);
  assert.match(engine, /voiceNeedsTranscriber\(s, voiceAgentPicked\) \? s\.sttSlotDownload : null/);
  // The agent's speech model hears a barge-in too.
  assert.match(engine, /const audio = takeVoiceTurnAudio\(\);[\s\S]*agentInterject\(run\?\.task \?\? lastUserPrompt\(\), text, currentReplyText\(\), undefined, audio\)/);

  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /const toolLoopOn =\s*!spokenToItself &&\s*studioToolsOn\(/);
  assert.match(adapter, /requestPayload = await heardTurnAsText\(requestPayload, runSignal\);/);

  const loop = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.match(loop, /if \(hears\) return HEARD_TURN_TEXT;/);
  assert.match(loop, /if \(!heardOnly\) requestVoiceEarlyInterject\(transcript\);/);
  assert.match(loop, /!sttSkipped && ports\.runtime\(\)\.sttSlotDownload === null\s*\? loadOncePerSession/);
});

test("a model that hears the turn leaves the transcriber and the decision model out", () => {
  const panel = readSrc("components/assistant-ui/voice-panel.tsx");
  assert.match(panel, /const hearer = voiceAgent \? voiceAgentModel : hearsItself \? chatModelId : null;/);
  assert.match(panel, /transcribe: notNeeded \|\| \{/);
  assert.match(panel, /decide: notNeeded \|\| \{/);
  assert.match(panel, /shown: canThink && !voiceAgent,/);
  const loop = readSrc("features/chat/adapters/studio-voice-loop-adapter.ts");
  assert.match(loop, /const turnWarm = sttSkipped\s*\? Promise\.resolve\(\)\s*: loadOncePerSession\("turn"/);
  assert.match(panel, /const downloadOnStart = !hearer && /);
  assert.match(panel, /\{stack\.toolsNote && \(/);
  const a = readSrc("components/assistant-ui/voice-picker-a.tsx");
  assert.match(a, /\{stack\.toolsNote \? \(/);
  assert.match(a, /if \(row\.unused\) return null;/);
  const en = readSrc("i18n/locales/en.ts");
  assert.match(en, /transcribeNotNeeded: "Not needed: \{model\} hears you"/);
});

test("an image beside a heard clip goes out with the chat model's own transcript, not the clip", async () => {
  const asked: Record<string, unknown>[] = [];
  const mod = loadWithStubs<typeof import("../src/features/chat/voice/heard-transcript.ts")>(
    new URL("../src/features/chat/voice/heard-transcript.ts", import.meta.url),
    {
      "../api/chat-api": {
        completeChat: (payload: Record<string, unknown>) => {
          asked.push(payload);
          return Promise.resolve(" what is in this picture ");
        },
      },
      "./heard-turn": heardTurn,
      "./voice-agent": voiceAgent,
    },
  );
  const turn = {
    model: OMNI,
    messages: [{ role: "user" as const, content: [{ type: "text" as const, text: HEARD_TURN_TEXT }] }],
    audio_base64: "CLIP",
    image_base64: "IMG",
  };
  const out = await mod.heardTurnAsText(turn as never, undefined);
  assert.equal(asked.length, 1);
  assert.equal(asked[0].model, OMNI);
  assert.equal(asked[0].audio_base64, "CLIP");
  assert.equal(out.audio_base64, undefined);
  assert.equal(out.image_base64, "IMG");
  assert.equal(voiceAgent.lastUserText(out.messages as never), "what is in this picture");

  // A clip alone stays a clip: the model answers it aloud.
  const plain = { ...turn, image_base64: undefined };
  assert.equal(await mod.heardTurnAsText(plain as never, undefined), plain);
  assert.equal(asked.length, 1);
});
