// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  VOICE_DEFAULT_STT_MODEL,
  VOICE_DEFAULT_TTS_MODEL,
  VOICE_TTS_MODELS,
  cutAbortsSpeechRequest,
  isNpuVoice,
  migrateVoiceTtsModel,
  rememberVoiceSpeakers,
  servedVoiceTtsModel,
  voiceIdServes,
  voiceLoadNeedsCpu,
  voiceSpeakerFor,
  voiceTtsCanClone,
} from "../src/features/chat/voice/voice-models.ts";
import { AUDIO_CPP_STT_MODELS } from "../src/features/settings/stores/stt-model-catalog.ts";

const POCKET = "audio-cpp/audio.cpp-gguf/PocketTTS-GGUF";

test("voice mode defaults to audio.cpp on both sides", () => {
  assert.equal(VOICE_DEFAULT_TTS_MODEL, "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF");
  assert.equal(VOICE_TTS_MODELS[0], VOICE_DEFAULT_TTS_MODEL);
  assert.ok(AUDIO_CPP_STT_MODELS.has(VOICE_DEFAULT_STT_MODEL));
});

test("only voices that speak plain text are offered", () => {
  assert.ok(VOICE_TTS_MODELS.includes(POCKET));
  assert.ok(!VOICE_TTS_MODELS.includes("audio-cpp/audio.cpp-gguf/Chatterbox-GGUF"));
  assert.ok(!VOICE_TTS_MODELS.includes("audio-cpp/audio.cpp-gguf/RVC-GGUF"));
  assert.equal(new Set(VOICE_TTS_MODELS).size, VOICE_TTS_MODELS.length);
});

test("a saved Audio voice is offered only for a voice that can clone", () => {
  assert.equal(voiceTtsCanClone(VOICE_DEFAULT_TTS_MODEL), false);
  assert.equal(voiceTtsCanClone(POCKET), true);
});

test("an Orpheus pick from the old voice slot falls back to Kokoro", () => {
  assert.equal(migrateVoiceTtsModel("unsloth/orpheus-3b-0.1-ft-GGUF"), VOICE_DEFAULT_TTS_MODEL);
  assert.equal(migrateVoiceTtsModel(""), VOICE_DEFAULT_TTS_MODEL);
  assert.equal(migrateVoiceTtsModel(null), VOICE_DEFAULT_TTS_MODEL);
  assert.equal(migrateVoiceTtsModel("audio-cpp/audio.cpp-gguf/RVC-GGUF"), VOICE_DEFAULT_TTS_MODEL);
  assert.equal(migrateVoiceTtsModel(POCKET), POCKET);
});

test("voice mode keeps the NPU voice that speaks on its own, not the one that clones", () => {
  const custom = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2";
  const base = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2";
  assert.ok(isNpuVoice(custom));
  assert.equal(migrateVoiceTtsModel(custom), custom);
  assert.equal(voiceTtsCanClone(custom), false);
  assert.ok(!isNpuVoice(base));
  assert.equal(migrateVoiceTtsModel(base), VOICE_DEFAULT_TTS_MODEL);
  // Talking over it must free the NPU for the words that cut in.
  assert.equal(cutAbortsSpeechRequest(custom), true);
});

test("an NPU voice says no fillers: each would be spoken ahead of the reply", () => {
  const engine = readFileSync(
    new URL("../src/features/chat/voice/voice-engine.tsx", import.meta.url),
    "utf8",
  );
  assert.match(engine, /if \(!usingChatModelVoice\(\) && !usingNpuVoice\(\)\) await warmAsides\(texts\);/);
  assert.match(engine, /usingNpuVoice\(\) && !args\[1\]\?\.patient/);
  assert.match(engine, /voiceAgentOn\(\) \|\| usingNpuVoice\(\)\n\s*\? Promise\.resolve\(null\)/);
});

test("the serving list matches the voice by its whole id", () => {
  assert.ok(voiceIdServes(VOICE_DEFAULT_TTS_MODEL, VOICE_DEFAULT_TTS_MODEL));
  assert.ok(voiceIdServes(VOICE_DEFAULT_TTS_MODEL.toLowerCase(), VOICE_DEFAULT_TTS_MODEL));
  assert.ok(!voiceIdServes("other/Kokoro-82M-GGUF", VOICE_DEFAULT_TTS_MODEL));
  assert.ok(!voiceIdServes("unsloth/Qwen3-1.7B-GGUF", VOICE_DEFAULT_TTS_MODEL));
  assert.ok(!voiceIdServes("", VOICE_DEFAULT_TTS_MODEL));
});

test("a voice the GPU has no room for is loaded on the CPU instead", () => {
  assert.ok(
    voiceLoadNeedsCpu(
      new Error("No single GPU has enough free memory for this native audio model."),
    ),
  );
  assert.ok(voiceLoadNeedsCpu(new Error("Not enough memory to keep the voice loaded")));
  assert.ok(!voiceLoadNeedsCpu(new Error("Repository not found")));
  assert.ok(!voiceLoadNeedsCpu(undefined));
});

test("a voice already serving is adopted, not loaded twice", () => {
  const omni = "audio-cpp/audio.cpp-gguf/OmniVoice-GGUF";
  assert.equal(servedVoiceTtsModel(["unsloth/gemma-4-12b-it-GGUF", omni]), omni);
  assert.equal(servedVoiceTtsModel(["unsloth/gemma-4-12b-it-GGUF"]), null);
  assert.equal(servedVoiceTtsModel(["some/dir/OmniVoice-GGUF"]), null);
});

test("voice mode never offers a voice that needs a description it cannot send", () => {
  const maya = "audio-cpp/audio.cpp-gguf/Maya1-GGUF";
  assert.ok(!VOICE_TTS_MODELS.some((id) => id.toLowerCase() === maya.toLowerCase()));
  assert.equal(migrateVoiceTtsModel(maya), VOICE_DEFAULT_TTS_MODEL);
});

test("a built-in speaker reaches the synthesizer only if the loaded model lists it", () => {
  // An unfetched list keeps the saved pick, so a reload does not drop it before the panel opens.
  assert.equal(voiceSpeakerFor("org/Unfetched-GGUF", "af_heart"), "af_heart");
  rememberVoiceSpeakers("org/Kokoro-GGUF", ["af_heart", "am_adam"]);
  assert.equal(voiceSpeakerFor("org/kokoro-gguf", "am_adam"), "am_adam");
  assert.equal(voiceSpeakerFor("org/Kokoro-GGUF", "speaker_3"), "");
  assert.equal(voiceSpeakerFor("org/Kokoro-GGUF", ""), "");
});
