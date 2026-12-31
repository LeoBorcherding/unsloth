// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as npuSpeech from "../src/features/audio/npu-speech.ts";
import * as voiceModels from "../src/features/chat/voice/voice-models.ts";

test("the chat model's voice is checked on the selected model, kept slot or primary", async () => {
  const asked: (string | undefined)[] = [];
  let checkpoint = "LiquidAI/LFM3-Audio-2B";
  const slot = loadWithStubs<typeof import("../src/features/chat/voice/voice-slot.ts")>(
    new URL("../src/features/chat/voice/voice-slot.ts", import.meta.url),
    {
      "@/features/audio/npu-speech": npuSpeech,
      "@/features/audio/npu-tts-download": {},
      "@/features/chat/api/chat-api": {
        getInferenceStatus: async (_signal: unknown, model?: string) => {
          asked.push(model);
          return model === "LiquidAI/LFM3-Audio-2B" || model === "hosted/text-model"
            ? { speaks: true, model_identifier: "LiquidAI/LFM3-Audio-2B", active_model: "LFM3-Audio-2B" }
            : { speaks: false };
        },
        loadModel: async () => ({}),
        unloadModel: async () => ({}),
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ params: { checkpoint } }) },
      },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => null, hfApiToken: () => null },
      "@/i18n": { translate: (key: string) => key },
      "./voice-agent-client": {
        ensureVoiceAgentLoaded: async () => true,
        voiceAgentModel: () => "LiquidAI/LFM3-Omni-2B",
        voiceAgentOn: () => false,
      },
      "./voice-models": voiceModels,
    },
  );
  assert.equal(await slot.voiceServing(voiceModels.VOICE_CHAT_MODEL_VOICE), true);
  assert.deepEqual(asked, ["LiquidAI/LFM3-Audio-2B"]);
  checkpoint = "hosted/text-model";
  assert.equal(await slot.voiceServing(voiceModels.VOICE_CHAT_MODEL_VOICE), false);
});

test("with the voice agent on, voice mode keeps the agent and never loads the picked voice beside it", async () => {
  const pick = { selectedVoiceModelId: "unsloth/Kokoro-82M", selectedVoiceVariant: "" };
  const agent = "LiquidAI/LFM3-Omni-2B";
  assert.equal(voiceModels.speakingVoiceRef(pick, { voiceAgent: true, voiceAgentModel: agent }), agent);
  assert.equal(voiceModels.speakingVoiceRef(pick, { voiceAgent: false, voiceAgentModel: agent }), "unsloth/Kokoro-82M");

  const calls: string[] = [];
  let loads = true;
  const slot = loadWithStubs<typeof import("../src/features/chat/voice/voice-slot.ts")>(
    new URL("../src/features/chat/voice/voice-slot.ts", import.meta.url),
    {
      "@/features/audio/npu-speech": npuSpeech,
      "@/features/audio/npu-tts-download": {},
      "@/features/chat/api/chat-api": {
        getInferenceStatus: async () => ({ serving: ["unsloth/Kokoro-82M"] }),
        loadModel: async () => void calls.push("picked voice"),
        unloadModel: async () => void calls.push("unload"),
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ params: { checkpoint: "" } }) },
      },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => null, hfApiToken: () => null },
      "@/i18n": { translate: (key: string) => key },
      "./voice-agent-client": {
        ensureVoiceAgentLoaded: async () => {
          calls.push("agent");
          return loads;
        },
        voiceAgentModel: () => agent,
        voiceAgentOn: () => true,
      },
      "./voice-models": voiceModels,
    },
  );
  assert.equal(await slot.servedVoice(), null);
  await slot.loadVoice(agent);
  assert.deepEqual(calls, ["agent"]);
  loads = false;
  await assert.rejects(slot.loadVoice(agent));
});

test("an NPU voice downloads first, is never retried on the CPU, and keeps the pick beside a served voice", async () => {
  const custom = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2";
  const calls: string[] = [];
  let downloaded = true;
  let selectedVoiceModelId = custom;
  const slot = loadWithStubs<typeof import("../src/features/chat/voice/voice-slot.ts")>(
    new URL("../src/features/chat/voice/voice-slot.ts", import.meta.url),
    {
      "@/features/audio/npu-speech": npuSpeech,
      "@/features/audio/npu-tts-download": {
        downloadNpuTts: async () => {
          calls.push("download");
          return downloaded;
        },
      },
      "@/features/chat/api/chat-api": {
        getInferenceStatus: async () => ({ serving: [custom, voiceModels.VOICE_DEFAULT_TTS_MODEL] }),
        loadModel: async ({ audio_device }: { audio_device: string }) => {
          calls.push(`load ${audio_device}`);
          throw new Error("out of memory");
        },
        unloadModel: async () => void calls.push("unload"),
      },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => ({ params: { checkpoint: "x" }, selectedVoiceModelId }) },
      },
      "@/features/hub/stores/hf-token-store": { getHfToken: () => null, hfApiToken: () => null },
      "@/i18n": { translate: (key: string) => key },
      "./voice-agent-client": {
        ensureVoiceAgentLoaded: async () => true,
        voiceAgentModel: () => "LiquidAI/LFM3-Omni-2B",
        voiceAgentOn: () => false,
      },
      "./voice-models": voiceModels,
    },
  );
  await assert.rejects(slot.loadVoice(custom), /out of memory/);
  assert.deepEqual(calls, ["download", "load auto"]);
  downloaded = false;
  await assert.rejects(slot.loadVoice(custom), /not downloaded/);
  assert.equal(calls.filter((call) => call.startsWith("load")).length, 1);

  assert.equal(await slot.servedVoice(), null);
  selectedVoiceModelId = "audio-cpp/audio.cpp-gguf/PocketTTS-GGUF";
  assert.equal(await slot.servedVoice(), voiceModels.VOICE_DEFAULT_TTS_MODEL);
});
