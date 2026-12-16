// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import ts from "@typescript/typescript6";

import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";

const { store } = installLocalStorageFake();
registerBundlerResolver();

const { sttModelForHost, useVoiceSettingsStore } =
  await import("../src/features/settings/stores/voice-settings-store.ts");

// The shipped settle is lifted out of the adapter rather than copied: importing the
// module would drag in the auth pages for one function, and this runs it against the
// real voice-settings store.
const source = readSrc(
  "features/chat/adapters/studio-model-dictation-adapter.ts",
);
const start = source.indexOf("type HostSttModelSettle");
assert.ok(start >= 0, "the host settle is no longer defined in the adapter");
const end =
  source.indexOf(
    "\n}",
    source.indexOf("export function settleSttModelForHost("),
  ) + 2;
const settleSource = ts
  .transpileModule(source.slice(start, end), {
    compilerOptions: { target: ts.ScriptTarget.ES2020 },
  })
  .outputText.replace(/^export /gm, "");

// A host without PyTorch: a retired whisper.cpp pick settles to llama.cpp Qwen3-ASR.
const NO_PYTORCH = { gguf: { serves_as: "mtmd" as const } };

test("only a retired whisper.cpp pick reads status, once per model", async () => {
  store.set(
    "unsloth_voice_settings",
    JSON.stringify({ state: { sttModel: "small" }, version: 1 }),
  );
  await useVoiceSettingsStore.persist.rehydrate();
  assert.equal(useVoiceSettingsStore.getState().sttModelFromWhisperCpp, true);

  let statusReads = 0;
  const settleSttModelForHost = new Function(
    "fetchSttStatus",
    "useVoiceSettingsStore",
    "sttModelForHost",
    `${settleSource}; return settleSttModelForHost;`,
  )(
    async () => {
      statusReads++;
      return NO_PYTORCH;
    },
    useVoiceSettingsStore,
    sttModelForHost,
  ) as () => Promise<string | null>;

  assert.equal(await settleSttModelForHost(), "qwen3-asr-0.6b");
  assert.equal(useVoiceSettingsStore.getState().sttModel, "qwen3-asr-0.6b");
  assert.equal(useVoiceSettingsStore.getState().sttModelFromWhisperCpp, false);
  assert.equal(statusReads, 1);
  // The settled default, and any pick after it, needs no read.
  await settleSttModelForHost();
  useVoiceSettingsStore.getState().setSttModel("audiocpp-moonshine-tiny");
  await settleSttModelForHost();
  assert.equal(statusReads, 1);
});

test("a pick no engine could serve yet is read again on the next call", async () => {
  store.set(
    "unsloth_voice_settings",
    JSON.stringify({ state: { sttModel: "small" }, version: 1 }),
  );
  await useVoiceSettingsStore.persist.rehydrate();

  let host: { gguf: { serves_as: string | null } } = {
    gguf: { serves_as: null },
  };
  let statusReads = 0;
  const settleSttModelForHost = new Function(
    "fetchSttStatus",
    "useVoiceSettingsStore",
    "sttModelForHost",
    `${settleSource}; return settleSttModelForHost;`,
  )(
    async () => {
      statusReads++;
      return host;
    },
    useVoiceSettingsStore,
    sttModelForHost,
  ) as () => Promise<string | null>;

  await settleSttModelForHost();
  assert.equal(useVoiceSettingsStore.getState().sttModelFromWhisperCpp, true);
  // llama.cpp installed later in the same page.
  host = { gguf: { serves_as: "mtmd" } };
  await settleSttModelForHost();
  assert.equal(statusReads, 2);
  assert.equal(useVoiceSettingsStore.getState().sttModel, "qwen3-asr-0.6b");
  await settleSttModelForHost();
  assert.equal(statusReads, 2);
});

async function pendingSettle() {
  store.set(
    "unsloth_voice_settings",
    JSON.stringify({ state: { sttModel: "small" }, version: 1 }),
  );
  await useVoiceSettingsStore.persist.rehydrate();
  let answer: (status: unknown) => void = () => {};
  const settleSttModelForHost = new Function(
    "fetchSttStatus",
    "useVoiceSettingsStore",
    "sttModelForHost",
    `${settleSource}; return settleSttModelForHost;`,
  )(
    () => new Promise((resolve) => (answer = resolve)),
    useVoiceSettingsStore,
    sttModelForHost,
  ) as () => Promise<string | null>;
  return {
    settled: settleSttModelForHost(),
    answer: (s: unknown) => answer(s),
  };
}

test("a model picked while the read is out stays; the session gets its own pick's answer", async () => {
  const { settled, answer } = await pendingSettle();
  useVoiceSettingsStore.getState().setSttModel("audiocpp-moonshine-tiny");
  answer(NO_PYTORCH);
  assert.equal(await settled, "qwen3-asr-0.6b");
  assert.equal(
    useVoiceSettingsStore.getState().sttModel,
    "audiocpp-moonshine-tiny",
  );
});

test("a session still gets its answer when another reader settled the store first", async () => {
  const { settled, answer } = await pendingSettle();
  // The Voice tab or a chat upload read status first and moved the pick.
  useVoiceSettingsStore.getState().adoptHostSttModel(NO_PYTORCH);
  answer(NO_PYTORCH);
  assert.equal(await settled, "qwen3-asr-0.6b");
});

// voiceSttRequestModel sits right after the settle; lifted with it so it calls the real one.
const requestEnd =
  source.indexOf(
    "\n}\n",
    source.indexOf("export async function voiceSttRequestModel("),
  ) + 2;
const requestSource = ts
  .transpileModule(source.slice(start, requestEnd), {
    compilerOptions: { target: ts.ScriptTarget.ES2020 },
  })
  .outputText.replace(/^export /gm, "");

function voiceRequest(status: () => Promise<unknown>) {
  const engineFor = (model: string) =>
    model.startsWith("qwen3-asr") ? "mtmd" : "transformers";
  return new Function(
    "fetchSttStatus",
    "useVoiceSettingsStore",
    "sttModelForHost",
    "sttEngineFor",
    `${requestSource}; return voiceSttRequestModel;`,
  )(
    status,
    useVoiceSettingsStore,
    sttModelForHost,
    engineFor,
  ) as () => Promise<{
    model: string;
    engine: string;
    ggufVariant: string;
  }>;
}

test("a one-off request on a saved whisper.cpp pick runs where the host settles it", async () => {
  store.set(
    "unsloth_voice_settings",
    JSON.stringify({ state: { sttModel: "small" }, version: 1 }),
  );
  await useVoiceSettingsStore.persist.rehydrate();
  assert.deepEqual(await voiceRequest(async () => NO_PYTORCH)(), {
    model: "qwen3-asr-0.6b",
    engine: "mtmd",
    ggufVariant: "",
  });
});

test("a one-off request goes on the retired engine while the host cannot be read", async () => {
  store.set(
    "unsloth_voice_settings",
    JSON.stringify({ state: { sttModel: "small" }, version: 1 }),
  );
  await useVoiceSettingsStore.persist.rehydrate();
  const request = voiceRequest(async () => {
    throw new Error("offline");
  });
  assert.equal((await request()).engine, "gguf");
  // A hand pick is never sent on the retired engine.
  useVoiceSettingsStore.getState().setSttModel("small");
  assert.deepEqual(await request(), {
    model: "small",
    engine: "transformers",
    ggufVariant: "",
  });
});
