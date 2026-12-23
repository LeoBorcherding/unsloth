// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();

const { handoffTargetStillResident, residentModelConfigTarget } = await import(
  "../src/features/model-picker/model-config/model-config-handoff.ts"
);

const resident = (modelId: string, ggufVariant: string | null) =>
  residentModelConfigTarget({
    modelId,
    ggufVariant,
    isGguf: ggufVariant != null,
    isLora: false,
    contextLength: null,
  });

test("the same resident model keeps the reload path", () => {
  const a = resident("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M");
  assert.equal(handoffTargetStillResident(a, resident("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M")), true);
});

test("another model or quant loaded meanwhile does not", () => {
  const a = resident("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M");
  assert.equal(handoffTargetStillResident(a, resident("unsloth/Qwen3-0.6B-GGUF", "Q8_0")), false);
  assert.equal(handoffTargetStillResident(a, resident("unsloth/gemma-3-1b-it-GGUF", "Q4_K_M")), false);
  assert.equal(handoffTargetStillResident(a, null), false);
});

test("a snapshot path is compared by its repo key too", () => {
  const snap = "/home/u/.cache/huggingface/hub/models--unsloth--Repo/snapshots/2f1c9ab";
  assert.equal(handoffTargetStillResident(resident(snap, null), resident(snap, null)), true);
});
