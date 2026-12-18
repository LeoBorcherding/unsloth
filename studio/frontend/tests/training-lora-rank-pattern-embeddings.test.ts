// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Per-module LoRA ranks and a LoRA run that trains embed_tokens / lm_head at its own learning rate:
// what the Train page sends, saves to YAML, reads back, and refuses.

import assert from "node:assert/strict";
import test from "node:test";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { mapBackendModelConfigToTrainingPatch } = await import(
  "../src/features/training/lib/model-defaults.ts"
);
const { loraPatternRowError, lorasTrainEmbeddings } = await import(
  "../src/features/training/lib/lora-pattern.ts"
);
type LoraPatternRow = Parameters<typeof loraPatternRowError>[0];

const BASE: TrainingConfigState = {
  ...initialTrainingConfigState,
  modelType: "text",
  selectedModel: "unsloth/gemma-3-270m-it",
  modelKnownCached: false,
  modelLocalPath: null,
  modelFormat: null,
  projectName: "more-params",
  trainingMethod: "qlora",
  datasetSource: "huggingface",
  datasetFormat: "auto",
  dataset: "unsloth/test",
  datasetSplit: "train",
  manualDatasetOptionsValid: true,
  learningRate: 2e-4,
  embeddingLearningRate: null,
  targetModules: ["q_proj", "k_proj", "v_proj", "o_proj"],
  rankPattern: [],
} as TrainingConfigState;

const WITH_EMBEDDINGS = [...BASE.targetModules, "embed_tokens", "lm_head"];

test("a LoRA run that trains embed_tokens / lm_head sends its embedding learning rate", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, targetModules: WITH_EMBEDDINGS, embeddingLearningRate: 2e-5 },
    null,
  );
  assert.equal(payload.embedding_learning_rate, 2e-5);
  assert.deepEqual(payload.target_modules, WITH_EMBEDDINGS);
});

test("the embedding learning rate stays off when nothing trains the embeddings", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, embeddingLearningRate: 2e-5 },
    null,
  );
  assert.equal(payload.embedding_learning_rate, null);
  // GRPO and full finetuning never route it, whatever the target list says.
  for (const trainingMethod of ["grpo", "full"] as const) {
    assert.equal(
      lorasTrainEmbeddings({
        ...BASE,
        trainingMethod,
        targetModules: WITH_EMBEDDINGS,
      }),
      false,
    );
  }
});

test("CPT keeps sending its embedding learning rate", () => {
  const payload = buildTrainingStartPayload(
    {
      ...BASE,
      trainingMethod: "cpt",
      targetModules: WITH_EMBEDDINGS,
      embeddingLearningRate: 5e-6,
    },
    null,
  );
  assert.equal(payload.embedding_learning_rate, 5e-6);
});

const ROWS = [
  { pattern: "down_proj", rank: 32, alpha: 64 },
  { pattern: String.raw`layers\.0\..*q_proj`, rank: 4, alpha: null },
  { pattern: "", rank: null, alpha: null },
];

test("rank and alpha overrides go out as rank_pattern / alpha_pattern", () => {
  const payload = buildTrainingStartPayload({ ...BASE, rankPattern: ROWS }, null);
  assert.deepEqual(payload.rank_pattern, {
    down_proj: 32,
    [String.raw`layers\.0\..*q_proj`]: 4,
  });
  assert.deepEqual(payload.alpha_pattern, { down_proj: 64 });
  const none = buildTrainingStartPayload(BASE, null);
  assert.equal(none.rank_pattern, null);
  assert.equal(none.alpha_pattern, null);
});

test("full finetuning sends no patterns", () => {
  const payload = buildTrainingStartPayload(
    { ...BASE, trainingMethod: "full", rankPattern: ROWS },
    null,
  );
  assert.equal(payload.rank_pattern, null);
  assert.equal(payload.alpha_pattern, null);
});

test("the YAML round trip keeps the patterns and the embedding targets", () => {
  const text = serializeConfigToYaml(
    {
      ...BASE,
      targetModules: WITH_EMBEDDINGS,
      embeddingLearningRate: 2e-5,
      rankPattern: ROWS,
    },
    false,
  );
  const patch = mapBackendModelConfigToTrainingPatch(parseYamlConfig(text));
  assert.deepEqual(patch.targetModules, WITH_EMBEDDINGS);
  assert.equal(patch.embeddingLearningRate, 2e-5);
  assert.deepEqual(patch.rankPattern, ROWS.slice(0, 2));
});

test("a hand-written YAML with alpha only still makes a row", () => {
  const patch = mapBackendModelConfigToTrainingPatch(
    parseYamlConfig("lora:\n  alpha_pattern:\n    gate_proj: 8\n"),
  );
  assert.deepEqual(patch.rankPattern, [
    { pattern: "gate_proj", rank: null, alpha: 8 },
  ]);
  // A file naming neither pattern leaves the rows alone.
  const untouched = mapBackendModelConfigToTrainingPatch(
    parseYamlConfig("lora:\n  lora_r: 8\n"),
  );
  assert.equal(Object.hasOwn(untouched, "rankPattern"), false);
});

test("each bad row says why", () => {
  const rows: LoraPatternRow[] = [
    { pattern: "down_proj", rank: 32, alpha: null },
    { pattern: "down_proj", rank: 8, alpha: null },
  ];
  assert.equal(loraPatternRowError(rows[0], rows), "duplicate");
  const one = (row: LoraPatternRow) => loraPatternRowError(row, [row]);
  assert.equal(one({ pattern: "(q_proj", rank: 8, alpha: null }), "invalidRegex");
  assert.equal(one({ pattern: "q_proj", rank: null, alpha: null }), "noValue");
  assert.equal(one({ pattern: "q_proj", rank: 0, alpha: null }), "rankRange");
  assert.equal(one({ pattern: "q_proj", rank: 2.5, alpha: null }), "rankRange");
  assert.equal(one({ pattern: "q_proj", rank: 8, alpha: 40_000 }), "alphaRange");
  assert.equal(one({ pattern: "", rank: 8, alpha: null }), "empty");
  assert.equal(one({ pattern: "", rank: null, alpha: null }), null);
  assert.equal(one({ pattern: "q_proj", rank: 8, alpha: null }), null);
});

test("validation refuses a bad override row before the run starts", () => {
  assert.deepEqual(
    validateTrainingConfig({
      ...BASE,
      rankPattern: [{ pattern: "q_proj", rank: 0, alpha: null }],
    }),
    { ok: false, errorKey: "studio.training.validation.rankPatternInvalid" },
  );
  assert.equal(validateTrainingConfig({ ...BASE, rankPattern: ROWS }).ok, true);
});

test("validation refuses a LoRA run whose only targets are embed_tokens / lm_head", () => {
  assert.deepEqual(
    validateTrainingConfig({
      ...BASE,
      targetModules: ["embed_tokens", "lm_head"],
    }),
    {
      ok: false,
      errorKey: "studio.training.validation.cptLoraTargetRequired",
    },
  );
});

test("validation checks the embedding learning rate whenever a LoRA run trains embeddings", () => {
  assert.deepEqual(
    validateTrainingConfig({
      ...BASE,
      targetModules: WITH_EMBEDDINGS,
      embeddingLearningRate: 2,
    }),
    {
      ok: false,
      errorKey: "studio.training.validation.embeddingLearningRateRange",
    },
  );
});

test("a Mac refuses a LoRA embedding learning rate and per-module ranks, as MLX ignores both", () => {
  const refused = {
    ok: false,
    errorKey: "studio.params.notSupportedAppleSilicon",
  };
  assert.deepEqual(
    validateTrainingConfig(
      { ...BASE, targetModules: WITH_EMBEDDINGS, embeddingLearningRate: 2e-5 },
      "mac",
    ),
    refused,
  );
  assert.deepEqual(
    validateTrainingConfig({ ...BASE, rankPattern: ROWS }, "mac"),
    refused,
  );
  assert.equal(
    validateTrainingConfig(
      { ...BASE, targetModules: WITH_EMBEDDINGS, embeddingLearningRate: 2e-5 },
      "cuda",
    ).ok,
    true,
  );
  assert.equal(
    validateTrainingConfig(
      {
        ...BASE,
        trainingMethod: "cpt",
        targetModules: WITH_EMBEDDINGS,
        embeddingLearningRate: 2e-5,
      },
      "mac",
    ).ok,
    true,
  );
  assert.equal(
    validateTrainingConfig({ ...BASE, targetModules: WITH_EMBEDDINGS }, "mac").ok,
    true,
  );
});
