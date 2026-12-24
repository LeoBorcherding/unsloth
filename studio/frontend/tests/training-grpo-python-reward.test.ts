// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type { TrainingConfigState } from "../src/features/training/types/config.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { validateTrainingConfig } = await import(
  "../src/features/training/lib/validation.ts"
);
const { serializeConfigToYaml, parseYamlConfig } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { grpoConfigFrom, grpoRequestFrom, grpoRewardRequests } = await import(
  "../src/features/training/lib/grpo-config.ts"
);
const { runConfigDraftSelections } = await import(
  "../src/features/training/lib/run-config-draft.ts"
);
const { DEFAULT_GRPO_CONFIG, GRPO_PYTHON_REWARD_TEMPLATE, GRPO_REWARD_TYPES } = await import(
  "../src/config/training.ts"
);

const CODE = "def reward(completions, **kwargs):\n    return [1.0 for _ in completions]\n";
const PYTHON_GRPO = {
  ...DEFAULT_GRPO_CONFIG,
  rewards: [
    { type: "numeric_match" as const, weight: 2 },
    { type: "python" as const, weight: 0.5, code: CODE },
  ],
};

function configFor(patch: Partial<TrainingConfigState>): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: "unsloth/Qwen2.5-0.5B-Instruct",
    datasetSource: "huggingface",
    dataset: "openai/gsm8k",
    datasetSplit: "train",
    trainingMethod: "grpo",
    batchSize: 4,
    gradientAccumulation: 2,
    ...patch,
  };
}

test("Custom Python is the last reward type and its template defines reward()", () => {
  assert.equal(GRPO_REWARD_TYPES.at(-1), "python");
  assert.match(GRPO_PYTHON_REWARD_TEMPLATE, /^def reward\(prompts, completions, answer=None, \*\*kwargs\):\n/);
});

test("a python reward posts its code, and only a python reward does", () => {
  const grpo = buildTrainingStartPayload(
    configFor({
      grpo: {
        ...PYTHON_GRPO,
        rewards: [
          ...PYTHON_GRPO.rewards,
          // Code left behind by switching a reward away from Custom Python is not sent.
          { type: "xml_format", weight: 1, code: CODE },
        ],
      },
    }),
    null,
  ).grpo;
  assert.deepEqual(grpo?.rewards, [
    { type: "numeric_match", weight: 2 },
    { type: "python", weight: 0.5, code: CODE },
    { type: "xml_format", weight: 1 },
  ]);
  assert.deepEqual(grpoRewardRequests(PYTHON_GRPO), grpo?.rewards.slice(0, 2));
});

test("a python reward needs code before the run can start", () => {
  assert.equal(validateTrainingConfig(configFor({ grpo: PYTHON_GRPO })).ok, true);
  const empty = {
    ...DEFAULT_GRPO_CONFIG,
    rewards: [{ type: "python" as const, weight: 1, code: "  \n" }],
  };
  assert.equal(
    validateTrainingConfig(configFor({ grpo: empty })).errorKey,
    "studio.training.validation.grpoCodeRequired",
  );
});

test("python reward code survives YAML export and import, and duplicating a run", () => {
  const yamlText = serializeConfigToYaml(configFor({ grpo: PYTHON_GRPO }), false);
  assert.deepEqual(grpoConfigFrom(parseYamlConfig(yamlText).training?.grpo), PYTHON_GRPO);
  const selections = runConfigDraftSelections({
    model_name: "unsloth/Qwen2.5-0.5B-Instruct",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
    rl_method: "grpo",
    grpo: grpoRequestFrom(PYTHON_GRPO),
  });
  assert.deepEqual(selections.grpo, PYTHON_GRPO);
});

test("every locale names Custom Python and the Test rewards controls", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir).filter((name) => name.endsWith(".ts"))) {
    const module = await import(new URL(file, dir).href);
    const locale = Object.values(module)[0] as {
      studio: { params: Record<string, string>; training: { validation: Record<string, string> } };
    };
    for (const key of [
      "grpoRewardPython",
      "grpoPythonCode",
      "grpoTestRewards",
      "grpoTestCompletion",
      "grpoTestAnswer",
      "grpoTestRun",
      "grpoTestNoScore",
    ]) {
      assert.ok(locale.studio.params[key]?.trim(), `${file}: ${key}`);
    }
    assert.ok(locale.studio.training.validation.grpoCodeRequired?.trim(), file);
    assert.doesNotMatch(locale.studio.params.grpoRewardsHint, /\u2014/, file);
  }
});
