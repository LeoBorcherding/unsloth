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
const { parseYamlConfig, serializeConfigToYaml } = await import(
  "../src/features/training/lib/yaml-config.ts"
);
const { grpoAdvancedChanged, grpoConfigFrom, grpoRequestFrom } = await import(
  "../src/features/training/lib/grpo-config.ts"
);
const { runConfigDraftSelections } = await import(
  "../src/features/training/lib/run-config-draft.ts"
);
const { DEFAULT_GRPO_CONFIG } = await import("../src/config/training.ts");

const WARMUP = { ...DEFAULT_GRPO_CONFIG, formatWarmup: true };

function configFor(patch: Partial<TrainingConfigState>): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    modelType: "text",
    selectedModel: "unsloth/Qwen3-4B-Base",
    datasetSource: "huggingface",
    dataset: "openai/gsm8k",
    datasetSplit: "train",
    trainingMethod: "grpo",
    batchSize: 4,
    gradientAccumulation: 2,
    ...patch,
  };
}

test("format_warmup is sent off by default and on when checked", () => {
  assert.equal(buildTrainingStartPayload(configFor({}), null).grpo?.format_warmup, false);
  const payload = buildTrainingStartPayload(configFor({ grpo: WARMUP }), null);
  assert.equal(payload.grpo?.format_warmup, true);
});

test("format_warmup survives YAML export and import, and duplicate restore", () => {
  const yamlText = serializeConfigToYaml(configFor({ grpo: WARMUP }), false);
  assert.match(yamlText, /format_warmup: true/);
  assert.deepEqual(grpoConfigFrom(parseYamlConfig(yamlText).training?.grpo), WARMUP);
  const selections = runConfigDraftSelections({
    model_name: "unsloth/Qwen3-4B-Base",
    training_type: "LoRA/QLoRA",
    load_in_4bit: true,
    rl_method: "grpo",
    grpo: grpoRequestFrom(WARMUP),
  });
  assert.equal(selections.grpo?.formatWarmup, true);
  // A run saved before the field existed restores with it off.
  const { format_warmup: _omit, ...older } = grpoRequestFrom(WARMUP);
  assert.equal(grpoConfigFrom(older).formatWarmup, false);
});

test("validation refuses the warm-up below a 2048 context", () => {
  const short = validateTrainingConfig(configFor({ grpo: WARMUP, contextLength: 1024 }));
  assert.equal(short.ok, false);
  assert.equal(
    !short.ok && short.errorKey,
    "studio.training.validation.grpoWarmupContext",
  );
  assert.equal(
    validateTrainingConfig(configFor({ grpo: WARMUP, contextLength: 2048 })).ok,
    true,
  );
  assert.equal(
    validateTrainingConfig(configFor({ contextLength: 1024 })).ok,
    true,
  );
});

test("the Advanced fold opens only when a setting inside it differs from its default", () => {
  assert.equal(grpoAdvancedChanged(DEFAULT_GRPO_CONFIG), false);
  // Visible settings never open it.
  assert.equal(
    grpoAdvancedChanged({
      ...DEFAULT_GRPO_CONFIG,
      promptColumn: "question",
      answerColumn: "answer",
      numGenerations: 8,
      maxCompletionLength: 1024,
      rewards: [{ type: "xml_format", weight: 1 }],
    }),
    false,
  );
  assert.equal(grpoAdvancedChanged({ ...DEFAULT_GRPO_CONFIG, systemPrompt: "   " }), false);
  const inside: Partial<typeof DEFAULT_GRPO_CONFIG>[] = [
    { systemPrompt: "Think first." },
    { temperature: 0.7 },
    { beta: 0 },
    { lossType: "grpo" },
    { useVllm: true },
    { vllmGpuMemoryUtilization: 0.5 },
    { importanceSamplingCorrection: false },
    { formatWarmup: true },
  ];
  for (const patch of inside) {
    assert.equal(grpoAdvancedChanged({ ...DEFAULT_GRPO_CONFIG, ...patch }), true, JSON.stringify(patch));
  }
  // A restored YAML with a hidden setting opens the fold.
  assert.equal(grpoAdvancedChanged(grpoConfigFrom({ rewards: [], beta: 0.04 })), true);
});

test("every locale translates the new GRPO strings", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  const { en } = await import("../src/i18n/locales/en.ts");
  const keys = ["grpoAdvanced", "grpoFormatWarmup", "grpoFormatWarmupTooltip"] as const;
  for (const file of readdirSync(dir).filter((f) => f.endsWith(".ts"))) {
    const name = file.replace(/\.ts$/, "");
    const mod = await import(new URL(file, dir).href);
    const catalog = mod[name.replace(/-([a-zA-Z]+)/, (_m, p: string) => p.toUpperCase())] ?? Object.values(mod)[0];
    for (const key of keys) {
      const value = catalog.studio.params[key];
      assert.equal(typeof value, "string", `${name}.${key}`);
      if (name !== "en") assert.notEqual(value, en.studio.params[key], `${name}.${key} is English`);
    }
    assert.equal(typeof catalog.studio.training.validation.grpoWarmupContext, "string", name);
  }
});

test("ticking the warm-up raises max completion tokens to half the context in the form", async () => {
  const { formatWarmupPatch } = await import("../src/features/training/lib/grpo-config.ts");
  const { DEFAULT_GRPO_CONFIG } = await import("../src/config/training.ts");
  assert.deepEqual(formatWarmupPatch(true, DEFAULT_GRPO_CONFIG, 4096), {
    formatWarmup: true,
    maxCompletionLength: 2048,
  });
  assert.deepEqual(
    formatWarmupPatch(true, { ...DEFAULT_GRPO_CONFIG, maxCompletionLength: 3000 }, 4096),
    { formatWarmup: true },
  );
  assert.deepEqual(formatWarmupPatch(false, DEFAULT_GRPO_CONFIG, 4096), { formatWarmup: false });
});
