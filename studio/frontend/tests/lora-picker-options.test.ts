// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { enText } from "./helpers/en-text.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { keepOpenForLoraList, loraBaseLabel, loraFit, loraOptions, loraPickerGroups, searchLoraOptions, trainedRunLabel } = await import(
  "../src/features/model-picker/model-config/lora-picker-options.ts"
);

const MODEL = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M";
const TRAINED_GGUF = "/exports/qwen-pirate/qwen-pirate-lora-f16.gguf";
const HUB_QWEN = "/hf/models--org--qwen-json/snapshots/a/qwen-json-f16.gguf";
const HUB_LLAMA = "/hf/models--org--llama-poet/snapshots/a/llama-poet-f16.gguf";
const HUB_BARE = "/hf/models--org--mystery/snapshots/a/mystery.gguf";

const trained = [
  {
    id: "/outputs/unsloth_Qwen3-0.6B_1766600000",
    name: "unsloth_Qwen3-0.6B",
    baseModel: "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
    source: "training" as const,
    exportType: "lora" as const,
    ggufAdapter: null,
    updatedAt: 200,
  },
  {
    id: "/exports/qwen-pirate",
    name: "qwen-pirate",
    baseModel: "unsloth/Qwen3-0.6B",
    source: "exported" as const,
    exportType: "lora" as const,
    ggufAdapter: TRAINED_GGUF,
    updatedAt: 100,
  },
  {
    id: "/exports/qwen-merged",
    name: "qwen-merged",
    baseModel: "unsloth/Qwen3-0.6B",
    source: "exported" as const,
    exportType: "merged" as const,
    ggufAdapter: null,
  },
];
const downloaded = [
  { repo_id: "org/llama-poet", filename: "llama-poet-f16.gguf", path: HUB_LLAMA, base_model: "meta-llama/Llama-3.2-1B-Instruct", architecture: "llama" },
  { repo_id: "org/qwen-json", filename: "qwen-json-f16.gguf", path: HUB_QWEN, base_model: "Qwen/Qwen3-0.6B", architecture: "qwen3" },
  { repo_id: "org/mystery", filename: "mystery.gguf", path: HUB_BARE, base_model: null, architecture: "qwen3" },
];

test("a trained LoRA without a GGUF is still offered, with the run the Export page opens", () => {
  const run = loraOptions(trained, [], MODEL).find((o) => o.name === "unsloth_Qwen3-0.6B");
  assert.ok(run, "the safetensors-only run is listed instead of dropped");
  assert.equal(run.path, null);
  assert.equal(run.exportRun, "unsloth_Qwen3-0.6B_1766600000");
  assert.equal(run.fit, "match");
});

test("merged and full exports are models, not adapters", () => {
  assert.ok(!loraOptions(trained, [], MODEL).some((o) => o.name === "qwen-merged"));
});

test("an exported LoRA with no GGUF is left out: the Export page cannot pick it, its training run can", () => {
  const options = loraOptions(
    [{ id: "/exports/qwen-lora-only", name: "qwen-lora-only", baseModel: "unsloth/Qwen3-0.6B", source: "exported", exportType: "lora", ggufAdapter: null }],
    [],
    MODEL,
  );
  assert.deepEqual(options, []);
  assert.ok(loraOptions(trained, [], MODEL).every((o) => o.path !== null || o.exportRun !== null));
});

test("each adapter is matched to the model by the base its own metadata names", () => {
  const fit = Object.fromEntries(loraOptions(trained, downloaded, MODEL).map((o) => [o.name, o.fit]));
  assert.deepEqual(fit, {
    "unsloth_Qwen3-0.6B": "match",
    "qwen-pirate": "match",
    "org/qwen-json": "match",
    "org/mystery": "unknown",
    "org/llama-poet": "other",
  });
  assert.equal(loraFit("Qwen/Qwen3-0.6B", null), "unknown");
  assert.equal(loraFit("Unknown base model", MODEL), "other");
});

test("the scan's placeholder base counts as unknown, not as another model", () => {
  const [row] = loraOptions(
    [{ id: "/outputs/run", name: "run", baseModel: "Unknown base model", source: "training", exportType: "lora" }],
    [],
    MODEL,
  );
  assert.equal(row.baseModel, null);
  assert.equal(row.fit, "unknown");
});

test("matches come first, then unknown bases, then other models; newest first within each", () => {
  assert.deepEqual(
    loraOptions(trained, downloaded, MODEL).map((o) => o.name),
    ["unsloth_Qwen3-0.6B", "qwen-pirate", "org/qwen-json", "org/mystery", "org/llama-poet"],
  );
});

test("adapters for another model stay out of the list until asked for, and are counted", () => {
  const options = loraOptions(trained, downloaded, MODEL);
  const hidden = loraPickerGroups(options, new Set(), "", false);
  assert.ok(![...hidden.trained, ...hidden.downloaded].some((o) => o.fit === "other"));
  assert.equal(hidden.hiddenOther, 1);
  const shown = loraPickerGroups(options, new Set(), "", true);
  assert.deepEqual(shown.downloaded.map((o) => o.name), ["org/qwen-json", "org/mystery", "org/llama-poet"]);
  assert.equal(shown.hiddenOther, 0);
  // A search finds it without the toggle: an adapter is never silently missing.
  assert.deepEqual(loraPickerGroups(options, new Set(), "poet", false).downloaded.map((o) => o.name), ["org/llama-poet"]);
});

test("adapters already on the model are not offered again", () => {
  const groups = loraPickerGroups(loraOptions(trained, downloaded, MODEL), new Set([HUB_QWEN, TRAINED_GGUF]), "", false);
  assert.deepEqual(
    [...groups.trained, ...groups.downloaded].map((o) => o.name),
    ["unsloth_Qwen3-0.6B", "org/mystery"],
  );
});

test("search matches every word against the name, file and base", () => {
  const options = loraOptions(trained, downloaded, MODEL);
  assert.deepEqual(searchLoraOptions(options, "qwen json").map((o) => o.name), ["org/qwen-json"]);
  assert.deepEqual(searchLoraOptions(options, "LLAMA-3.2").map((o) => o.name), ["org/llama-poet"]);
  assert.equal(searchLoraOptions(options, "  ").length, options.length);
});

test("the base chip drops the repo owner and quant suffixes", () => {
  assert.equal(loraBaseLabel("unsloth/Qwen3-0.6B-unsloth-bnb-4bit"), "Qwen3-0.6B");
  assert.equal(loraBaseLabel("unsloth/Qwen3-0.6B-GGUF"), "Qwen3-0.6B");
  assert.equal(loraBaseLabel("meta-llama/Llama-3.2-1B-Instruct"), "Llama-3.2-1B-Instruct");
});

test("the picker opens inline, greys other models and offers the export for a run with no GGUF", () => {
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  // Run settings sits inside the model picker popover: no second popover or select on top of it.
  assert.doesNotMatch(manager, /<(?:Popover|Select)\b/);
  assert.match(manager, /disabled=\{!usable\}/);
  assert.match(manager, /const usable = option\.path !== null && option\.fit !== "other"/);
  assert.match(manager, /to: "\/export",\s*search: option\.exportRun \? \{ run: option\.exportRun \} : \{\}/);
  // Escape closes the inline list without closing the model picker around it.
  assert.match(manager, /event\.key === "Escape"\) \{[^}]*event\.stopPropagation\(\);/);
  // The popovers around it step aside through keepOpenForLoraList (tested below).
  assert.equal(enText("modelConfigPage.lora.trained"), "Trained in Unsloth");
  assert.equal(enText("modelConfigPage.lora.downloaded"), "Downloaded");
});

test("the scale is a 0 to 2 slider in 0.05 steps that writes once per drag", () => {
  const manager = readSrc("features/model-picker/components/lora-manager.tsx");
  // Exported for other LoRA pickers (Mimir's per-subagent stacks) to share.
  assert.match(manager, /export function LoraScaleSlider\(\{/);
  assert.match(manager, /const MAX_SCALE = 2;/);
  assert.match(manager, /const SCALE_STEP = 0\.05;/);
  assert.match(manager, /<Slider[^>]*onValueChange=\{\(\[next\]\) => setDraft\(next\)\}[^>]*onValueCommit=/s);
  assert.doesNotMatch(manager, /type="number"/);
});

test("a run already exported to an adapter GGUF is offered once, through that export", () => {
  const run = "/outputs/unsloth_Qwen3-0.6B__project-lora-run-a_1798147840";
  const rows = [
    { id: run, name: "unsloth_Qwen3-0.6B__project-lora-run-a", baseModel: "unsloth/Qwen3-0.6B", source: "training" as const, exportType: "lora" as const, ggufAdapter: null },
    { id: "/outputs/unsloth_Qwen3-0.6B__project-lora-run-b_1798149644", name: "unsloth_Qwen3-0.6B__project-lora-run-b", baseModel: "unsloth/Qwen3-0.6B", source: "training" as const, exportType: "lora" as const, ggufAdapter: null },
    { id: "/exports/lora-run-a/Qwen3-0.6B-lora-f16.gguf", name: "lora-run-a", baseModel: "unsloth/Qwen3-0.6B", source: "exported" as const, exportType: "gguf" as const, ggufAdapter: "/exports/lora-run-a/Qwen3-0.6B-lora-f16.gguf", sourceCheckpoint: run },
  ];
  const options = loraOptions(rows, [], MODEL);
  assert.deepEqual(options.map((o) => [o.name, o.path === null]), [["lora-run-a", false], ["lora-run-b", true]]);
});

test("a trained run is named by its project", () => {
  assert.equal(trainedRunLabel("unsloth_Qwen3-0.6B__project-lora-run-b"), "lora-run-b");
  assert.equal(trainedRunLabel("unsloth_Qwen3-0.6B"), "unsloth_Qwen3-0.6B");
  // A marker inside the model segment is escaped as "__project--" and is not the project.
  assert.equal(trainedRunLabel("org_odd__project--name__project-mine"), "mine");
  assert.equal(trainedRunLabel("org_odd__project--name"), "org_odd__project--name");
});

test("a stacked adapter keeps the name the list showed it under", () => {
  const src = readSrc("features/model-picker/components/lora-manager.tsx");
  assert.match(src, /const label = known\?\.name \?\? loraAdapterLabel\(entry\.path\);/);
  assert.match(src, /<SourceBadge source=\{known\?\.source \?\? "file"\} \/>/);
});

test("Escape in the inline LoRA list closes the list, not the picker around it", () => {
  const escape = (inList: boolean) => {
    let prevented = false;
    const target = { closest: (sel: string) => (inList && sel === "[data-lora-picker]" ? {} : null) };
    keepOpenForLoraList({ target, preventDefault: () => { prevented = true; } } as unknown as KeyboardEvent);
    return prevented;
  };
  assert.equal(escape(true), true);
  assert.equal(escape(false), false);
  // Every popover that hosts Run settings steps aside for the list.
  for (const host of [
    "features/model-picker/components/model-selector.tsx",
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  ]) {
    assert.match(readSrc(host), /onEscapeKeyDown=\{keepOpenForLoraList\}/, host);
  }
});
