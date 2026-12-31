// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  codingSelectionCatalog,
  findCodingModel,
  findLocalPickerChoice,
  findResidentLocalChoice,
  missingLocalChoiceMessage,
  modelIdentity,
} from "../src/features/coding/model-selection.ts";
import type { CodingProviderChoice } from "../src/features/coding/model-selection.ts";

const catalog: CodingProviderChoice[] = ["provider/a", "provider/b"].map(
  (id) => ({
    id,
    name: "Same provider label",
    models: [
      {
        id: "local-id",
        name: "Same model label",
        api_model: `native-api-${id}`,
        default_reasoning: id === "provider/a" ? "medium" : null,
        reasoning:
          id === "provider/a"
            ? { levels: ["low", "medium", "high"] }
            : "unsupported",
      },
    ],
  }),
);

test("catalog selection use exact identity, never colliding labels or API mapping", () => {
  const selection = {
    provider: "provider/b",
    model: "local-id",
    reasoning: null,
    mode: "build",
  };
  assert.equal(
    findCodingModel(catalog, selection)?.model.api_model,
    "native-api-provider/b",
  );
  assert.equal(
    findCodingModel(catalog, { ...selection, model: "Same model label" }),
    null,
  );
  assert.equal(
    findCodingModel(catalog, { ...selection, model: "native-api-provider/b" }),
    null,
  );
  const a = modelIdentity("provider/a", "local-id");
  const b = modelIdentity("provider/b", "local-id");
  assert.notEqual(a, b);
  const choices = codingSelectionCatalog(catalog);
  assert.equal(choices.get(a)?.provider, "provider/a");
  assert.equal(choices.get(b)?.provider, "provider/b");
  assert.equal(choices.get(b)?.model, "local-id");
  assert.equal(choices.get("Same model label"), undefined);
  assert.equal(choices.get("native-api-provider/b"), undefined);
});

test("selection identities remain distinct with separators and unicode", () => {
  assert.notEqual(modelIdentity("a/b", "c"), modelIdentity("a", "b/c"));
  assert.notEqual(
    modelIdentity('provider/"ü', "local:model"),
    modelIdentity("provider", '"ü/local:model'),
  );
});

test("native case-distinct identities remain separate in shared selection and favorites", async () => {
  const { findChosenRow, filterRows, FAVORITES_TAB } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const rows = ["Case", "case"].map((provider) => ({
    identity: "opaque" as const,
    searchText: "native-api-only",
    id: modelIdentity(provider, "Model"),
    key: provider,
    label: "Same label",
    tab: "connected",
    kind: "external" as const,
  }));
  assert.equal(findChosenRow(rows, rows[1].id), rows[1]);
  assert.equal(filterRows(rows, FAVORITES_TAB, "", () => true).length, 2);
  assert.equal(
    filterRows(rows, "connected", "native-api-only", () => false).length,
    2,
  );
});

test("Studio picker identities map by exact load target and quant, never labels", () => {
  const inventory = [
    { id: "native-q4", group: "org/model@revision", quant: "Q4" },
    { id: "native-q8", group: "org/model@revision", quant: "Q8" },
    { id: "native-file", group: "/models/same.gguf", quant: "Q4" },
    { id: "folder-q4", group: "/models/folder", quant: "Q4" },
  ];
  assert.equal(findLocalPickerChoice(inventory, "org/model", { loadId: "org/model@revision", ggufVariant: "Q8" })?.id, "native-q8");
  assert.equal(findLocalPickerChoice(inventory, "org/model", { ggufVariant: "Q8" }), undefined);
  assert.equal(findLocalPickerChoice(inventory, "org/model@revision", {}), undefined);
  assert.equal(findLocalPickerChoice(inventory, "/models/same.gguf", {})?.id, "native-file");
  assert.equal(findLocalPickerChoice(inventory, "/models/same.gguf", { ggufVariant: "Q8" }), undefined);
  assert.equal(findLocalPickerChoice(inventory, "/models/SAME.gguf", {}), undefined);
  assert.equal(findLocalPickerChoice(inventory, "/models/folder", { ggufVariant: "Q4" })?.id, "folder-q4");
  assert.equal(findLocalPickerChoice(inventory, "/models/folder", { ggufVariant: "Q8" }), undefined);
  assert.equal(findLocalPickerChoice(inventory, "/models/folder", {}), undefined);
});

test("a picked or loaded NPU model maps to its Code entry", () => {
  const models = [
    { id: "gguf", group: "org/repo", quant: "Q4" },
    { id: "npu", group: "lemonade:qwen3.8-mtp-27b-FLM", quant: null },
  ];
  const path = "lemonade:qwen3.8-mtp-27b-FLM";
  assert.equal(findLocalPickerChoice(models, path, {})?.id, "npu");
  // Both shapes the status answer gives for a model with no quant.
  for (const quant of [null, undefined])
    assert.equal(findResidentLocalChoice(models, [{ id: "qwen3.8-mtp-27b-FLM", checkpoint: path, quant }])?.id, "npu");
  assert.equal(findLocalPickerChoice(models, "lemonade:other-FLM", {}), undefined);
});

test("an NPU model without tools says why Code can't use it", () => {
  assert.match(missingLocalChoiceMessage({ supports_tools: false }), /can't use tools/);
  assert.match(missingLocalChoiceMessage({ supports_tools: true }), /not yet available/);
  assert.match(missingLocalChoiceMessage(undefined), /not yet available/);
});

test("resident adoption uses the exact checkpoint and quant, including loose files", () => {
  const models = [
    { id: "q4", group: "org/repo", quant: "Q4" },
    { id: "q8", group: "org/repo", quant: "Q8" },
    { id: "file", group: "/models/a.gguf", quant: "Q4" },
  ];
  assert.equal(findResidentLocalChoice(models, [{ id: "org/repo", quant: "Q8" }])?.id, "q8");
  assert.equal(findResidentLocalChoice(models, [{ id: "a", checkpoint: "/models/a.gguf", quant: "Q4" }])?.id, "file");
  assert.equal(findResidentLocalChoice(models, [{ id: "a", checkpoint: "/models/b.gguf", quant: "Q4" }]), undefined);
  assert.equal(findResidentLocalChoice(models, [{ id: "org/repo" }]), undefined);
  assert.equal(findResidentLocalChoice(models, []), undefined);
});

test("resident adoption distinguishes named copies of the same GGUF repository", () => {
  const q4 = { id: "local-q4", group: "org/model", quant: "Q4_K_M" };
  const q8 = { id: "local-q8", group: "org/model", quant: "Q8_0" };
  const residents = [
    { id: "model", checkpoint: "org/model:Q8_0", quant: "Q8_0" },
    { id: "model", checkpoint: "org/model:Q4_K_M", quant: "q4_k_m" },
  ];
  assert.equal(findResidentLocalChoice([q4, q8], residents), q8);
  assert.equal(findResidentLocalChoice([q4], residents), q4);
  assert.equal(findResidentLocalChoice([q4], [{ id: "org/model" }]), undefined);
});
