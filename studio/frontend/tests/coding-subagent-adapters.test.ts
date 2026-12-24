// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  adapterMode,
  isSubagentName,
  shownAdapterMode,
  subagentAdapterChoices,
  subagentRows,
  withAdapterMode,
  withAdapterScale,
  withAdapterToggled,
} from "../src/features/coding/subagent-profiles.ts";
import { readSrc } from "./helpers/kit.ts";

test("choices are the adapters some model loads, with the models that load them", () => {
  assert.deepEqual(
    subagentAdapterChoices({
      "unsloth/qwen3-4b": [{ path: "/loras/math-lora-f16.gguf", scale: 1 }],
      "unsloth/qwen3-8b": [
        { path: "C:\\loras\\blender-lora.gguf", scale: 0.5 },
        { path: "/other/math-lora-f16.gguf", scale: 1 },
      ],
    }),
    [
      { name: "blender-lora", models: ["unsloth/qwen3-8b"] },
      { name: "math-lora-f16", models: ["unsloth/qwen3-4b", "unsloth/qwen3-8b"] },
    ],
  );
  assert.deepEqual(subagentAdapterChoices({}), []);
});

test("two adapters of one model with the same file name go by their full paths", () => {
  assert.deepEqual(
    subagentAdapterChoices({
      "unsloth/qwen3-4b": [
        { path: "/runs/a/adapter.gguf", scale: 1 },
        { path: "/runs/b/adapter.gguf", scale: 1 },
        { path: "/loras/math-lora.gguf", scale: 1 },
      ],
      "unsloth/qwen3-8b": [{ path: "/runs/c/adapter.gguf", scale: 1 }],
    }).map((choice) => choice.name),
    ["/runs/a/adapter.gguf", "/runs/b/adapter.gguf", "adapter", "math-lora"],
  );
});

test("modes: absent keeps the model's scales, [] is the base model, a list is custom", () => {
  assert.equal(adapterMode(undefined), "inherit");
  assert.equal(adapterMode({ model: "x" }), "inherit");
  assert.equal(adapterMode({ adapters: [] }), "base");
  assert.equal(adapterMode({ adapters: [{ name: "a", scale: 1 }] }), "custom");
});

test("choosing adapters saves nothing until one is on, and the row stays editable", () => {
  // An empty list on disk is "base model only", so "custom" must not write one.
  assert.deepEqual(withAdapterMode({}, "math", "custom"), {});
  assert.deepEqual(withAdapterMode({ math: { adapters: [] } }, "math", "custom"), { math: { adapters: [] } });
  assert.equal(shownAdapterMode(undefined, true), "custom");
  assert.equal(shownAdapterMode({ adapters: [] }, true), "custom");
  assert.equal(shownAdapterMode({ adapters: [] }, false), "base");
  assert.equal(shownAdapterMode({ adapters: [{ name: "a", scale: 1 }] }, false), "custom");
});

test("editing a set never leaves an empty entry behind and keeps the model", () => {
  let profiles = withAdapterToggled({}, "math", "math-lora", true);
  profiles = withAdapterToggled(profiles, "math", "math-lora", true);
  profiles = withAdapterScale(profiles, "math", "math-lora", 0.4);
  assert.deepEqual(profiles, { math: { adapters: [{ name: "math-lora", scale: 0.4 }] } });
  assert.deepEqual(withAdapterScale(profiles, "math", "math-lora", Number.NaN), profiles);
  assert.deepEqual(withAdapterMode(profiles, "math", "base"), { math: { adapters: [] } });
  assert.deepEqual(withAdapterMode(profiles, "math", "inherit"), {});
  assert.deepEqual(
    withAdapterMode({ blender: { model: "qwen3-4b", adapters: [] } }, "blender", "inherit"),
    { blender: { model: "qwen3-4b" } },
  );
});

test("rows list the built-ins first, then saved custom subagents", () => {
  assert.deepEqual(subagentRows({ math: {}, blender: {}, explore: {} }), [
    "general-purpose", "explore", "plan", "review", "blender", "math",
  ]);
  assert.ok(isSubagentName("blender-3d"));
  assert.ok(!isSubagentName("Blender") && !isSubagentName("a--b") && !isSubagentName(""));
});

test("the Coding models page shows the section and reuses Run settings' scale slider", () => {
  const tab = readSrc("features/settings/tabs/coding-models-tab.tsx");
  assert.match(tab, /<SubagentAdaptersSection \/>/);
  const section = readSrc("features/settings/tabs/subagent-adapters-section.tsx");
  assert.match(section, /import \{ LoraScaleSlider \} from "@\/features\/model-picker\/components\/lora-manager"/);
  assert.match(section, /useModelLorasStore\(\(s\) => s\.byModel\)/);
  assert.match(section, /saveSubagentProfiles\(next\)/);
});
