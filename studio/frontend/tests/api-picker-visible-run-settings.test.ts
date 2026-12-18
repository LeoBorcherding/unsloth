// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const PICKER = readSrc("components/assistant-ui/composer-model-picker/composer-model-picker.tsx");
const PAGE = readSrc("features/api-monitor/api-monitor-page.tsx");
const CONTROLS = readSrc("features/api-monitor/components/api-model-load-controls.tsx");

// Resolves a class constant through `${OTHER}` parts and `const a = B;` aliases.
function classConstant(name: string): string {
  const literal = PICKER.match(new RegExp(`const ${name} =\\s*(["\`])([^"\`]*)\\1`));
  if (literal) {
    return literal[2].replace(/\$\{(\w+)\}/g, (_, inner: string) => classConstant(inner));
  }
  const alias = PICKER.match(new RegExp(`const ${name} = ([A-Za-z_]\\w*);`));
  assert.ok(alias, `no class constant ${name}`);
  return classConstant(alias[1]);
}

test("every picker row shows its Run settings gear without a hover", () => {
  const actions = [...PICKER.matchAll(/<ModelLoadSettingsAction\b[\s\S]*?\/>/g)].map((m) => m[0]);
  assert.ok(actions.length >= 3, "expected the device, connected and quant row gears");
  for (const action of actions) {
    const classes = action.match(/className=\{cn\(([^)]*)\)\}/);
    assert.ok(classes, action);
    const names = classes[1].split(",").map((part) => part.trim());
    for (const name of names.filter((part) => /^[A-Za-z_]\w*$/.test(part))) {
      assert.doesNotMatch(classConstant(name), /(^|\s)opacity-0(\s|$)/, `${name} hides the gear until hover`);
    }
  }
});

test("the empty API card opens the model picker", () => {
  const empty = PAGE.slice(PAGE.indexOf("No models loaded") - 400, PAGE.indexOf("No models loaded") + 600);
  assert.match(empty, />\s*Configure a model\s*</);
  assert.match(empty, /onClick=\{\(\) => setPickerOpenRequest\(\(n\) => n \+ 1\)\}/);
  assert.match(PAGE, /openRequest=\{pickerOpenRequest\}/);
  assert.match(
    CONTROLS,
    /if \(openRequest !== seenOpenRequest\) \{\s*setSeenOpenRequest\(openRequest\);\s*setSelectorOpen\(true\);/,
  );
});
