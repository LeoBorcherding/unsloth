// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Flows train picker's fit badges follow the Fine-tune node's method, not the Train page's.

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, stubEveryImport, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { FlowTrainModelPicker } = loadWithStubs<{
  FlowTrainModelPicker: (p: {
    value: string;
    onChange: () => void;
    params?: Record<string, unknown>;
  }) => { props: Record<string, unknown> };
}>(
  new URL("../src/features/flows/editor/model-picker-field.tsx", import.meta.url),
  stubEveryImport({
    react: { __esModule: true, useEffect: () => undefined, useState: (v: unknown) => [v, () => undefined] },
    "react/jsx-runtime": stubJsxRuntime(),
  }),
);

const cases: [string, Record<string, unknown> | undefined, string][] = [
  ["an unset node is LoRA in 4-bit", undefined, "qlora"],
  ["LoRA with 4-bit off is 16-bit LoRA", { training_type: "lora", load_in_4bit: false }, "lora"],
  ["a full fine-tune", { training_type: "full" }, "full"],
  ["continued pretraining", { training_type: "cpt" }, "cpt"],
];
for (const [name, params, method] of cases) {
  test(`train picker method: ${name}`, () => {
    const el = FlowTrainModelPicker({ value: "", onChange: () => undefined, params });
    assert.equal(el.props.trainingMethod, method);
  });
}
