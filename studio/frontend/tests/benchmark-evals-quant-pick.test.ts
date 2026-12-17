// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  evalsCheckpoint,
  followResidentGgufVariant,
  pickNeedsLoad,
} from "../src/features/benchmark/lib/evals-model.ts";

const repo = "unsloth/Qwen3-0.6B-GGUF";

test("another quant of the loaded repo is a load, the loaded one is not", () => {
  assert.equal(pickNeedsLoad(repo, "Q8_0", repo, "Q4_K_M"), true);
  assert.equal(pickNeedsLoad(repo, "q4_k_m", repo, "Q4_K_M"), false);
  assert.equal(pickNeedsLoad(repo, null, repo, "Q4_K_M"), false);
  assert.equal(pickNeedsLoad("other/repo", null, repo, "Q4_K_M"), true);
  assert.equal(pickNeedsLoad("", "Q8_0", repo, "Q4_K_M"), false);
});

test("a run pins the picked quant so the backend refuses a different one", () => {
  assert.equal(evalsCheckpoint(repo, "Q8_0"), `${repo}:Q8_0`);
  assert.equal(evalsCheckpoint(repo, null), repo);
});

test("a mirrored quant follows a reload of the repo, an explicit pick keeps its pin", () => {
  assert.equal(followResidentGgufVariant("Q4_K_M", "Q4_K_M", "Q8_0"), "Q8_0");
  assert.equal(followResidentGgufVariant("Q6_K", "Q4_K_M", "Q8_0"), "Q6_K");
  assert.equal(followResidentGgufVariant(null, "Q4_K_M", "Q4_K_M"), "Q4_K_M");
});

test("the Evals page sends the pinned quant and the picker loads by quant", () => {
  const read = (f: string) =>
    readFileSync(new URL(`../src/features/benchmark/${f}`, import.meta.url), "utf8");
  assert.match(read("benchmark-page.tsx"), /runBenchmark\(evalsCheckpoint\(model, evals\.selectedGgufVariant\)/);
  const hook = read("use-evals-model.ts");
  assert.match(hook, /pickNeedsLoad\(value, meta\.ggufVariant, residentModel, activeGgufVariant\)/);
  // The follow effect is keyed on the runtime only, so a pick still loading isn't reset.
  assert.match(hook, /\}, \[residentModel, activeGgufVariant\]\);/);
  assert.match(hook, /\.catch\(/);
});
