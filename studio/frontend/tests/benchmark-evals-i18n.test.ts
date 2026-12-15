// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (p: string) =>
  readFileSync(
    new URL(`../src/features/benchmark/${p}`, import.meta.url),
    "utf8",
  );

const HARD_CODED: Record<string, RegExp[]> = {
  "benchmark-page.tsx": [
    />\s*Setup\s*</,
    /"log likelihood"/,
    /"generation"/,
    /placeholder="auto"/,
  ],
  "components/benchmark-run-panel.tsx": [
    /`Evals · /,
    /"Evals"/,
    /\} of \{/,
    /\)\} elapsed/,
    /\)\} left`/,
    /"Hide log"/,
    /`Show log \(/,
  ],
  "components/eval-scoreboard.tsx": [
    /label="Best score"/,
    /label="Benchmarks"/,
    /label="Models"/,
    /"Latest run of each shown"/,
    />Scores</,
    /\} samples\$\{/,
  ],
  "components/evals-model-picker.tsx": [
    /placeholder="Pick a GGUF to benchmark"/,
  ],
};

test("Evals page text goes through t(), not hard-coded English", () => {
  for (const [file, patterns] of Object.entries(HARD_CODED)) {
    const src = read(file);
    for (const re of patterns) assert.doesNotMatch(src, re, `${file}: ${re}`);
  }
});

test("the new keys exist in English", async () => {
  const { en } = await import("../src/i18n/locales/en.ts");
  const b = en.benchmark as Record<string, unknown> & {
    runPanel: Record<string, string>;
    scoreboard?: Record<string, string>;
  };
  assert.equal(b.setupLabel, "Setup");
  assert.equal(b.modelPickerPlaceholder, "Pick a GGUF to benchmark");
  assert.equal(b.runPanel.showLog, "Show log ({count} lines)");
  assert.equal(b.scoreboard?.bestScore, "Best score");
});

test("comments name the app, never bare Studio", () => {
  assert.doesNotMatch(
    read("stores/benchmark-runtime-store.ts"),
    /\/\/ Not randomUUID: Studio /,
  );
});
