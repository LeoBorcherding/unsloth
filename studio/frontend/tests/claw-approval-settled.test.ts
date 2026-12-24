// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");

test("an answered approval names a settled label the locale has", () => {
  const item = read("../src/features/claw/chat/claw-approval-item.tsx");
  const where = item.match(/approval\.by === "telegram" \? "Telegram" : "(\w+)"/);
  assert.ok(where, "settled label source moved");
  const en = read("../src/i18n/locales/en.ts");
  const settled = en.slice(en.indexOf("settled: {"), en.indexOf("}", en.indexOf("settled: {")));
  for (const verb of ["allowed", "denied"]) {
    for (const place of ["Telegram", where[1]]) {
      assert.match(settled, new RegExp(`\\b${verb}${place}:`), `${verb}${place} missing`);
    }
  }
});

test("clearing a required number field does not save the minimum", () => {
  const fields = read("../src/features/claw/settings/fields.tsx");
  assert.match(fields, /draft\.trim\(\) === "" \? Number\.NaN/);
});
