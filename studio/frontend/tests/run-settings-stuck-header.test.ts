// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const picker = readSrc("components/assistant-ui/composer-model-picker/composer-model-picker.tsx");

test("the stuck-header listener attaches once the Run settings panel mounts", () => {
  // A sidebar handoff opens the popover already on Run settings, so the panel mounts a render
  // after configTarget is set; an effect keyed on configTarget alone saw a null ref and never
  // marked the header stuck, letting scrolled rows show above the pinned title.
  const start = picker.indexOf("const [settingsEl, setSettingsEl]");
  assert.ok(start > 0, "settings element is held in state");
  const effect = picker.slice(start, picker.indexOf("const [tabStrip, setTabStrip]", start));
  assert.match(effect, /const el = settingsEl;/);
  assert.match(effect, /el\.dataset\.headerStuck = ""/);
  assert.match(effect, /\}, \[configTarget, settingsEl\]\);/);
  assert.match(picker, /ref=\{attachSettings\}\s+className="composer-run-settings/);
});
