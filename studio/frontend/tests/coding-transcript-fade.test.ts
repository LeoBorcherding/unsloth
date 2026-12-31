// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import postcss from "postcss";

import { readSrc } from "./helpers/kit.ts";

test("no mask sits above a glass card in the transcript, or the card loses its blur", () => {
  const masked: string[] = [];
  postcss.parse(readSrc("index.css")).walkRules((rule) => {
    if (!rule.selector.includes("[data-coding-")) return;
    if (rule.nodes.some((node) => node.type === "decl" && node.prop === "mask-image")) masked.push(...rule.selectors);
  });
  assert.ok(masked.length > 0);
  for (const selector of masked) {
    assert.match(selector, /:not\(:has\(\[data-coding-own-fade\]\)\)/, selector);
  }
  const cards = readSrc("features/coding/plan-card.tsx").match(/className=\{frame\}\s+data-coding-own-fade=""/g);
  assert.equal(cards?.length, 2);
});
