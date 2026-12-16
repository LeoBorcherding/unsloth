// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Greeting shadows apply only over an image: on the plain backdrop they match the page and draw rings.

import assert from "node:assert/strict";
import test from "node:test";

import postcss from "postcss";

import { WALLPAPER_HOST_FLAGS } from "../src/features/chat-background/host-flags.ts";
import { readSrc } from "./helpers/kit.ts";

const CSS = readSrc("index.css");

test("the greeting has no halo, and its shadows follow the glyphs and artwork only over an image", () => {
  const halos: string[] = [];
  const shadows: [string, postcss.Rule][] = [];
  postcss.parse(CSS).walkRules((rule) => {
    if (rule.selector.includes(".unsloth-welcome-greeting::before")) halos.push(rule.selector);
    rule.walkDecls(/^(text-shadow|filter)$/, (decl) => {
      if (rule.selector.includes(".unsloth-welcome-greeting")) shadows.push([decl.prop, rule]);
    });
  });
  assert.deepEqual(halos, [], "no ::before halo behind the row");
  for (const [prop, rule] of shadows) {
    for (const selector of rule.selectors) {
      assert.match(selector, /\[data-wallpaper-image\]/, `${prop}, image hosts only: ${selector}`);
      assert.doesNotMatch(selector, /:has\(/, "a host flag, not a :has() re-checked on every mutation");
    }
  }
  const text = shadows.filter(([prop]) => prop === "text-shadow");
  const arts = shadows.filter(([prop]) => prop === "filter");
  assert.equal(text.length, 1, "one text shadow rule");
  assert.equal(arts.length, 1, "one artwork shadow rule");
  assert.match(text[0][1].toString(), /text-shadow: 0 1px 8px var\(--background\)/);
  const art = arts[0][1];
  assert.ok(art.selector.endsWith(".unsloth-welcome-greeting img"), "image greetings and icons get the shadow too");
  assert.match(art.toString(), /filter: drop-shadow\(0 1px 8px var\(--background\)\)/);
});

test("the header contrast fade skips the plain Glass backdrop", () => {
  const fades: postcss.Rule[] = [];
  postcss.parse(CSS).walkRules((rule) => {
    if (rule.selectors.some((s) => /^\.chat-wallpaper\b.*::after$/.test(s))) fades.push(rule);
  });
  assert.equal(fades.length, 1, "one header fade rule");
  assert.deepEqual(fades[0].selectors, [".chat-wallpaper:not([data-glass-backdrop])::after"]);
  assert.match(fades[0].toString(), /linear-gradient\(color-mix\(in srgb, var\(--background\) 48%, transparent\), transparent\)/);
});

test("the image flag excludes the plain Glass backdrop", () => {
  const flag = WALLPAPER_HOST_FLAGS.find(([name]) => name === "data-wallpaper-image");
  assert.ok(flag, "the host flag exists");
  assert.equal(flag[1], ":scope > .chat-wallpaper[data-ready]:not([data-glass-backdrop])");
  assert.match(readSrc("features/chat-background/backdrop.tsx"), /data-glass-backdrop=""/);
  assert.match(CSS, /\.glass-backdrop \{ background: var\(--background\); \}/, "the plain backdrop is the page colour");
});
