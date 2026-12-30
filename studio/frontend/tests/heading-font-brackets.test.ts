// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { compile } from "tailwindcss";

import { readSrc } from "./helpers/kit.ts";

const css = readSrc("index.css");
const block = (start: string) => {
  const from = css.indexOf(start);
  assert.notEqual(from, -1, start);
  return css.slice(from, css.indexOf("\n\t}", from));
};

// Hellix's calt swaps every bracket for a hairline one, and a bold (1) for a circled 1.
test("text in the heading font keeps plain brackets, and body text and code keep their own features", async () => {
  const fonts = css.match(/^\t--font-(?:sans|heading|mono)(?:--[a-z-]+)?: .*;$/gm)?.filter((line) => /--font-feature-settings|var\(--font-(sans|heading|mono)\)/.test(line));
  const { build } = await compile(`@theme inline {\n${fonts?.join("\n")}\n}\n@tailwind utilities;`);
  const utility = (name: string) => new RegExp(`\\.${name} \\{[^}]*\\}`).exec(build([name]))?.[0] ?? "";
  assert.match(utility("font-heading"), /font-feature-settings: var\(--font-heading-features, "calt" 0\)/);
  assert.match(utility("font-sans"), /font-feature-settings: normal/);
  assert.match(utility("font-mono"), /font-feature-settings: normal/);

  assert.match(block('\t[data-slot="dialog-title"],\n'), /font-feature-settings: var\(--font-heading-features, "calt" 0\)/);
  assert.match(block("\t.aui-thread-root {\n\t\t--font-heading:"), /--font-heading-features: normal/, "replies use the body font");
});
