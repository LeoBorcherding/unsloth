// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import type * as Ui from "../src/features/coding/ui/index.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const stubs = {
  react: React,
  "react/jsx-runtime": jsxRuntime,
  "@/lib/utils": {
    cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
  },
  "lucide-react": new Proxy(
    {},
    { get: () => () => React.createElement("svg") },
  ),
};
const load = <K extends keyof typeof Ui>(file: string) =>
  loadWithStubs<Pick<typeof Ui, K>>(
    new URL(`../src/features/coding/ui/${file}`, import.meta.url),
    stubs,
    { relativePassthrough: true },
  );

const { DiffCount } = load<"DiffCount">("diff-count.tsx");
const { ProgressSegments } = load<"ProgressSegments">("progress-segments.tsx");
const { NumberedOptionCard } = load<"NumberedOptionCard">(
  "numbered-option-card.tsx",
);

const h = React.createElement;
const html = (element: React.ReactElement) => renderToStaticMarkup(element);
const text = (markup: string) => markup.replace(/<[^>]*>/g, "");
const buttonNames = (markup: string) =>
  [...markup.matchAll(/<button([^>]*)>(.*?)<\/button>/g)].map(
    ([, attrs, inner]) =>
      attrs.match(/aria-label="([^"]*)"/)?.[1] ?? text(inner),
  );

test("DiffCount shows each known side and hides an unknown one", () => {
  assert.equal(
    text(html(h(DiffCount, { added: 184, removed: 37 }))),
    "+184−37",
  );
  assert.equal(text(html(h(DiffCount, { added: null, removed: 37 }))), "−37");
  assert.equal(text(html(h(DiffCount, { added: 41, removed: null }))), "+41");
  assert.equal(html(h(DiffCount, { added: null, removed: null })), "");
});

test("DiffCount leaves out a zero side, as an added file reads +41", () => {
  assert.equal(text(html(h(DiffCount, { added: 41, removed: 0 }))), "+41");
  assert.equal(html(h(DiffCount, { added: 0, removed: 0 })), "");
});

test("ProgressSegments fills the met segments and marks the one under way", () => {
  const states = (props: { total: number; done: number; active: boolean }) =>
    [
      ...html(h(ProgressSegments, { ...props, label: "progress" })).matchAll(
        /data-state="(\w+)"/g,
      ),
    ].map(([, state]) => state);
  assert.deepEqual(states({ total: 4, done: 1, active: true }), [
    "done",
    "active",
    "todo",
    "todo",
  ]);
  assert.deepEqual(states({ total: 4, done: 2, active: false }), [
    "done",
    "done",
    "todo",
    "todo",
  ]);
  assert.deepEqual(states({ total: 3, done: 5, active: true }), [
    "done",
    "done",
    "done",
  ]);
  assert.match(
    html(
      h(ProgressSegments, {
        total: 4,
        done: 1,
        active: true,
        label: "1 of 4 checks met",
      }),
    ),
    /role="img" aria-label="1 of 4 checks met"/,
  );
});

const approvalOptions = [
  { id: "once", label: "Allow once", detail: "Run it this time" },
  {
    id: "always",
    label: "Always allow git status",
    detail: "In this project, no more asks",
  },
  {
    id: "deny",
    label: "Deny",
    detail: "The agent picks another way",
    cancel: true,
  },
];

const card = (
  props: Partial<React.ComponentProps<typeof NumberedOptionCard>>,
) =>
  html(
    h(NumberedOptionCard, {
      icon: null,
      title: "Run this command?",
      subtitle: "Main agent",
      pager: null,
      label: "Command approval",
      options: approvalOptions,
      onChoose: () => {},
      typing: false,
      children: h("textarea"),
      ...props,
    }),
  );

test("the numbered card hints Enter on the preselected option and Esc on the cancel one", () => {
  const rows = (markup: string) =>
    [
      ...markup.matchAll(
        /<button[^>]*aria-keyshortcuts="(\d)"[^>]*>(.*?)<\/button>/g,
      ),
    ].map(([, key, inner]) => [key, text(inner)]);
  assert.deepEqual(rows(card({})), [
    ["1", "1Allow onceRun it this time⏎"],
    ["2", "2Always allow git statusIn this project, no more asks"],
    ["3", "3DenyThe agent picks another wayEsc"],
  ]);
  // Deny preselected takes Enter and drops the Esc hint.
  assert.deepEqual(rows(card({ defaultSelected: 2 })), [
    ["1", "1Allow onceRun it this time"],
    ["2", "2Always allow git statusIn this project, no more asks"],
    ["3", "3DenyThe agent picks another way⏎"],
  ]);
  assert.match(card({}), /<textarea><\/textarea>/);
});

test("the pager offers only the directions that lead somewhere", () => {
  const markup = card({
    pager: { index: 0, total: 2, onPrevious: null, onNext: () => {} },
  });
  assert.match(text(markup), /1 of 2/);
  assert.ok(buttonNames(markup).includes("Next request"));
  assert.ok(!buttonNames(markup).includes("Previous request"));
  assert.doesNotMatch(markup, /disabled/);
});
