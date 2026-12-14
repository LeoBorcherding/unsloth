// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import * as lucide from "lucide-react";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import type * as PlanCardModule from "../src/features/coding/plan-card.tsx";
import * as planModel from "../src/features/coding/plan-model.ts";
import * as preview from "../src/features/coding/plan-preview.ts";
import type { NativePlan } from "../src/features/coding/plan-types.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const disclosure = { open: false };
const opened: unknown[] = [];
const passThrough = ({ children }: { children?: React.ReactNode }) =>
  React.createElement(React.Fragment, null, children);
const card = loadWithStubs<typeof PlanCardModule>(
  new URL("../src/features/coding/plan-card.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": lucide,
    "@/components/markdown/markdown-preview": {
      MarkdownPreview: ({ markdown }: { markdown: string }) =>
        React.createElement("div", { "data-markdown": true }, markdown),
    },
    "@/components/ui/dropdown-menu": {
      DropdownMenu: passThrough,
      DropdownMenuTrigger: passThrough,
      DropdownMenuContent: passThrough,
      DropdownMenuItem: ({ children }: { children?: React.ReactNode }) =>
        React.createElement("div", { role: "menuitem" }, children),
    },
    "@/lib/copy-to-clipboard": { copyToClipboard: async () => true },
    "./panel-controller": {
      useCodingPanel: () => ({
        open: (target: unknown) => opened.push(target),
      }),
    },
    "./plan-model": planModel,
    "./plan-preview": preview,
    "./session": {
      chatName: (_state: unknown, chat: { id: string }) =>
        chat.id === "fresh" ? "Word count CLI" : null,
    },
    "./shared-session": {
      codingSession: {
        subscribe: () => () => {},
        getSnapshot: () => ({}),
        openConversation: async (id: string) => void opened.push({ chat: id }),
      },
    },
    "./tool-report": {
      useDisclosure: () => [disclosure.open, () => {}] as const,
    },
    "./ui": {
      Chip: ({ children }: { children?: React.ReactNode }) =>
        React.createElement("span", { "data-chip": true }, children),
      IconButton: ({ label, ...props }: { label: string }) =>
        React.createElement("button", {
          type: "button",
          "aria-label": label,
          ...props,
        }),
    },
  },
);

const markdown = `# Word count CLI

## Summary
Count words from stdin.

## Delivery Plan
### 1. Parse arguments in \`cli/args.py\`
Accept a path.

### 2. Count
Write \`cli/count.py\` and test it.

## Notes
${"- note\n".repeat(120)}PLAN_TAIL`;
const plan: NativePlan = {
  id: "plan-1",
  name: "Word count CLI",
  path: "/plans/word-count.md",
  markdown,
  status: "review_pending",
  revision: "r1",
};
const render = (props: {
  plan: NativePlan;
  version?: number | null;
  current?: boolean;
  superseded?: boolean;
  actions?: React.ReactNode;
}) =>
  renderToStaticMarkup(
    React.createElement(card.PlanCard, { version: 2, ...props }),
  );
const status = (markup: string) =>
  markup.match(
    /data-testid="coding-plan-status"><span aria-hidden="true">· <\/span>([^<]*)</,
  )?.[1];

test("the current plan is a document card: status, version, title, what it names, its sections and steps", () => {
  disclosure.open = false;
  const markup = render({ plan, current: true });
  assert.match(markup, /data-testid="coding-current-plan"/);
  assert.match(markup, /data-plan-id="plan-1"/);
  assert.match(markup, /data-plan-status="review_pending"/);
  assert.equal(status(markup), "Ready for review");
  assert.match(markup, /version <\/span>v2/);
  assert.match(markup, /<h2[^>]*>Word count CLI<\/h2>/);
  assert.match(markup, />2 steps · names 2 files</);
  assert.match(markup, />Summary<\/h3>[\s\S]*>Steps<\/h3>[\s\S]*>Notes<\/h3>/);
  assert.doesNotMatch(markup, />Delivery Plan</);
  // Each step names its file once, as a chip.
  assert.equal(markup.match(/>cli\/args\.py<\/code>/g)?.length, 1);
  assert.match(markup, />cli\/count\.py<\/code>/);
  // Folding is visual only: the whole plan is in the document.
  assert.match(markup, /PLAN_TAIL/);
  for (const label of [
    "Open plan in side panel",
    "Copy plan",
    "More plan actions",
  ])
    assert.match(markup, new RegExp(`aria-label="${label}"`));
  assert.match(markup, />Copy plan file path</);
  assert.match(markup, />Open in panel</);
});

test("the Delivery Plan's text above its first step reads under Steps, before the steps", () => {
  disclosure.open = false;
  const markup = render({
    plan: {
      ...plan,
      markdown: markdown.replace(
        "## Delivery Plan\n",
        "## Delivery Plan\nRun these against staging only.\n\n",
      ),
    },
    current: true,
  });
  assert.match(
    markup,
    />Steps<\/h3>[\s\S]*Run these against staging only\.[\s\S]*Parse arguments/,
  );
});

test("a plan without stages or a known version shows only what it has", () => {
  disclosure.open = false;
  const markup = render({
    plan: { ...plan, markdown: "Just a note.", path: "" },
    version: null,
    current: true,
  });
  assert.doesNotMatch(markup, /version </);
  assert.doesNotMatch(markup, /steps ·|names \d/);
  assert.doesNotMatch(markup, />Steps</);
  assert.doesNotMatch(markup, /More plan actions/);
  assert.match(markup, /Just a note\./);
});

test("the turn's actions sit with the card's own buttons", () => {
  disclosure.open = false;
  const markup = render({
    plan,
    current: true,
    actions: React.createElement("button", {
      type: "button",
      "data-turn-action": true,
    }),
  });
  assert.match(markup, />Open in panel<\/button>[\s\S]*data-turn-action/);
});

test("historical plans are one line that opens to the full plan", () => {
  const record = { ...plan, status: "completed" as const };
  disclosure.open = false;
  const closed = render({ plan: record });
  assert.match(closed, /data-testid="coding-historical-plan"/);
  assert.match(closed, /data-plan-view="collapsed"/);
  assert.match(closed, /aria-expanded="false"/);
  assert.equal(status(closed), "Done");
  assert.match(closed, />Word count CLI<\/span>/);
  assert.doesNotMatch(closed, /data-markdown/);
  assert.doesNotMatch(closed, /Copy plan/);

  disclosure.open = true;
  const open = render({ plan: record });
  assert.match(open, /data-plan-view="full"/);
  assert.match(open, /aria-expanded="true"/);
  const controls = open.match(/aria-controls="([^"]+)"/)?.[1];
  assert.ok(controls && open.includes(`id="${controls}"`));
  assert.match(open, /PLAN_TAIL/);
  // Inspection only: the disclosure and copy, never plan decisions.
  assert.equal(open.match(/<button/g)?.length, 2);
  assert.doesNotMatch(open, />(Implement|Keep planning)</);
});

test("plans without recorded text or with clipped text say so", () => {
  disclosure.open = true;
  const empty = render({ plan: { ...plan, markdown: "" }, current: true });
  assert.match(empty, /didn&#x27;t record the plan text/);
  assert.doesNotMatch(empty, /Copy plan"/);
  assert.match(
    render({ plan: { ...plan, clipped: true }, current: true }),
    /Plan clipped/,
  );
});

test("the preview is bounded by the viewport and only folds meaningful overflow", () => {
  assert.equal(preview.planPreviewLimit(1000), 380);
  assert.equal(preview.planPreviewLimit(844), 380);
  assert.equal(preview.planPreviewLimit(600), 270);
  assert.equal(preview.planPreviewLimit(300), 200);
  const limit = preview.planPreviewLimit(844);
  assert.equal(
    preview.planOverflows(limit + preview.planPreviewSlack, limit),
    false,
  );
  assert.equal(
    preview.planOverflows(limit + preview.planPreviewSlack + 1, limit),
    true,
  );
});

test("a finished current plan is a one-line record, not the whole document again", () => {
  disclosure.open = false;
  for (const lifecycle of ["completed", "abandoned"] as const) {
    const markup = render({
      plan: { ...plan, status: lifecycle },
      current: true,
    });
    assert.match(markup, /data-testid="coding-historical-plan"/);
    assert.doesNotMatch(markup, /data-testid="coding-current-plan"/);
    assert.doesNotMatch(markup, /data-markdown/);
    assert.equal(
      status(markup),
      lifecycle === "completed" ? "Done" : "Abandoned",
    );
  }
  // An implementing plan is still the current document.
  assert.match(
    render({ plan: { ...plan, status: "implementing" }, current: true }),
    /data-testid="coding-current-plan"/,
  );
});

test("a saved plan is ready for review while current, and a saved record otherwise", () => {
  disclosure.open = false;
  const saved = { ...plan, status: "saved_stopped" as const };
  assert.equal(status(render({ plan: saved, current: true })), "Ready for review");
  assert.equal(status(render({ plan: saved })), "Saved");
});

test("a superseded revision reads as revised and never as the current plan", () => {
  disclosure.open = false;
  const markup = render({ plan, version: 1, current: true, superseded: true });
  assert.match(markup, /data-testid="coding-historical-plan"/);
  assert.match(markup, /data-plan-superseded="true"/);
  assert.equal(status(markup), "Revised");
  assert.match(markup, /version <\/span>v1/);
});

test("a plan handed to another chat says where it is being implemented and opens that chat", () => {
  const markup = render({
    plan: { ...plan, status: "saved_stopped", implemented_in: "fresh" },
    current: true,
  });
  assert.equal(status(markup), "Implementing in another chat");
  assert.match(markup, />Open Word count CLI</);
  const unnamed = render({
    plan: { ...plan, status: "saved_stopped", implemented_in: "unlisted" },
    current: true,
  });
  assert.match(unnamed, />Open that chat</);
});
