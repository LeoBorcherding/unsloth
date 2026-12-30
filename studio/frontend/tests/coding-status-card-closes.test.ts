// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import * as format from "../src/features/coding/format.ts";
import * as goalModule from "../src/features/coding/goal.ts";
import * as subagent from "../src/features/coding/subagent.ts";
import * as workspaceModel from "../src/features/coding/workspace-model.ts";
import { runState } from "./helpers/coding-fixtures.ts";
import { type Props, jsxRuntime, open, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

class Target {
  inside: string;
  constructor(inside: string) {
    this.inside = inside;
  }
  closest(selector: string) {
    return selector === this.inside ? this : null;
  }
}

async function card(roomy: boolean) {
  const listeners = new Set<(event: { target: unknown }) => void>();
  Object.assign(globalThis, {
    Element: Target,
    document: {
      addEventListener: (type: string, run: () => void) => type === "pointerdown" && listeners.add(run),
      removeEventListener: (_type: string, run: () => void) => listeners.delete(run),
    },
  });
  const icon = () => null;
  const { StatusCard } = loadWithStubs<{ StatusCard: (props: Props) => unknown }>(
    new URL("../src/features/coding/status-card.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/components/ui/hover-card": { HoverCard: "div", HoverCardTrigger: "div", HoverCardContent: "div" },
      "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
      "lucide-react": new Proxy({}, { get: () => icon }),
      zustand: { create: () => zustandCreate },
      "zustand/middleware": { persist: (store: unknown) => store },
      "./approval": {},
      "./commit-box": { CommitMenu: "div" },
      "./format": format,
      "./goal": goalModule,
      "./panel-controller": { useCodingPanel: () => ({ shown: null, git: null, commitActions: [], open() {} }) },
      "./status-background": { BackgroundSection: icon, StillRunningRows: icon, useBackgroundTerminals: () => null },
      "./subagent": subagent,
      "./subagent-card": { useElapsed: (reported: number | null) => reported },
      "./ui": { DiffCount: icon, PillButton: "button", StatusIcon: icon },
      "./workspace-model": workspaceModel,
    },
  );
  const prompt = { used_prompt_tokens: 500, confirmed_prompt_tokens: 500, estimated_tail_tokens: 0, provider_confirmed: true };
  const state = runState({}, { usage: { stale: false, context_window: 1000, prompt_tokens: prompt } });
  const run = { childView: { subscribe: () => () => {}, getSnapshot: () => ({ attempts: [] }) } };
  const view = open(StatusCard, () => ({ state, run, roomy }));
  await view.settle();
  view.find("button", { "aria-label": "Show workspace details" })[0].props.onClick();
  await view.settle();
  const shown = () => view.find("section", { "data-testid": "coding-status-card" })[0];
  assert.ok(shown(), "the card opens");
  return {
    shown,
    press: async (inside: string) => {
      for (const listener of listeners) listener({ target: new Target(inside) });
      await view.settle();
    },
    escape: async (within: boolean) => {
      shown().props.onKeyDown?.({
        key: "Escape",
        target: {},
        currentTarget: { contains: () => within },
        stopPropagation() {},
      });
      await view.settle();
    },
  };
}

test("a status card over the chat closes on a press on the chat, not on the message box", async () => {
  const over = await card(false);
  await over.press("[data-composer]");
  assert.ok(over.shown());
  await over.press("[data-coding-transcript]");
  assert.equal(over.shown(), undefined);
});

test("Escape closes a status card over the chat, unless it closes a menu the card opened", async () => {
  const over = await card(false);
  await over.escape(false);
  assert.ok(over.shown());
  await over.escape(true);
  assert.equal(over.shown(), undefined);
});

test("a status card pinned beside the chat stays", async () => {
  const beside = await card(true);
  await beside.press("[data-coding-transcript]");
  await beside.escape(true);
  assert.ok(beside.shown());
});
