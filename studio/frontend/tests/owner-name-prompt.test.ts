// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";

const url = new URL(
  "../src/features/settings/components/owner-name-prompt.tsx",
  import.meta.url,
);
const tick = () => new Promise<void>((resolve) => setImmediate(resolve));
const named = (names: string[]) => Object.fromEntries(names.map((name) => [name, name]));
function find(node: unknown, type: string): StubElement | undefined {
  if (Array.isArray(node)) return node.map((child) => find(child, type)).find(Boolean);
  if (!node || typeof node !== "object" || !("props" in node)) return undefined;
  const element = node as StubElement;
  return element.type === type ? element : find(element.props.children, type);
}

type Options = { owner?: boolean; mode?: string; suggested?: string | null };
async function prompt(
  save: (name: string, onlyIfUnnamed: boolean) => Promise<string>,
  { owner = true, mode = "multi", suggested = "calm-fox-1000" }: Options = {},
) {
  const states: unknown[] = [];
  const effects: (() => void)[] = [];
  const toasts: string[] = [];
  let cursor = 0;
  let asked = 0;
  const { OwnerNamePrompt } = loadWithStubs<{ OwnerNamePrompt: () => StubElement }>(url, {
    "react/jsx-runtime": stubJsxRuntime(),
    react: {
      useState: (initial: unknown) => {
        const index = cursor++;
        if (!(index in states)) states[index] = initial;
        return [
          states[index],
          (value: unknown) => {
            states[index] = value;
          },
        ];
      },
      useEffect: (effect: () => void) => effects.push(effect),
    },
    "@/components/ui/button": named(["Button"]),
    "@/components/ui/dialog": named([
      "Dialog",
      "DialogContent",
      "DialogDescription",
      "DialogFooter",
      "DialogHeader",
      "DialogTitle",
    ]),
    "@/components/ui/input": named(["Input"]),
    "@/features/auth": { useIsAccountOwner: () => owner, useLoginMode: () => mode },
    "@/i18n": {
      useT: () => (key: string, values?: { username: string }) => values?.username ?? key,
    },
    "@/lib/toast": { toast: { success: (text: string) => toasts.push(text) } },
    "../api/accounts": {
      fetchSuggestedOwnerName: async () => {
        asked++;
        return suggested;
      },
      setOwnerLoginAlias: save,
    },
  });
  const render = () => {
    cursor = 0;
    return OwnerNamePrompt();
  };
  render();
  for (const effect of effects.splice(0)) effect();
  await tick();
  return {
    toasts,
    asked: () => asked,
    open: () => render().props.open,
    value: () => find(render(), "Input")?.props.value,
    close: () => (render().props.onOpenChange as (open: boolean) => void)(false),
    type: (value: string) =>
      (find(render(), "Input")?.props.onChange as (event: unknown) => void)({ target: { value } }),
    submit: async () => {
      (find(render(), "form")?.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
      await tick();
    },
  };
}

test("an owner still called unsloth picks a name before the popup closes", async () => {
  const saved: unknown[] = [];
  const ui = await prompt(async (...sent) => {
    saved.push(sent);
    return "riley";
  });
  assert.equal(ui.value(), "calm-fox-1000");
  ui.close();
  assert.equal(ui.open(), true);
  ui.type("Riley");
  await ui.submit();
  assert.deepEqual(saved, [["Riley", true]]);
  assert.equal(ui.open(), false);
});

test("the popup tells the owner which name won when another tab saved one first", async () => {
  const ui = await prompt(async () => "riley");
  await ui.submit();
  assert.equal(ui.open(), false);
  assert.deepEqual(ui.toasts, ["riley"]);
});

test("a failed save lets the owner past the popup", async () => {
  const ui = await prompt(async () => {
    throw new Error("Username is unavailable");
  });
  await ui.submit();
  assert.equal(ui.open(), true);
  ui.close();
  assert.equal(ui.open(), false);
});

test("nobody but an unnamed owner sharing the installation sees the popup", async () => {
  const save = async () => "riley";
  for (const options of [{ owner: false }, { mode: "single" }]) {
    const ui = await prompt(save, options);
    assert.equal(ui.asked(), 0);
    assert.equal(ui.open(), false);
  }
  assert.equal((await prompt(save, { suggested: null })).open(), false);
});
