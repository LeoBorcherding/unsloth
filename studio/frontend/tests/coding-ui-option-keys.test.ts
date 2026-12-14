// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import { optionKeyAction } from "../src/features/coding/ui/option-keys.ts";

const press = (
  key: string,
  mods: Partial<
    Record<"metaKey" | "ctrlKey" | "altKey" | "shiftKey", boolean>
  > = {},
) => ({
  key,
  metaKey: false,
  ctrlKey: false,
  altKey: false,
  shiftKey: false,
  ...mods,
});

// Allow once, Always allow, Deny.
const approval = [{}, {}, { cancel: true }];
// Implement, Implement in a fresh chat, Keep planning: no cancel option.
const plan = [{}, {}, {}];

test("a digit chooses its option, counting from one", () => {
  assert.deepEqual(optionKeyAction(press("1"), approval, 0, false), {
    kind: "choose",
    index: 0,
    via: "digit",
  });
  assert.deepEqual(optionKeyAction(press("3"), approval, 0, false), {
    kind: "choose",
    index: 2,
    via: "digit",
  });
});

test("a digit past the last option, or zero, does nothing", () => {
  assert.equal(optionKeyAction(press("4"), approval, 0, false), null);
  assert.equal(optionKeyAction(press("9"), approval, 0, false), null);
  assert.equal(optionKeyAction(press("0"), approval, 0, false), null);
});

test("Enter chooses the selected option, including a preselected one", () => {
  assert.deepEqual(optionKeyAction(press("Enter"), approval, 0, false), {
    kind: "choose",
    index: 0,
    via: "enter",
  });
  // Destructive approvals preselect Deny.
  const destructive = [{}, { cancel: true }];
  assert.deepEqual(optionKeyAction(press("Enter"), destructive, 1, false), {
    kind: "choose",
    index: 1,
    via: "enter",
  });
  assert.equal(
    optionKeyAction(press("Enter", { shiftKey: true }), approval, 0, false),
    null,
  );
});

test("Esc chooses the cancel option, and does nothing without one", () => {
  assert.deepEqual(optionKeyAction(press("Escape"), approval, 0, false), {
    kind: "choose",
    index: 2,
    via: "escape",
  });
  assert.equal(optionKeyAction(press("Escape"), plan, 0, false), null);
});

test("the arrows move the selection and stop at either end", () => {
  assert.deepEqual(optionKeyAction(press("ArrowDown"), plan, 0, false), {
    kind: "select",
    index: 1,
  });
  assert.deepEqual(optionKeyAction(press("ArrowUp"), plan, 2, false), {
    kind: "select",
    index: 1,
  });
  assert.equal(optionKeyAction(press("ArrowDown"), plan, 2, false), null);
  assert.equal(optionKeyAction(press("ArrowUp"), plan, 0, false), null);
});

test("once the user has typed, every key belongs to the input", () => {
  for (const key of ["1", "Enter", "Escape", "ArrowDown"]) {
    assert.equal(optionKeyAction(press(key), approval, 0, true), null, key);
  }
});

test("shortcuts with a modifier are left to the app", () => {
  assert.equal(
    optionKeyAction(press("1", { metaKey: true }), approval, 0, false),
    null,
  );
  assert.equal(
    optionKeyAction(press("Enter", { ctrlKey: true }), approval, 0, false),
    null,
  );
  assert.equal(
    optionKeyAction(press("2", { altKey: true }), approval, 0, false),
    null,
  );
});
