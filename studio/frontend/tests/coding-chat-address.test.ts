// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  addressStep,
  firstAgreed,
} from "../src/features/coding/chat-address.ts";

/** Runs steps the way the page does until the address and the open chat agree. */
function settle(
  initialAddress: string | null,
  initialOpen: string | null,
  initialAgreed: string | null,
) {
  let address = initialAddress;
  let open = initialOpen;
  let agreed = initialAgreed;
  const steps = [];
  for (
    let step = addressStep(address, open, agreed);
    step;
    step = addressStep(address, open, agreed)
  ) {
    steps.push(step);
    if (step.kind === "open") open = step.id;
    if (step.kind === "new") open = null;
    if (step.kind === "record") address = step.id;
    agreed =
      step.kind === "open" ? step.id : step.kind === "new" ? null : step.id;
  }
  return { steps, address, open };
}

test("a reload or a pasted link opens the chat its address names", () => {
  assert.deepEqual(settle("c1", null, firstAgreed("c1", null)), {
    steps: [{ kind: "open", id: "c1" }],
    address: "c1",
    open: "c1",
  });
  assert.deepEqual(settle("c2", "c1", firstAgreed("c2", "c1")).open, "c2");
});

test("coming back to a bare address keeps the open chat and writes it in", () => {
  assert.deepEqual(settle(null, "c1", firstAgreed(null, "c1")), {
    steps: [{ kind: "record", id: "c1" }],
    address: "c1",
    open: "c1",
  });
});

test("opening a chat records it; Back and Forward follow the address", () => {
  assert.deepEqual(settle("c1", "c2", "c1").steps, [
    { kind: "record", id: "c2" },
  ]);
  assert.deepEqual(settle("c1", "c2", "c2").steps, [
    { kind: "open", id: "c1" },
  ]);
  assert.deepEqual(settle(null, "c2", "c2").steps, [{ kind: "new" }]);
  assert.deepEqual(settle("c1", null, null).steps, [
    { kind: "open", id: "c1" },
  ]);
  assert.deepEqual(settle(null, null, "c1").steps, [{ kind: "new" }]);
  assert.equal(addressStep("c1", "c1", "c1"), null);
});
