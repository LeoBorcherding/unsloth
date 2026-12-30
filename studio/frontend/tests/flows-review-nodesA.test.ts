// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { evalExpr, ExprError } = await import("../src/features/flows/expr.ts");

const tooLong = (e: unknown) =>
  e instanceof ExprError && /text too long/.test(String(e));

test("a concat that would pass the cap is refused before it is built", () => {
  const big = "x".repeat(1_000_000);
  const args = new Array(9999).fill({ var: "s" });
  for (const op of ["concat", "+"])
    assert.throws(() => evalExpr({ op, args }, { s: big }), tooLong);
});

test("lower, upper and concat of a big list are capped like the engine", () => {
  const items = ["a".repeat(600_000), "b".repeat(600_000)];
  for (const op of ["lower", "upper", "concat"])
    assert.throws(
      () => evalExpr({ op, args: [{ var: "l" }] }, { l: items }),
      tooLong,
    );
  // An upper-cased text that grows past the cap ("ß" is "SS").
  assert.throws(
    () =>
      evalExpr(
        { op: "upper", args: [{ var: "s" }] },
        { s: "ß".repeat(600_000) },
      ),
    tooLong,
  );
});

test("the cap counts code points, as Python's len does", () => {
  const emoji = "\u{1F600}".repeat(1_000_000);
  assert.equal(
    (evalExpr({ op: "concat", args: [{ var: "s" }] }, { s: emoji }) as string)
      .length,
    2_000_000,
  );
  assert.throws(
    () => evalExpr({ op: "concat", args: [{ var: "s" }, "x"] }, { s: emoji }),
    tooLong,
  );
});
