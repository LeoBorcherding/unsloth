// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  pageLabel,
  typedAddress,
} from "../src/features/coding/browser-address.ts";

test("the go-to field opens typed addresses and dev server ports", () => {
  assert.deepEqual(typedAddress("localhost:5173"), {
    url: "http://localhost:5173",
    sure: true,
  });
  assert.deepEqual(typedAddress(" :5173/docs "), {
    url: "http://localhost:5173/docs",
    sure: true,
  });
  assert.deepEqual(typedAddress("http://127.0.0.1:8000/x"), {
    url: "http://127.0.0.1:8000/x",
    sure: true,
  });
  assert.deepEqual(typedAddress("unsloth.ai/docs"), {
    url: "https://unsloth.ai/docs",
    sure: false,
  });
});

test("the go-to field leaves searches and other schemes to files and agents", () => {
  assert.equal(typedAddress(""), null);
  assert.equal(typedAddress("test runner"), null);
  assert.equal(typedAddress("llama.cpp"), null);
  assert.equal(typedAddress("file:///etc/passwd"), null);
});

test("a browser tab is labelled by its dev server port or its site", () => {
  assert.equal(pageLabel("http://localhost:5173/"), ":5173");
  assert.equal(pageLabel("http://127.0.0.1:8000/a"), ":8000");
  assert.equal(pageLabel("http://localhost/"), "localhost");
  assert.equal(pageLabel("https://www.unsloth.ai/docs"), "unsloth.ai");
});
