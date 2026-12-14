// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  availableCommitActions,
  runCommitAction,
} from "../src/features/coding/commit-actions.ts";

const can = (overrides = {}) => ({
  commit: true,
  amend: true,
  push: true,
  pull_request: true,
  ...overrides,
});
const labels = (capabilities: ReturnType<typeof can> | null) =>
  availableCommitActions(capabilities).map((action) => action.label);

test("the commit menu offers only what Git says would succeed", () => {
  assert.deepEqual(labels(can()), [
    "Commit",
    "Commit and push",
    "Commit and open PR",
    "Amend last commit",
  ]);
  assert.deepEqual(
    labels(can({ push: false, pull_request: false, amend: false })),
    ["Commit"],
  );
  assert.deepEqual(labels(can({ pull_request: false })), [
    "Commit",
    "Commit and push",
    "Amend last commit",
  ]);
  assert.deepEqual(labels(can({ commit: false })), ["Amend last commit"]);
  assert.deepEqual(labels(can({ commit: false, amend: false })), []);
  assert.deepEqual(labels(null), []);
});

test("commit and open PR stops at the first refusal and returns its message", async () => {
  const calls: string[] = [];
  const client = {
    async commit() {
      calls.push("commit");
      return { ok: true as const, branch: "b", head: "h" };
    },
    async push() {
      calls.push("push");
      return {
        ok: false as const,
        code: "push_rejected",
        message: "The remote has newer commits.",
      };
    },
    async pullRequest() {
      calls.push("pull_request");
      return {
        ok: true as const,
        url: "https://example.test/pr/1",
        base: "main",
      };
    },
    async amend() {
      calls.push("amend");
      return { ok: true as const, branch: "b", head: "h" };
    },
  };
  const action = availableCommitActions(can()).find(
    (a) => a.id === "commit_pull_request",
  );
  assert.ok(action);
  const message = { title: "Resume downloads", body: "" };
  assert.deepEqual(await runCommitAction(action, client, message), {
    ok: false,
    code: "push_rejected",
    message: "The remote has newer commits.",
  });
  assert.deepEqual(calls, ["commit", "push"]);
  client.push = async () => {
    calls.push("push");
    return { ok: true, branch: "b", remote: "origin" } as never;
  };
  calls.length = 0;
  assert.deepEqual(await runCommitAction(action, client, message), {
    ok: true,
    url: "https://example.test/pr/1",
  });
  assert.deepEqual(calls, ["commit", "push", "pull_request"]);
});
