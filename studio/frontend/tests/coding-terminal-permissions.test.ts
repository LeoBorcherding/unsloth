// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { toast } from "sonner";
import type { PermissionMode } from "../src/features/chat/stores/chat-runtime-store";
import type { RunApi } from "../src/features/coding/run-types.ts";
import { changePermissions, createTerminalPermissions, type TerminalPermissions } from "../src/features/coding/terminal-permissions.ts";

type Reply = { conversation_id: string; mode: PermissionMode | null; edits?: "ask" | "allow" };
/** Replies name the terminal mode; edits default to allowed with no grant. */
function harness(read: (id: string, mode?: PermissionMode) => Promise<Reply>) {
  const history: TerminalPermissions[] = [];
  const api: Pick<RunApi, "permissions"> = {
    async permissions(id, change) {
      const reply = await read(id, change?.terminal);
      const known = reply.mode !== null;
      return {
        conversation_id: reply.conversation_id,
        terminal: reply.mode,
        edits: known ? reply.edits ?? "allow" : null,
        allow_edits_until_goal_ends: known ? false : null,
      };
    },
  };
  const client = createTerminalPermissions("this-project", api, (state) => history.push(state));
  return { history, client, api };
}

test("a missing plugin contributes no picker and cannot accept a landing choice", async () => {
  const h = harness(async (id) => ({ conversation_id: id, mode: null }));
  await h.client.refresh();
  assert.deepEqual(h.history, [{ kind: "unavailable" }]);
  await assert.rejects(changePermissions("this-project", h.api, { terminal: "ask" }), /unavailable/);
});

test("a lost response reads back Full access without granting it twice", async () => {
  const calls: (PermissionMode | undefined)[] = [];
  let remote: PermissionMode = "ask";
  const h = harness(async (id, mode) => {
    calls.push(mode);
    if (mode) {
      remote = mode;
      throw new Error("connection closed after native admission");
    }
    return { conversation_id: id, mode: remote };
  });
  await h.client.refresh();
  await assert.rejects(h.client.change({ terminal: "full" }), /connection closed/);
  assert.deepEqual(calls, [undefined, "full", undefined]);
  assert.deepEqual(h.history.at(-1), { kind: "ready", permissions: { terminal: "full", edits: "allow", allowEditsUntilGoalEnds: false } });
});

test("a late status read cannot conceal an acknowledged change", async () => {
  let release!: () => void;
  const delayed = new Promise<void>((resolve) => { release = resolve; });
  let reads = 0;
  const h = harness(async (id, mode) => {
    if (!mode && ++reads === 2) await delayed;
    return { conversation_id: id, mode: mode ?? "auto" };
  });
  await h.client.refresh();
  const stale = h.client.refresh();
  assert.equal(stale, h.client.refresh(), "concurrent reads are coalesced");
  await h.client.change({ terminal: "full" });
  release();
  await stale;
  assert.deepEqual(h.history.at(-1), { kind: "ready", permissions: { terminal: "full", edits: "allow", allowEditsUntilGoalEnds: false } });
});

test("a landing choice requires the requested mode on the intended conversation", async () => {
  const different = harness(async () => ({ conversation_id: "other-project", mode: "ask" }));
  await assert.rejects(changePermissions("this-project", different.api, { terminal: "ask" }), /different chat/);
  const wrong = harness(async (id) => ({ conversation_id: id, mode: "full" }));
  await assert.rejects(changePermissions("this-project", wrong.api, { terminal: "ask" }), /did not take effect/);
});

test("an unseen change to Full access is shown before the next prompt can run", async () => {
  let remote: PermissionMode = "auto";
  const h = harness(async (id) => ({ conversation_id: id, mode: remote }));
  await h.client.refresh();
  remote = "full";
  await assert.rejects(h.client.verifyBeforeSend(), /changed in another tab/);
  assert.deepEqual(h.history.at(-1), { kind: "ready", permissions: { terminal: "full", edits: "allow", allowEditsUntilGoalEnds: false } });
  await h.client.verifyBeforeSend();
});

test("Send waits for the first read and surfaces previously unseen Full access", async () => {
  let release!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  let reads = 0;
  const h = harness(async id => {
    reads++;
    await pending;
    return { conversation_id: id, mode: "full" };
  });
  const loading = h.client.refresh();
  const sending = h.client.verifyBeforeSend();
  release();
  await loading;
  await assert.rejects(sending, /Full access is enabled/);
  assert.equal(reads, 1);
  assert.deepEqual(h.history.at(-1), { kind: "ready", permissions: { terminal: "full", edits: "allow", allowEditsUntilGoalEnds: false } });
});

test("an initial failed read stays unverified until a successful read", async () => {
  let failed = true;
  const h = harness(async id => {
    if (failed) throw new Error("connection lost");
    return { conversation_id: id, mode: null };
  });
  await h.client.refresh();
  await assert.rejects(h.client.verifyBeforeSend(), /Check terminal permissions/);
  assert.deepEqual(h.history.at(-1), { kind: "unknown" });
  failed = false;
  await h.client.verifyBeforeSend();
  assert.deepEqual(h.history.at(-1), { kind: "unavailable" });
});

test("asking before edits takes effect only when the plugin reads it back", async () => {
  let edits: "ask" | "allow" = "allow";
  const sent: unknown[] = [];
  const api: Pick<RunApi, "permissions"> = {
    async permissions(id, change) {
      sent.push(change);
      if (change?.edits) edits = change.edits;
      return { conversation_id: id, terminal: "auto", edits, allow_edits_until_goal_ends: false };
    },
  };
  const history: TerminalPermissions[] = [];
  const client = createTerminalPermissions("this-project", api, (state) => history.push(state));
  await client.refresh();
  await client.change({ edits: "ask" });
  assert.deepEqual(sent, [undefined, { edits: "ask" }]);
  assert.deepEqual(history.at(-1), {
    kind: "ready",
    permissions: { terminal: "auto", edits: "ask", allowEditsUntilGoalEnds: false },
  });
  const ignored: Pick<RunApi, "permissions"> = {
    permissions: async (id) => ({ conversation_id: id, terminal: "auto", edits: "allow", allow_edits_until_goal_ends: false }),
  };
  await assert.rejects(
    changePermissions("this-project", ignored, { allow_edits_until_goal_ends: true }),
    /did not take effect/,
  );
});

test("a notice from the plugin is shown to the person once", async () => {
  const notice = "This conversation's saved permissions could not be read, so the defaults are in use.";
  let replies = 0;
  const api: Pick<RunApi, "permissions"> = {
    async permissions(id) {
      replies += 1;
      return {
        conversation_id: id,
        terminal: "auto",
        edits: "allow",
        allow_edits_until_goal_ends: false,
        ...(replies === 1 ? { notice } : {}),
      };
    },
  };
  const client = createTerminalPermissions("this-project", api, () => undefined);
  await client.refresh();
  await client.refresh();
  const shown = toast.getHistory().filter((item) => "title" in item && item.title === notice);
  assert.equal(shown.length, 1);
});
