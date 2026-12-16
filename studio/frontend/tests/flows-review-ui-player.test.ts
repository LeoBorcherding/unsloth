// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { mock } from "node:test";

import type { FlowNode } from "../src/features/flows/types.ts";
import {
  doc,
  flushMicrotasks,
  learningRecipe,
  readFlowsSrc,
  recipeGroup,
  storyFixture,
} from "./helpers/flows.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const { applyConfigPatch, columnNode, commitStudioEdit, studioView } = await import(
  "../src/features/flows/recipe/recipe-adapter.ts"
);
const { COLUMN_BLOCKS, columnBlock, columnFacts } = await import(
  "../src/features/flows/recipe/recipe-kinds.ts"
);
const { getBlockDefinition } = await import("../src/features/recipe-studio/blocks/definitions.ts");
const { useDocStore } = await import("../src/features/flows/stores/doc-store.ts");
const { insertStarterRecipe } = await import("../src/features/flows/recipe/recipe-actions.ts");
const { hubSeedInspect } = await import("../src/features/flows/recipe/recipe-group-actions.ts");
const L = await import("../src/features/flows/player/story/lookahead.ts");
const R = await import("../src/features/flows/player/story/reducer.ts");

type Obj = Record<string, unknown>;
const column = (n: FlowNode) => n.params.column as Obj;

function photos() {
  const payload = learningRecipe("product-photos.json");
  payload.recipe.processors = [{ processor_type: "drop_columns", name: "hide", column_names: ["photo"] }];
  const { group, nodes } = recipeGroup(payload);
  const view = studioView(group, nodes);
  const photo = nodes.find((n) => column(n).name === "photo");
  assert.ok(photo);
  const id = view.byNode[photo.id];
  assert.equal(view.configs[id]?.kind, "image");
  return { group, nodes, view, photo, id };
}

test("an AI image column's prompt edit lands on its node", () => {
  const { group, nodes, view, photo, id } = photos();
  const edit = commitStudioEdit(group, nodes, view, applyConfigPatch(view.configs, id, { prompt: "A {{ subject }} on a desk" } as never));
  assert.equal(edit.group, null, "a column edit is not a recipe-level change");
  assert.equal(edit.nodes.length, 1);
  assert.equal(edit.nodes[0].id, photo.id);
  assert.deepEqual(JSON.parse(JSON.stringify(column(edit.nodes[0]))), {
    ...column(photo),
    prompt: "A {{ subject }} on a desk",
  });
});

test("renaming an AI image column renames its node and the processors naming it", () => {
  const { group, nodes, view, id } = photos();
  const edit = commitStudioEdit(group, nodes, view, applyConfigPatch(view.configs, id, { name: "picture" } as never));
  const renamed = edit.nodes.find((n) => column(n).name === "picture");
  assert.ok(renamed);
  assert.equal(renamed.label, "picture");
  const drops = (edit.group?.config?.processors as Obj[]).find((p) => p.name === "hide");
  assert.deepEqual(drops?.column_names, ["picture"]);
});

test("AI image is a column block Flows can add and label", () => {
  assert.ok(COLUMN_BLOCKS.some((b) => b.kind === "llm" && b.type === "image"));
  const photo = { column_type: "image", name: "photo", model_alias: "image_model", prompt: "x" };
  assert.equal(columnBlock(photo).label, "AI image");
  assert.deepEqual(columnFacts(photo).fields, [{ label: "Model", value: "image_model" }]);
  const config = getBlockDefinition("llm", "image")?.createConfig("c1", []);
  assert.ok(config);
  const added = columnNode(config, { c1: config }, "recipe", [0, 0], "n1");
  assert.equal(added && column(added).column_type, "image");
});

test("a starter recipe is one undo step", () => {
  useDocStore.getState().load(doc([]));
  insertStarterRecipe([0, 0], { rows: 5 });
  const placed = useDocStore.getState().graph;
  assert.ok(placed.edgeOrder.length > 0, "the starter has its topic wire");
  useDocStore.getState().undo();
  const after = useDocStore.getState().graph;
  assert.deepEqual([after.groupOrder, after.nodeOrder, after.edgeOrder], [[], [], []]);
});

test("a blank Hub split checks as train, as the run reads it", () => {
  assert.equal(hubSeedInspect({ path: "org/data", split: "" }).split, "train");
  assert.equal(hubSeedInspect({ path: "org/data", split: "test" }).split, "test");
});

// Player API with authFetch stubbed.

type Reply = Response | Error;
let replies: Reply[] = [];
const calls: { url: string; method: string }[] = [];
const api = loadWithStubs<typeof import("../src/features/flows/player/player-api.ts")>(
  new URL("../src/features/flows/player/player-api.ts", import.meta.url),
  {
    "@/features/auth/api": {
      authFetch: async (url: string, init?: RequestInit) => {
        calls.push({ url, method: init?.method ?? "GET" });
        if (init?.signal?.aborted) throw new DOMException("aborted", "AbortError");
        if (url.endsWith("/cancel")) return Response.json({ status: "cancelling" });
        const next = replies.shift();
        if (!next) throw new Error(`no reply for ${url}`);
        if (next instanceof Error) throw next;
        return next;
      },
    },
    "@/lib/format-fastapi-error": { formatFastApiDetail: (d: unknown) => String(d ?? "") },
    "@/lib/sse-json-events": { readSseJsonEvents: () => undefined },
    "../media-url": { isStudioMediaUrl: () => false },
  },
);

const status = (s: string) => Response.json({ run: { status: s } });
const flowAndRun = () => [Response.json({ doc: doc([]) }), Response.json({ run_id: "r1" })];

/** Runs `job` with timers faked, advancing the reroll's poll sleeps until it settles. */
async function withTimers<T>(job: () => Promise<T>, signal?: () => void): Promise<T> {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    let done = false;
    const result = job().finally(() => {
      done = true;
    });
    result.catch(() => undefined);
    for (let i = 0; i < 20 && !done; i++) {
      await flushMicrotasks();
      if (i === 2) signal?.();
      mock.timers.tick(1500);
    }
    await flushMicrotasks();
    return await result;
  } finally {
    mock.timers.reset();
  }
}

test("a reroll rides out a status read that fails once", async () => {
  calls.length = 0;
  replies = [...flowAndRun(), new Response("{}", { status: 503 }), new TypeError("network"), status("running"), status("completed")];
  const seen: string[] = [];
  await withTimers(() => api.playerApi.reroll("f", 1, (s) => seen.push(s)));
  assert.deepEqual(seen, ["running", "completed"]);
});

test("a reroll gives up on a status read that will not change", async () => {
  replies = [...flowAndRun(), new Response('{"detail":"gone"}', { status: 404 })];
  await assert.rejects(withTimers(() => api.playerApi.reroll("f", 1)), /gone/);
});

test("cancelling a reroll stops polling and cancels the server run", async () => {
  calls.length = 0;
  replies = [...flowAndRun(), ...Array.from({ length: 20 }, () => status("running"))];
  const ctl = new AbortController();
  await assert.rejects(
    withTimers(() => api.playerApi.reroll("f", 1, undefined, ctl.signal), () => ctl.abort()),
    { name: "AbortError" },
  );
  assert.deepEqual(calls.at(-1), { url: "/api/flows/runs/r1/cancel", method: "POST" });
  const polls = calls.filter((c) => c.url === "/api/flows/runs/r1").length;
  assert.ok(polls <= 2, `stopped polling (${polls} reads)`);
});

test("evicting the media cache never revokes a URL still loading", async () => {
  const revoked: string[] = [];
  let made = 0;
  const create = mock.method(URL, "createObjectURL", () => `blob:${made++}`);
  const revoke = mock.method(URL, "revokeObjectURL", (u: string) => revoked.push(u));
  try {
    api.clearMediaUrls();
    let release: (b: Blob) => void = () => undefined;
    const slow = new Promise<Blob>((r) => {
      release = r;
    });
    const player = { mediaBlob: (m: { ref: string }) => (m.ref === "image:slow" ? slow : Promise.resolve(new Blob())) };
    const first = api.mediaObjectUrl(player as never, { ref: "image:slow" } as never);
    for (let i = 0; i < 96; i++) await api.mediaObjectUrl(player as never, { ref: `image:${i}` } as never);
    release(new Blob());
    const url = await first;
    await flushMicrotasks();
    assert.ok(!revoked.includes(url), "the waiting caller's URL is live");
    assert.deepEqual(revoked, ["blob:0"], "the oldest settled URL went instead");
  } finally {
    create.mock.restore();
    revoke.mock.restore();
    api.clearMediaUrls();
  }
});

test("a failed media load does not drop a newer entry for the same media", async () => {
  let loads = 0;
  let fail: (e: Error) => void = () => undefined;
  const player = {
    mediaBlob: () => {
      loads++;
      return loads === 1
        ? new Promise<Blob>((_, reject) => {
            fail = reject;
          })
        : new Promise<Blob>(() => undefined);
    },
  };
  const media = { ref: "image:a" } as never;
  api.clearMediaUrls();
  api.mediaObjectUrl(player as never, media).catch(() => undefined);
  api.clearMediaUrls();
  api.mediaObjectUrl(player as never, media);
  fail(new Error("dropped"));
  await flushMicrotasks();
  api.mediaObjectUrl(player as never, media);
  assert.equal(loads, 2, "the newer load is still the cached one");
  api.clearMediaUrls();
});

// Story lanes.

test("aborting the lanes cancels running and queued calls, and new calls start at once", async () => {
  const lanes = new L.Lanes();
  const signals: AbortSignal[] = [];
  const running = lanes.run("art", (signal) => {
    signals.push(signal);
    // Settles only when cancelled, as a fetch does.
    return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
  });
  let queuedRan = false;
  const queued = lanes.run("art", async () => {
    queuedRan = true;
  });
  await flushMicrotasks();
  lanes.abort();
  assert.ok(signals[0].aborted, "the running call is cancelled");
  await assert.rejects(running);
  await assert.rejects(queued, { name: "AbortError" });
  assert.equal(queuedRan, false, "the queued call never started");
  let fresh = false;
  await lanes.run("art", async (signal) => {
    fresh = !signal.aborted;
  });
  assert.ok(fresh, "a call after the abort runs");
});

test("art is wanted for the scene on screen and the next ones, this playthrough only", () => {
  const m = storyFixture<import("../src/features/flows/types.ts").StoryManifest>("lantern-picnic");
  const s = R.initialState(m, 1);
  const next = R.nextSceneIds(m, s, s.sceneId);
  assert.ok(next.length > 0);
  assert.ok(L.artStillWanted(m, s, s.sceneId, s.rev));
  assert.ok(L.artStillWanted(m, s, next[0], s.rev));
  const far = m.scenes.find((x) => x.id !== s.sceneId && !next.includes(x.id));
  assert.ok(far);
  assert.equal(L.artStillWanted(m, s, far.id, s.rev), false, "a scene skipped past is not painted");
  assert.equal(L.artStillWanted(m, s, s.sceneId, s.rev + 1), false);
});

test("the story player cancels its calls on unmount, Play again and load", () => {
  const src = readFlowsSrc("player/story/story-player.tsx");
  assert.equal(src.match(/\.abort\(\)/g)?.length, 3);
  assert.match(src, /api\.invoke\(flowId, artEntry, \{ prompt \}, \{ rev, signal \}\)/);
  assert.match(src, /\{ rev, signal \},/);
  assert.match(src, /1-9 to choose/);
  const page = readFlowsSrc("player/flow-player-page.tsx");
  assert.match(page, /run\.signal,\n\s*\);/);
  assert.match(page, /rerollRun\.current\?\.abort\(\)/);
});
