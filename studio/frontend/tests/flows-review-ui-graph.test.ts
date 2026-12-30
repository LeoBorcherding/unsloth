// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { catalog, doc, edge, learningRecipe, node, specs } from "./helpers/flows.ts";
import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const api = await import("../src/features/flows/api.ts");
const { tensorAsHeatmap } = await import("../src/features/flows/editor/value-kinds.ts");
const { nearestOnPath } = await import("../src/features/flows/editor/wire-snap.ts");
const { routeWires } = await import("../src/features/flows/editor/wire-router.ts");
const { useDocStore, documentFromState, documentSignature, graphFromDocument } = await import(
  "../src/features/flows/stores/doc-store.ts"
);
const A = await import("../src/features/flows/editor/use-autosave.ts");
const { readSuperCards } = await import("../src/features/flows/editor/super-card-records.ts");
const { applySuperCards } = await import("../src/features/flows/editor/super-cards.ts");
const { combineSelection } = await import("../src/features/flows/editor/super-card-actions.ts");
const { RfDeriver } = await import("../src/features/flows/editor/derive-rf.ts");
const { useUiStore } = await import("../src/features/flows/stores/ui-store.ts");
const { useRuntimeStore } = await import("../src/features/flows/stores/runtime-store.ts");
const { replaceRef, jinjaScopes } = await import("../src/features/recipe-studio/utils/refs.ts");
const { columnReferences, withReference } = await import("../src/features/flows/recipe/recipe-columns.ts");
const { pollGuard } = await import("../src/features/flows/recipe/recipe-runs-state.ts");

test("a tensor whose shape its data doesn't fill draws no heatmap", () => {
  assert.equal(tensorAsHeatmap({ kind: "tensor", shape: [200, 200], data: [1, 2, 3] }), null);
  assert.equal(tensorAsHeatmap({ kind: "tensor", shape: [2, 2], data: [[1, 2], [3]] }), null);
  assert.equal(tensorAsHeatmap({ kind: "tensor", shape: [2.5, 2], data: [1, 2, 3, 4, 5] }), null);
  assert.deepEqual(tensorAsHeatmap({ kind: "tensor", shape: [2, 2], data: [[1, 2], [3, 4]] })?.values, [
    [1, 2],
    [3, 4],
  ]);
});

test("snapping to a zero-length wire returns its one point instead of looping", () => {
  let calls = 0;
  const at = (d: number) => {
    if (++calls > 10_000) throw new Error("nearestOnPath never stopped walking a 0-length path");
    return { x: d, y: 0 };
  };
  assert.deepEqual(nearestOnPath(0, at, { x: 5, y: 5 }), { x: 0, y: 0 });
});

function bigRecipe(columns: number, rows: number) {
  const card = (id: string, x: number, y: number) => ({ id, x, y, width: 260, height: 140 });
  const wire = (source: string, target: string) => ({
    id: `${source}->${target}`,
    source,
    target,
    sourceSide: "right" as const,
    targetSide: "left" as const,
    net: `${source}:right`,
  });
  const rects = [];
  const edges = [];
  for (let c = 0; c < columns; c += 1)
    for (let r = 0; r < rows; r += 1) rects.push(card(`n${c}-${r}`, c * 420, r * 220 + (c % 2) * 40));
  let seed = 7;
  const rand = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  for (let c = 0; c < columns - 1; c += 1)
    for (let r = 0; r < rows; r += 1) {
      const used = new Set<string>();
      for (let k = 0; k < (rand() < 0.4 ? 2 : 1); k += 1) {
        const target = `n${Math.min(columns - 1, c + 1 + Math.floor(rand() * 2))}-${Math.floor(rand() * rows)}`;
        if (used.has(target)) continue;
        used.add(target);
        edges.push(wire(`n${c}-${r}`, target));
      }
    }
  return { rects, edges };
}

test("the cell budget counts the grid the router really builds, not just card edges", () => {
  // This graph's grid is ~9k cells; the old estimate (card and port lines only) put it near 2.3k.
  const { rects, edges } = bigRecipe(10, 5);
  const shape = (budget: number) =>
    JSON.stringify([...routeWires(rects, edges, { cellBudget: budget }).routes].map(([k, r]) => [k, r.points]));
  const local = shape(1);
  assert.notEqual(shape(1e12), local, "the global and local grids route this graph differently");
  assert.equal(shape(5000), local, "a 5k budget is past this grid, so each wire goes local");
});

/** A promise plus its resolver, so the test decides when each step happens. */
function signal(): { promise: Promise<void>; resolve: () => void } {
  let resolve: () => void = () => undefined;
  const promise = new Promise<void>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

const ok = (body: { doc: unknown }, updatedAt: number) =>
  new Response(JSON.stringify({ id: "a", name: "A", doc: body.doc, updatedAt }), {
    status: 200,
    headers: { "content-type": "application/json" },
  });

test("Keep mine waits for any save in flight, and an edit during its PUT never conflicts with it", async () => {
  const { toast } = await import("sonner");
  const stored = { updatedAt: 9 };
  const statuses: number[] = [];
  const values: unknown[] = [];
  const held = signal();
  const keepPut = signal();
  let puts = 0;
  api.setFlowsTransport(async (_url, init) => {
    if (init?.method !== "PUT") return ok({ doc: null }, stored.updatedAt);
    const body = JSON.parse(String(init.body));
    puts += 1;
    if (puts === 2) {
      keepPut.resolve();
      await held.promise;
    }
    if (body.baseUpdatedAt !== stored.updatedAt) {
      statuses.push(409);
      return new Response(JSON.stringify({ detail: "conflict" }), { status: 409 });
    }
    statuses.push(200);
    stored.updatedAt += 1;
    values.push(body.doc.nodes[0].params.value);
    return ok(body, stored.updatedAt);
  });
  const value = (v: string) => {
    const d = doc([node("x", "input.text", [0, 0], { value: v })]);
    d.id = "a";
    return d;
  };
  try {
    useDocStore.getState().load(value("one"));
    A.beginSaveSession("a", 1, documentSignature(value("one")));
    useDocStore.getState().load(value("mine"));
    assert.equal(await A.flushSave(), false, "the first save conflicts");
    const conflict = toast.getToasts().find((t) => "title" in t && t.title === "This flow changed somewhere else");
    const keep = (conflict as { action?: { onClick: () => void } } | undefined)?.action;
    assert.ok(keep, "the conflict toast offers Keep mine");
    keep.onClick();
    await keepPut.promise;
    useDocStore.getState().load(value("later"));
    const flushing = A.flushSave();
    held.resolve();
    assert.equal(await flushing, true);
    assert.deepEqual(statuses, [409, 200, 200], "no second conflict against the user's own save");
    assert.deepEqual(values, ["mine", "later"]);
  } finally {
    A.endSaveSession();
    api.setFlowsTransport(null);
  }
});

test("closing the tab while a save is in flight still sends the newest edit, at once", async () => {
  const puts: RequestInit[] = [];
  const held = signal();
  api.setFlowsTransport(async (_url, init) => {
    puts.push(init ?? {});
    const body = JSON.parse(String(init?.body));
    if (puts.length === 1) await held.promise;
    return ok(body, 2 + puts.length);
  });
  const d = doc([node("x", "input.text", [0, 0], { value: "one" })]);
  d.id = "u";
  const edit = (v: string) => useDocStore.getState().load({ ...d, nodes: [node("x", "input.text", [0, 0], { value: v })] });
  try {
    useDocStore.getState().load(d);
    A.beginSaveSession("u", 1, documentSignature(d));
    edit("two");
    const flushing = A.flushSave();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(puts.length, 1, "the first save is on the wire");
    edit("three");
    A.saveOnUnload();
    assert.equal(puts.length, 2, "the unload save goes out now, not behind the one in flight");
    const body = JSON.parse(String(puts[1].body));
    assert.equal(puts[1].keepalive, true);
    assert.equal(body.doc.nodes[0].params.value, "three");
    assert.equal(body.baseUpdatedAt, null, "no base held here can match once the first PUT lands");
    held.resolve();
    await flushing;
  } finally {
    held.resolve();
    A.endSaveSession();
    api.setFlowsTransport(null);
  }
});

test("a saved super card naming prototype keys keeps only its real blocks", () => {
  const graph = graphFromDocument(doc([node("a", "input.text")]));
  const editor = {
    super_cards: ["toString", { id: "c", title: "C", members: ["constructor", "a", "__proto__"] }],
  };
  const cards = readSuperCards(editor, graph);
  assert.deepEqual(
    cards.map((c) => [c.id, c.members]),
    [["c", ["a"]]],
  );
});

test("wires drawn by a closed super card can't be dragged to a new input", () => {
  useDocStore.getState().load(
    doc(
      [
        node("prompt", "input.text", [0, 0]),
        node("tpl", "text.template", [300, 40]),
        node("img", "image.generate", [600, 0]),
        node("view", "output.preview", [900, 0]),
      ],
      [
        edge("e1", "prompt", "text", "tpl", "values"),
        edge("e2", "tpl", "text", "img", "prompt"),
        edge("e3", "img", "image", "view", "value"),
      ],
    ),
  );
  useUiStore.getState().setSelection(["tpl", "img"], []);
  combineSelection();
  const { graph, meta } = useDocStore.getState();
  const deriver = new RfDeriver();
  const { edges } = applySuperCards(
    deriver.nodes(graph, new Set(), null) as never,
    deriver.edges(graph, new Set(), () => "any"),
    graph,
    readSuperCards(meta.editor, graph),
    specs,
    catalog.port_colors,
  );
  const onCard = edges.filter((e) => e.source.startsWith("super:") || e.target.startsWith("super:"));
  assert.equal(onCard.length, 2);
  for (const e of onCard) assert.equal(e.reconnectable, false, `${e.source} -> ${e.target}`);
});

test("starting a run clears each block's last start and finish times", () => {
  useRuntimeStore.setState({
    nodes: { a: { ...useRuntimeStore.getState().nodes.a, status: "done", startedAt: 5, finishedAt: 9 } as never },
  });
  useRuntimeStore.getState().startRun("r2");
  const a = useRuntimeStore.getState().nodes.a;
  assert.equal(a.startedAt, null);
  assert.equal(a.finishedAt, null);
});

test("a Jinja comment binds and reads nothing", () => {
  assert.equal(
    replaceRef("{# {% set topic = 1 %} #}{{ topic }}", "topic", "subject"),
    "{# {% set topic = 1 %} #}{{ subject }}",
  );
  assert.equal(replaceRef("{# {% raw %} #}{{ topic }}", "topic", "subject"), "{# {% raw %} #}{{ subject }}");
  assert.deepEqual(jinjaScopes("{# {% for topic in rows %} #}{{ topic }}"), []);
  // Jinja's parser drops comments, so recipe_import reads no column there either.
  assert.deepEqual(columnReferences({ prompt: "{# {{ topic }} #}{{ other }}" }, new Set(["topic", "other"])), ["other"]);
  // A comment opener inside a raw block is literal text.
  assert.equal(
    replaceRef("{% raw %}{# {% endraw %}{{ topic }}", "topic", "subject"),
    "{% raw %}{# {% endraw %}{{ subject }}",
  );
});

test("ids that name Object.prototype keys load and save like any other", () => {
  const d = doc(
    [node("constructor", "input.text"), node("__proto__", "output.preview"), node("a", "output.preview")],
    [
      edge("e1", "constructor", "text", "__proto__", "value"),
      edge("e2", "toString", "text", "a", "value"),
    ],
  );
  d.editor = { reroutes: [{ id: "valueOf", pos: [10, 10] }] };
  useDocStore.getState().load(d);
  const { graph } = useDocStore.getState();
  assert.deepEqual(graph.nodeOrder, ["constructor", "__proto__", "a"]);
  assert.deepEqual(graph.edgeOrder, ["e1"], "a wire from a missing toString block is dropped");
  assert.deepEqual(graph.rerouteOrder, ["valueOf"]);
  assert.deepEqual(
    documentFromState(useDocStore.getState()).nodes.map((n) => n.id),
    ["constructor", "__proto__", "a"],
  );
});

test("a runs poll never stacks on one in flight, and an older answer is dropped", () => {
  const guard = pollGuard();
  const first = guard.start(false);
  assert.equal(guard.start(true), null, "a poll waits out the load in flight");
  const second = guard.start(false);
  assert.ok(first !== null && second !== null);
  assert.equal(guard.finish(first), false, "the older answer is stale");
  assert.equal(guard.finish(second), true);
  assert.notEqual(guard.start(true), null, "with nothing in flight the next poll goes");
});

test("Flows' Fine-tune picker sizes its VRAM badges by its own method, not the Train page's", () => {
  const src = readSrc("features/train-model-picker/components/train-model-selector.tsx");
  assert.match(src, /const trainingMethod = controlled\s*\?\s*\(controlledMethod \?\? "qlora"\)\s*:\s*store\.trainingMethod;/);
});

test("removing the last document also clears the seed's columns", () => {
  const src = readSrc("features/recipe-studio/dialogs/seed/seed-dialog.tsx");
  const cleared = /if \(now\.length === 0\) \{\s*onUpdate\(\{([\s\S]*?)\}\);/.exec(src)?.[1] ?? "";
  assert.match(cleared, /seed_columns: \[\]/);
  assert.match(cleared, /seed_drop_columns: \[\]/);
});

test("a wire drawn into an AI image column adds the reference to its prompt", () => {
  const photo = learningRecipe("product-photos.json").recipe.columns.find((c) => c.column_type === "image");
  assert.ok(photo, "the bundled product-photos recipe has an image column");
  const wired = withReference(photo, "brand");
  assert.ok(wired);
  assert.match(String(wired.prompt), /\n\{\{ brand \}\}$/);
  assert.equal(withReference(wired, "brand"), wired, "wiring twice changes nothing");
  assert.equal(withReference(photo, "subject"), photo, "a column it already reads is left alone");
});
