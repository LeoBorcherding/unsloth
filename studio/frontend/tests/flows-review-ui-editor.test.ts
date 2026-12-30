// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { catalog, doc, node } from "./helpers/flows.ts";
import { fakeReact, selectorStore } from "./helpers/fake-react.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { elementsOf, loadWithStubs, type StubElement as El, stubEveryImport, stubJsxRuntime } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const appForm = await import("../src/features/flows/app/app-form.ts");
const datasetValue = await import("../src/features/flows/dataset/dataset-value.ts");
const { historyAction } = await import("../src/features/flows/editor/history-keys.ts");
const { loopView } = await import("../src/features/flows/editor/loop-status.ts");
const { useCatalogStore } = await import("../src/features/flows/stores/catalog-store.ts");
const { useDocStore } = await import("../src/features/flows/stores/doc-store.ts");
const { autoLayout } = await import("../src/features/flows/editor/layout.ts");

useCatalogStore.getState().setCatalog(catalog);

// Hooks go to whichever fake is active; the extras cover module-scope React calls.
let active = fakeReact();
let contextValue: unknown = false;
const reactExtras: Record<string, unknown> = {
  lazy: () => function Lazy() {},
  createContext: (value: unknown) => ({ value }),
  useContext: () => contextValue,
  Suspense: "Suspense",
  Fragment: Symbol.for("Fragment"),
  useId: () => "id",
};
const reactProxy = new Proxy(
  {},
  { get: (_t, key) => (key in reactExtras ? reactExtras[key as string] : active.react[key as keyof typeof active.react]) },
);
const load = <T>(rel: string, overrides: Record<string, unknown> = {}) =>
  loadWithStubs<T>(
    new URL(`../src/features/flows/${rel}`, import.meta.url),
    stubEveryImport({ react: reactProxy, "react/jsx-runtime": stubJsxRuntime(), ...overrides }),
  );
const render = <P>(component: (p: P) => unknown, props: P, hooks = fakeReact()) => {
  active = hooks;
  return elementsOf(hooks.render(component, props));
};
const named = (els: El[], name: string) => els.filter((e) => (e.type as { name?: string })?.name === name);
const testId = (els: El[], id: string) => els.find((e) => e.props["data-testid"] === id);

test("a Logic Loop's frame and the recipe its feedback wire feeds are not top-level app fields", () => {
  const d = doc(
    [
      node("top", "input.text", [0, 0]),
      node("loop", "logic.loop", [0, 100]),
      { ...node("inLoop", "input.text", [0, 200]), group: "loop" },
      { ...node("score", "output.result", [0, 300]), group: "loop" },
      { ...node("seed", "input.list", [0, 400]), group: "recipe1" },
      { ...node("gen", "recipe.generate", [0, 500]), group: "recipe1" },
      node("out", "output.preview", [0, 600]),
    ],
    [{ id: "fb", source: "score", source_port: "failures", target: "gen", target_port: "seed", kind: "feedback" }],
  );
  const members = appForm.loopMembers(d.nodes, d.edges);
  assert.deepEqual([...members].sort(), ["gen", "inLoop", "score", "seed"]);
  assert.deepEqual(appForm.appFields(d).map((f) => f.key), ["top"]);
  assert.deepEqual(appForm.appOutputs(d).map((n) => n.id), ["out"]);
});

test("loopMembers keeps the For Each rule: a lone For Each in a frame repeats its frame, not itself", () => {
  const nodes = [
    { ...node("fe", "logic.for_each"), group: "f" },
    { ...node("a", "input.text"), group: "f" },
    { ...node("b", "input.text"), group: "plain" },
  ];
  assert.deepEqual([...appForm.loopMembers(nodes)].sort(), ["a"]);
});

test("the app's list box keeps its raw text, Enter included, and splits it on submit", () => {
  const d = doc([node("items", "input.list", [0, 0], { items: ["x"] })]);
  const fields = appForm.appFields(d);
  const { doc: filled } = appForm.applyAppValues(d, fields, { items: "a\n\nb\n" });
  assert.deepEqual(filled.nodes[0].params.items, ["a", "b"]);
});

test("the Run dialog keeps a number's text while typed and converts it on Run", () => {
  const mod = load<{ runParamValues: (p: unknown[], v: Record<string, unknown>) => Record<string, unknown> }>(
    "editor/dialogs.tsx",
  );
  const params = [
    { id: "n", type: "number", default: 2 },
    { id: "m", type: "number", default: 5 },
    { id: "k", type: "number", default: 1 },
    { id: "t", type: "text", default: "" },
  ];
  assert.deepEqual(mod.runParamValues(params, { n: "0.5", m: "-", k: "", t: "0." }), { n: 0.5, t: "0." });
  assert.deepEqual(mod.runParamValues(params, { n: 3 }), { n: 3 });
});

test("Save as model defaults never keeps both context pins", () => {
  const mod = load<{ loadOverSaved: (s: unknown, o: Record<string, unknown>) => Record<string, unknown> }>(
    "editor/llm-settings-panel.tsx",
  );
  assert.deepEqual(mod.loadOverSaved({ max_seq_length: 4096, kv_cache_dtype: "q8_0" }, { custom_context_length: 8192 }), {
    kv_cache_dtype: "q8_0",
    custom_context_length: 8192,
  });
  assert.deepEqual(mod.loadOverSaved({ custom_context_length: 8192 }, { max_seq_length: 2048 }), { max_seq_length: 2048 });
  assert.deepEqual(mod.loadOverSaved({ max_seq_length: 4096 }, { gpu_layers: 3 }), { max_seq_length: 4096, gpu_layers: 3 });
});

test("a dataset column named with a dot reads the literal key", () => {
  const mod = load<{ DatasetRows: (p: { value: unknown }) => unknown }>("editor/dataset-rows.tsx", {
    "../dataset/dataset-value": datasetValue,
  });
  const els = render(mod.DatasetRows, { value: { kind: "dataset", preview: [{ "meta.score": 7 }] } });
  const columns = named(els, "DataTable")[0].props.columns as {
    id?: string;
    accessorKey?: string;
    accessorFn?: (row: unknown) => unknown;
  }[];
  assert.equal(columns[0].accessorKey, undefined);
  assert.equal(columns[0].id, "meta.score");
  assert.equal(columns[0].accessorFn?.({ "meta.score": 7 }), 7);
});

const historyKey = (key: string, code: string, mods: Record<string, boolean> = {}) =>
  historyAction({ key, code, metaKey: false, ctrlKey: true, shiftKey: false, ...mods });

test("undo and redo follow the letter the layout types, not the key's US position", () => {
  assert.equal(historyKey("y", "KeyZ"), "redo", "QWERTZ Ctrl+Y");
  assert.equal(historyKey("z", "KeyY"), "undo", "QWERTZ Ctrl+Z");
  assert.equal(historyKey("w", "KeyZ"), null, "AZERTY Ctrl+W is not undo");
  assert.equal(historyKey("f", "KeyY"), null);
  assert.equal(historyKey("я", "KeyZ"), "undo", "non-Latin layout still uses the key's position");
  assert.equal(historyKey("Z", "KeyZ", { shiftKey: true }), "redo");
});

test("a Loop served from cache shows its rounds, and waiting or loading counts as running", () => {
  const rounds = [{ round: 1, test_score: 80, probe_score: null, rows_from_failures: 0, probe_failures: 0 }];
  const view = (status: string, outputs: unknown, partial: unknown = null) =>
    loopView({ status, params: { rounds: 3 }, outputs, partial, partialStep: null } as never);
  const cached = view("cached", { history: { rounds, stopped: "max_rounds" } });
  assert.equal(cached.done, true);
  assert.equal(cached.headline, "Best 80% in round 1");
  for (const status of ["waiting", "loading_model"]) {
    const live = view(status, { history: { rounds, stopped: "max_rounds" } }, { history: [] });
    assert.equal(live.headline, "Round 1 of 3", status);
    assert.deepEqual(live.rounds, [], `${status} hides the last run's rounds`);
  }
});

test("Tidy fails instead of hanging when the layout worker errors", async () => {
  const made: { onerror?: () => void; terminated?: boolean }[] = [];
  const original = (globalThis as { Worker?: unknown }).Worker;
  (globalThis as { Worker?: unknown }).Worker = class {
    onerror?: () => void;
    terminated = false;
    constructor() {
      made.push(this);
    }
    postMessage() {
      queueMicrotask(() => this.onerror?.());
    }
    terminate() {
      this.terminated = true;
    }
  };
  try {
    useDocStore.getState().load(doc([]));
    const outcome = await Promise.race([
      autoLayout(() => undefined).then(
        () => "resolved",
        (e: Error) => e.message,
      ),
      new Promise((r) => setTimeout(() => r("hung"), 200)),
    ]);
    assert.equal(outcome, "Layout failed");
    assert.equal(made[0].terminated, true, "the broken worker is dropped so the next Tidy starts a fresh one");
  } finally {
    (globalThis as { Worker?: unknown }).Worker = original;
  }
});

function groupFrame(label = "Old") {
  const upserts: unknown[] = [];
  const group = { id: "g", label, rect: [0, 0, 300, 200] };
  const store = Object.assign(selectorStore({ graph: { groups: { g: group } }, upsertGroup: (g: unknown) => upserts.push(g), resizeGroup: () => undefined }), {});
  const mod = load<{ GroupFrame: (p: unknown) => unknown; NoteFrame: (p: unknown) => unknown }>("editor/frame-nodes.tsx", {
    "../stores/doc-store": { useDocStore: store },
  });
  return { mod, upserts };
}

test("Escape cancels a group rename instead of saving it", () => {
  contextValue = false;
  const { mod, upserts } = groupFrame();
  const hooks = fakeReact();
  const props = { id: "frame:g", data: { groupId: "g" }, selected: true };
  const header = render(mod.GroupFrame, props, hooks).find((e) => typeof e.props.onDoubleClick === "function") as El;
  (header.props.onDoubleClick as () => void)();
  const input = named(render(mod.GroupFrame, props, hooks), "Input")[0];
  const target = {
    value: "Typed",
    blur: () => (input.props.onBlur as (e: unknown) => void)({ target }),
  };
  (input.props.onKeyDown as (e: unknown) => void)({ key: "Escape", target });
  assert.deepEqual(upserts, []);
});

test("a read-only canvas offers no rename, resize, delete or recipe Run on frames and notes", () => {
  contextValue = true;
  try {
    const { mod } = groupFrame();
    const hooks = fakeReact();
    const props = { id: "frame:g", data: { groupId: "g" }, selected: true };
    const els = render(mod.GroupFrame, props, hooks);
    assert.equal(named(els, "NodeResizer")[0].props.isVisible, false);
    assert.equal(named(els, "FrameDelete").length, 0);
    const header = els.find((e) => typeof e.props.onDoubleClick === "function") as El;
    (header.props.onDoubleClick as () => void)();
    assert.equal(named(render(mod.GroupFrame, props, hooks), "Input").length, 0);

    const noteStore = selectorStore({ graph: { notes: { n: { id: "n", text: "hi", rect: [0, 0, 100, 60] } } }, upsertNote: () => undefined });
    const notes = load<{ NoteFrame: (p: unknown) => unknown }>("editor/frame-nodes.tsx", {
      "../stores/doc-store": { useDocStore: noteStore },
    });
    const noteHooks = fakeReact();
    const noteProps = { id: "note:n", data: { noteId: "n" }, selected: false };
    const note = render(notes.NoteFrame, noteProps, noteHooks);
    (note[0].props.onDoubleClick as (e: unknown) => void)({ stopPropagation() {} });
    const after = render(notes.NoteFrame, noteProps, noteHooks);
    assert.equal(named(after, "Textarea").length, 0);
    assert.equal(named(after, "FrameDelete").length, 0);
  } finally {
    contextValue = false;
  }
});

test("a read-only flow's Run bar cannot run or open the player", () => {
  const mod = load<{ RunBar: (p: unknown) => unknown }>("editor/run-bar.tsx", {
    "../stores/doc-store": {
      useDocStore: selectorStore({ meta: { kind: "story" }, graph: { nodeOrder: [], nodes: {} } }),
    },
    "../stores/runtime-store": { useRuntimeStore: selectorStore({ runStatus: null }) },
    "../stores/ui-store": { useUiStore: selectorStore({ drawerOpen: false }) },
  });
  const props = { onPlay: () => undefined, onApp: () => undefined };
  const editable = render(mod.RunBar, props);
  assert.equal(testId(editable, "flows-run")?.props.disabled, false);
  assert.ok(testId(editable, "flows-play"));
  const readOnly = render(mod.RunBar, { ...props, readOnly: true });
  assert.equal(testId(readOnly, "flows-run")?.props.disabled, true);
  assert.equal(testId(readOnly, "flows-play"), undefined);
});

test("a read-only flow's Inspector shows settings but offers no edit, run or delete", () => {
  const n = { ...node("llm", "input.text", [0, 0], { value: "hi" }) };
  const spec = {
    type: "input.text",
    title: "Text",
    category: "input",
    description: "",
    params: [{ id: "value", kind: "textarea", label: "Text", default: "" }],
    outputs: [],
  };
  const mod = load<{ Inspector: (p: { readOnly?: boolean }) => unknown }>("editor/inspector.tsx", {
    "../app/app-form": appForm,
    "../stores/ui-store": { useUiStore: selectorStore({ inspectorNodeId: "llm" }) },
    "../stores/doc-store": { useDocStore: selectorStore({ graph: { nodes: { llm: n }, edges: {} } }), cloneFragment: () => null },
    "../stores/catalog-store": { useCatalogStore: selectorStore({ specs: { "input.text": spec }, categories: {} }) },
    "../stores/wire-index": { wiresInto: () => [] },
    "./llm-settings": { withoutPanelParams: (s: unknown) => s, LLM_SETTINGS_NODES: new Set() },
    "./param-visible": { paramVisible: () => true },
    "./node-looks": { NODE_LOOKS: {} },
    "./node-tones": { CATEGORY_TONES: {} },
  });
  const editable = render(mod.Inspector, {});
  assert.ok(editable.some((e) => e.props["aria-label"] === "Delete node"));
  const els = render(mod.Inspector, { readOnly: true });
  assert.equal(els.some((e) => e.props["aria-label"] === "Delete node"), false);
  assert.equal(els.some((e) => e.props.title === "Run only what this node needs"), false);
  assert.equal(els.find((e) => e.props["aria-label"] === "Node name")?.props.readOnly, true);
  const fieldset = els.find((e) => e.type === "fieldset");
  assert.equal(fieldset?.props.disabled, true);
  assert.ok(named(elementsOf(fieldset), "ParamRow").length > 0, "settings still show");
});
