// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import * as events from "../src/lib/model-lifecycle-events.ts";
import * as preloader from "../src/features/coding/local-model-preload.ts";
import * as residents from "../src/features/model-picker/loaded-models.ts";
import type * as Code from "../src/features/coding/use-local-model.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/toast-resolver.mjs", import.meta.url);
const { calls, toast } = await import("./helpers/toast-stub.mjs");
const offload = await import("../src/features/chat/lib/partial-offload.ts");
const fallback = await import("../src/features/chat/utils/mmproj-fallback.ts");
const warning = await import("../src/features/chat/utils/load-warning-toast.ts");

(globalThis as { window?: EventTarget }).window ??= new EventTarget();

const FITS = { model: "org/model", offloaded_layers: 40, offload_total_layers: 40 };
const SPLIT = { ...FITS, offloaded_layers: 12 };
const SPLIT_TITLE = "Model loaded, partly on CPU";

type State = { loaded: boolean; loading: boolean; status: object | null };
const unloaded: State = { loaded: false, loading: false, status: null };
const loaded = (status: object): State => ({ loaded: true, loading: false, status });

function code(t: test.TestContext, load: () => Promise<object> = async () => FITS, state = unloaded) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  calls.length = 0;
  const tips: unknown[] = [];
  let tipFor: unknown[] = [];
  const chat = {
    ...offload,
    ...fallback,
    ...warning,
    getInferenceStatus: async () => ({ serving: [], serving_checkpoints: [], serving_quants: [] }),
    syncKeepModelsLoaded() {},
    resolveInferenceCheckpointId: () => "id",
  };
  const stubs: Record<string, unknown> = {
    "@/lib/load-failure-toasts": { dismissLoadFailureToasts() {} },
    react,
    "@/lib/model-lifecycle-events": events,
    "@/lib/toast": { toast },
    "@/hooks/use-gpu-info": { ensureGpuDeviceCache: async () => {} },
    "@/features/model-picker": residents,
    "@/features/chat": chat,
    "@/features/igpu-carveout": {
      showCarveoutAdvice(advice: unknown, ...models: unknown[]) {
        tips.push(advice);
        tipFor = models;
      },
      dismissCarveoutAdviceForModel(model: unknown) {
        if (tipFor.includes(model)) tipFor = [];
      },
    },
    "@/features/loaded-models": { loadedModelLabel: ({ name }: { name: string }) => name },
    "@/features/settings": {},
    "@/features/hub": { subscribeInventory: () => () => {} },
    "./local-model-preload": preloader,
    "./api": {
      codingLocalModels: {
        inventory: async () => [{ id: "id", name: "Model", group: "/models/a" }],
        state: async () => state,
        load: async () => {
          const response = await load();
          state = loaded(response);
          return response;
        },
        unload: async () => {},
      },
    },
  };
  try {
    stubs["./load-notice"] = loadWithStubs(
      new URL("../src/features/coding/load-notice.ts", import.meta.url),
      stubs,
    );
  } catch {
    // Not there on the base.
  }
  const { useLocalModel } = loadWithStubs<typeof Code>(
    new URL("../src/features/coding/use-local-model.ts", import.meta.url),
    stubs,
  );
  let local!: ReturnType<typeof useLocalModel>;
  const picker = () => open(() => {
    local = useLocalModel("id", () => {}, { loadFailed: assert.fail, unloadFailed: assert.fail });
  });
  let view = picker();
  t.after(() => view.close());
  return {
    tips,
    tipFor: () => tipFor,
    unload: () => local.unload(),
    told: () => calls.filter((call) => call.kind === "warning").map((call) => call.title),
    settle: () => view.settle(),
    /** Sending the first message swaps the start page's picker for the chat's own. */
    async swapPicker(between: () => void) {
      view.close();
      between();
      view = picker();
      await view.settle();
    },
    set: (next: State) => { state = next; },
    preload: async () => {
      local.preload("id");
      await view.settle();
    },
    /** What the next status read says. */
    async becomes(next: State) {
      state = next;
      t.mock.timers.tick(1500);
      await view.settle();
    },
  };
}

test("a load from Code's picker says what Chat says, once", async (t) => {
  const c = code(t, async () => ({
    ...SPLIT, memory_warning: "Q4_1 was loaded instead.", carveout_advice: { current_gb: 8 },
  }));
  await c.settle();
  await c.preload();
  assert.deepEqual(c.told(), [SPLIT_TITLE, "Model loaded with a warning"]);
  assert.deepEqual(c.tips, [{ current_gb: 8 }]);
  await c.becomes(loaded(SPLIT));
  assert.equal(c.told().length, 2);
});

test("a model that loads when a message is sent is warned about too, once", async (t) => {
  const c = code(t);
  await c.settle();
  await c.becomes({ loaded: false, loading: true, status: null });
  assert.deepEqual(c.told(), []);
  await c.becomes(loaded({ ...SPLIT, mmproj_fallback_reason: "projector_startup_failure" }));
  await c.becomes(loaded(SPLIT));
  assert.deepEqual(c.told(), [`${SPLIT_TITLE}, without vision`]);
});

test("a load that finishes while the picker is swapped is still told, unless Chat did it", async (t) => {
  const c = code(t);
  await c.settle();
  await c.swapPicker(() => c.set(loaded(SPLIT)));
  assert.deepEqual(c.told(), [SPLIT_TITLE]);
  await c.becomes(unloaded);
  await c.swapPicker(() => {
    events.notifyModelLifecycle({ runtime: "chat", loading: false, model: "org/model" });
    c.set(loaded(SPLIT));
  });
  assert.equal(c.told().length, 1);
});

test("the memory tip goes when its model is ejected, by any of its names", async (t) => {
  const c = code(t, async () => ({ ...FITS, carveout_advice: { current_gb: 8 } }));
  await c.settle();
  await c.preload();
  assert.deepEqual(c.tipFor(), ["org/model", "/models/a", "id"]);
  await c.unload();
  assert.deepEqual(c.tipFor(), []);
});

test("a GPU engine that did not work is named", async (t) => {
  const c = code(t, async () => ({ ...FITS, cpu_fallback_reason: "vulkan_no_device" }));
  await c.settle();
  await c.preload();
  assert.deepEqual(c.told(), ["Model loaded on CPU"]);
});

test("a model that fits says nothing", async (t) => {
  const c = code(t);
  await c.settle();
  await c.preload();
  await c.becomes(loaded(FITS));
  assert.deepEqual(c.told(), []);
});

test("a model that was already loaded says nothing, as in Chat", async (t) => {
  const c = code(t, undefined, loaded(SPLIT));
  await c.settle();
  await c.becomes(loaded(SPLIT));
  assert.deepEqual(c.told(), []);
});

test("a reply in the open chat is reported while it is written", async (t) => {
  let running = true;
  const reported: boolean[] = [];
  const store = { subscribe: () => () => {}, getSnapshot: () => ({ attempts: [] }) };
  const { OpenChatBridge } = loadWithStubs<{
    OpenChatBridge: (props: Record<string, unknown>) => unknown;
  }>(new URL("../src/features/coding/coding-sidebar/bridge.tsx", import.meta.url), {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/features/chat": {
      reportCodeReply: (_source: string, now: boolean) => reported.push(now),
    },
    "../child-types": {},
    "../panel-controller": { useCodingPanel: () => ({ git: null, open() {} }) },
    "../workspace-model": { deriveWorkspace: () => ({}) },
    "./activity": { openChatActivity: () => ({ running }) },
    "./live": { reportChat() {}, clearPanelRequest() {}, useLiveChats: () => null },
  });
  const view = open(OpenChatBridge, () => ({
    conversationId: "a",
    run: { ...store, childView: store },
  }));
  t.after(view.close);
  await view.settle();
  assert.deepEqual(reported, [true]);
  running = false;
  await view.settle();
  assert.equal(reported.at(-1), false);
});
