// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import * as events from "../src/lib/model-lifecycle-events.ts";
import * as providers from "../src/features/chat/external-providers.ts";
import * as preloader from "../src/features/coding/local-model-preload.ts";
import * as residents from "../src/features/model-picker/loaded-models.ts";
import type * as Chat from "../src/features/chat/hooks/use-code-model-refresh.ts";
import type * as Code from "../src/features/coding/use-local-model.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

(globalThis as { window?: EventTarget }).window ??= new EventTarget();

function retainedChat() {
  const state = {
    params: { checkpoint: "" },
    residentCheckpoint: "",
    activeGgufVariant: null as string | null,
    modelLoading: false,
    loadingModelPick: null as object | null,
  };
  const { useCodeModelRefresh } = loadWithStubs<typeof Chat>(
    new URL("../src/features/chat/hooks/use-code-model-refresh.ts", import.meta.url),
    {
      react,
      "@/lib/model-lifecycle-events": events,
      "../external-providers": providers,
      "../stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => state } },
    },
  );
  let active = false;
  const calls: unknown[] = [];
  const refresh = async (options: unknown) => { calls.push(options); };
  const chat = open(() => useCodeModelRefresh(active, refresh));
  return { chat, state, calls, show: () => { active = true; return chat.settle(); } };
}

function codeModel(load: () => Promise<void> = async () => {}) {
  let serving = true;
  let selected: string | null = "model";
  const { useLocalModel } = loadWithStubs<typeof Code>(
    new URL("../src/features/coding/use-local-model.ts", import.meta.url),
    {
      react,
      "@/lib/model-lifecycle-events": events,
      "@/lib/load-failure-toasts": { dismissLoadFailureToasts() {} },
      "@/hooks/use-gpu-info": { ensureGpuDeviceCache: async () => {} },
      "@/features/model-picker": residents,
      "@/features/chat": {
        getInferenceStatus: async () => ({
          serving: serving ? ["published"] : [], serving_checkpoints: ["model"], serving_quants: ["Q4_K_M"],
        }),
        syncKeepModelsLoaded() {},
        resolveInferenceCheckpointId: (status: { model_identifier: string }) => status.model_identifier,
      },
      "@/features/igpu-carveout": { showCarveoutAdvice() {}, dismissCarveoutAdviceForModel() {} },
      "@/features/settings": {},
      "@/features/hub": { subscribeInventory: () => () => {} },
      "./local-model-preload": preloader,
      "./load-notice": { showLoadNotice() {} },
      "./api": { codingLocalModels: {
        inventory: async () => [],
        state: async () => ({
          loaded: serving,
          status: { active_model: "published", model_identifier: "model", gguf_variant: "Q4_K_M" },
        }),
        load: async () => { await load(); return {}; }, unload: async () => { serving = false; },
      } },
    },
  );
  let local!: ReturnType<typeof useLocalModel>;
  const code = open(() => {
    local = useLocalModel(selected, () => {}, { loadFailed: (error) => assert.fail(String(error)), unloadFailed: assert.fail });
  });
  return {
    ...code,
    current: () => local,
    observeExternalRelease: () => { serving = false; selected = null; return code.settle(); },
  };
}

test("Code load and eject reconcile once on return and a late load reaches an already visible Chat", async (t) => {
  const { chat, state, calls, show } = retainedChat();
  t.after(chat.close);
  await chat.settle();
  let finish!: () => void;
  const pending = new Promise<void>((resolve) => { finish = resolve; });
  const code = codeModel(() => pending);
  t.after(code.close);
  await code.settle();
  state.params.checkpoint = state.residentCheckpoint = "model";
  state.activeGgufVariant = "Q4_K_M";
  await code.current().unload();
  await code.settle();
  await chat.settle();
  assert.equal(calls.length, 0);
  code.current().preload("model");
  code.close();
  await show();
  assert.deepEqual(calls, [{
    includeLoras: false, ejected: { checkpoint: "model", ggufVariant: "Q4_K_M" },
  }]);
  state.params.checkpoint = state.residentCheckpoint = "";
  finish();
  await chat.settle();
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[1], { includeLoras: false });
});

test("returning to Chat reconciles a model that disappeared while Code was open", async (t) => {
  const { chat, state, calls, show } = retainedChat();
  const code = codeModel();
  t.after(chat.close);
  t.after(code.close);
  state.params.checkpoint = state.residentCheckpoint = "model";
  await chat.settle();
  await code.settle();
  await code.observeExternalRelease();
  await chat.settle();
  assert.deepEqual(calls, []);
  await show();
  assert.deepEqual(calls, [{ includeLoras: false }]);
});

test("eject all remembers the Chat copy, and a later load invalidates the ejection", async (t) => {
  const { chat, state, calls, show } = retainedChat();
  t.after(chat.close);
  await chat.settle();
  state.params.checkpoint = state.residentCheckpoint = "model";
  state.activeGgufVariant = "Q4_K_M";
  const change = (checkpoint?: string, ggufVariant = "Q4_K_M") => events.notifyModelLifecycle({
    source: "code", runtime: "chat", loading: false, model: null,
    ejected: checkpoint ? { checkpoint, ggufVariant } : undefined,
  });
  change("model");
  change("other");
  await show();
  assert.deepEqual(calls.pop(), {
    includeLoras: false, ejected: { checkpoint: "model", ggufVariant: "Q4_K_M" },
  });
  change("model", "Q8_0");
  await chat.settle();
  assert.deepEqual(calls.pop(), { includeLoras: false });
  change("model");
  change();
  await chat.settle();
  assert.deepEqual(calls.pop(), { includeLoras: false });
});

test("unrelated lifecycle events and deliberate external, staged and in-flight Chat choices are left alone", async (t) => {
  const { chat, state, calls, show } = retainedChat();
  t.after(chat.close);
  await show();
  events.notifyModelLifecycle({ runtime: "chat", loading: false, model: null });
  await chat.settle();
  const changed = () => events.notifyModelLifecycle({
    source: "code", runtime: "chat", loading: false, model: null,
  });
  state.params.checkpoint = providers.buildExternalModelId("provider", "remote");
  state.residentCheckpoint = "old";
  changed(); await chat.settle();
  state.params.checkpoint = "staged";
  state.residentCheckpoint = "";
  changed(); await chat.settle();
  state.params.checkpoint = "";
  state.modelLoading = true;
  changed(); await chat.settle();
  state.modelLoading = false;
  state.loadingModelPick = { id: "local" };
  changed(); await chat.settle();
  state.loadingModelPick = null;
  await chat.settle();
  assert.deepEqual(calls, []);
});
