// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import type * as Runner from "../src/features/benchmarks/api/bench-runner.ts";
import type * as Apply from "../src/features/benchmarks/api/apply-to-chat.ts";
import type * as ChatBase from "../src/features/benchmarks/api/chat-base.ts";
import type * as Quants from "../src/features/benchmarks/api/quants.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import * as hold from "../src/features/benchmarks/lib/chat-hold.ts";
import * as modelIdentity from "../src/features/hub/lib/model-identity.ts";
import * as localPath from "../src/lib/local-path.ts";
import * as ggufFit from "../src/lib/gguf-fit.ts";
import * as managedEngine from "../src/lib/managed-engine.ts";
import type * as LoraFit from "../src/features/benchmarks/lib/lora-fit.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

type Body = Record<string, unknown>;
type Call = { path: string; body: Body; headers: Record<string, string>; keepalive: boolean };

const MODEL = "unsloth/Qwen3-0.6B-GGUF";
const TEMPLATE = "{{ messages }} custom";
const HOLDER = "sweep-test-holder";
const LOAD = "/api/inference/load";
const UNLOAD = "/api/inference/unload";
let calls: Call[] = [];
let status: Body = {};
/** Models kept loaded beside the primary, by the name a status is asked for. */
let kept: Record<string, Body> = {};
let onLoad: (body: Body, signal?: AbortSignal) => Promise<Body>;

const page = Object.assign(new EventTarget(), {
  // The 15 s hold after a restore must not keep the test process open.
  setTimeout: (fn: () => void, ms: number) => {
    const timer = setTimeout(fn, ms);
    if (ms === 15_000) timer.unref();
    return timer;
  },
  clearTimeout,
});
globalThis.window = page as unknown as Window & typeof globalThis;

let adopted: Body[] = [];
let snapshots = 0;
let deleted: { ids: string[]; deleteFiles?: boolean } | null = null;
let caps: Body = {};
let system: Body = {};
let hardware: Body = {};
let onChat: ((signal: AbortSignal) => Response) | null = null;
const chatState = {
  activeGgufVariant: "Q4_K_M" as string | null,
  setCheckpoint: (id: string) => {
    chatState.params.checkpoint = id;
  },
  hydratePersistedSettings: async () => {},
  chatTemplateOverride: TEMPLATE as string,
  engramPrecision: "Q8_0",
  loadedLlamaExtraArgs: null as string[] | null,
  kvCacheDtype: null as string | null,
  customContextLength: null as number | null,
  loadedCustomContextLength: null as number | null,
  speculativeType: "auto",
  disableVision: false,
  gpuMemoryMode: "auto",
  gpuLayers: -1,
  reasoningBudget: -1,
  loadedReasoningBudget: -1,
  loadedReasoningBudgetRequested: -1,
  reasoningBudgetMessage: "",
  loadedReasoningBudgetMessage: "",
  loadedReasoningBudgetMessageRequested: "",
  nParallel: null as number | null,
  loadedParallelSlots: null as number | null,
  loadedEffectiveKvCacheDtype: null as string | null,
  params: {
    checkpoint: MODEL,
    temperature: 0.7,
    topP: 1,
    topK: 40,
    minP: 0,
    repetitionPenalty: 1,
    presencePenalty: 0,
  },
};
const record = (path: string, body: Body, init: { headers?: unknown; keepalive?: boolean } = {}) =>
  calls.push({
    path,
    body,
    headers: { ...(init.headers as Record<string, string>) },
    keepalive: init.keepalive === true,
  });
const chat = {
  useChatRuntimeStore: { getState: () => chatState, setState() {}, subscribe: () => () => {} },
  resolveInferenceCheckpointId: (st: Body) => st.active_model,
  isExternalModelId: (id: string) => id.startsWith("external::"),
  isSpeechOnlyStatus: () => false,
  applyActiveModelStatusToStore: (st: Body) => {
    adopted.push(st);
    chatState.chatTemplateOverride = String(st.chat_template_override ?? "");
    chatState.kvCacheDtype = (st.cache_type_kv ?? null) as string | null;
  },
  getInferenceStatus: async (_: unknown, model?: string) => ({ ...(kept[model ?? ""] ?? status) }),
  loadModel: async (body: Body, options: { signal?: AbortSignal; headers?: unknown }) => {
    record(LOAD, body, options);
    return onLoad(body, options.signal);
  },
  deleteChatThreads: async (ids: string[], args: { deleteFiles?: boolean }) => {
    deleted = { ids: [...ids], ...args };
    return [];
  },
  unloadModel: async (body: Body, headers: unknown) => void record(UNLOAD, body, { headers }),
};
const authFetch = async (path: string, init: RequestInit = {}) => {
  record(path, init.body ? (JSON.parse(String(init.body)) as Body) : {}, {
    headers: init.headers,
    keepalive: init.keepalive,
  });
  if (path.startsWith("/api/benchmarks/capabilities")) return Response.json(caps);
  if (path === "/api/system") return Response.json(system);
  if (path === "/api/system/hardware") return Response.json(hardware);
  if (path !== "/v1/chat/completions") return Response.json({});
  if (onChat) return onChat(init.signal as AbortSignal);
  const chunk = {
    choices: [{ delta: { content: "hi" }, finish_reason: "stop" }],
    timings: { predicted_per_second: 50, predicted_n: 8 },
  };
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
};

const api = (name: string) => new URL(`../src/features/benchmarks/api/${name}.ts`, import.meta.url);
const runSettings = loadWithStubs<{ currentRuntimePerModelConfig: () => Body }>(
  new URL("../src/features/model-picker/model-config/apply-per-model-config.ts", import.meta.url),
  {
    "@/features/chat/stores/chat-runtime-store": {
      ...chat,
      normalizeSpeculativeType: (v: string | null) => v,
    },
    "@/hooks/gpu-tensor-split": {},
    "@/features/chat/presets/preset-policy": {},
    "./config-signature": {},
    "./per-model-config": {},
  },
);
let flags: Body | null = null;
/** Settings chat saved for a model, by the name it is loaded under. */
let saved: Record<string, Body> = {};
const loraFit = loadWithStubs<typeof LoraFit>(new URL("../src/features/benchmarks/lib/lora-fit.ts", import.meta.url), {
  "@/features/model-picker": await import("../src/features/model-picker/model-config/lora-base-match.ts"),
  "./bench-math": math,
});

const chatBase = loadWithStubs<typeof ChatBase>(api("chat-base"), {
  "@/features/chat": chat,
  "@/features/hub": { servedCheckpoint: (_: unknown, id: string) => id },
  "@/features/model-picker": {
    ...runSettings,
    resolveResidentInitialConfig: (id: string, variant: string | null) => {
      const config = saved[`${id}:${variant}`];
      return { config: config ?? {}, remembered: Boolean(config) };
    },
    resolvePickConfig: async (_: string, __: string, ___: string | null, local: () => Body | null) => local(),
  },
  "@/features/model-picker/api/llama-flags": { loadManagedLlamaFlags: async () => flags },
  react: {},
  "zustand/react/shallow": {},
  "../lib/bench-math": math,
  "../lib/lora-fit": loraFit,
});
/** What is downloaded, by quant, and the memory the fit check sees. */
let disk: Record<string, number> = {};
let gpuGb = 24;
const quants = loadWithStubs<typeof Quants>(api("quants"), {
  "@/features/hub": localPath,
  "@/features/chat": {
    listGgufVariants: async (_: string, __: unknown, options: { localOnly?: boolean }) => {
      // Anything but the local list would offer quants a load has to download.
      assert.equal(options.localOnly, true);
      return {
        variants: [
          ...Object.entries(disk).map(([quant, size_bytes]) => ({ quant, size_bytes, downloaded: true })),
          { quant: "BF16", size_bytes: 9e9, downloaded: false },
          { quant: "Q2_K", size_bytes: 1e8, downloaded: true, partial: true },
        ],
      };
    },
  },
  "@/features/model-picker": {
    chatGgufFit: (bytes: number, gpu: { gb: number }) =>
      ggufFit.classifyGgufFit(bytes, { gpuGb: gpu.gb, systemRamGb: 0 }),
    fitVerdict: () => ({ hintKey: "exceeds memory" }),
  },
  "@/features/settings/api/vram-budget": { loadVramBudgetSettings: async () => null },
  "@/hooks/use-gpu-info": { inferenceGpuInfo: () => ({ gb: gpuGb }) },
  "@/hooks/use-system": { fetchSystemInfo: async () => ({}) },
  "@/i18n": { translate: (key: string) => key },
  "@/lib/gguf-fit": ggufFit,
  "../lib/bench-math": math,
});
const { runBenchmark } = loadWithStubs<typeof Runner>(api("bench-runner"), {
  "@/features/auth": { authFetch },
  "@/features/chat": chat,
  "@/features/hub": modelIdentity,
  "@/lib/managed-engine": managedEngine,
  "@/lib/keepalive-budget": { isUnderKeepaliveBudget: () => true },
  "../lib/machine-gpus": { machineGpus: () => ({ usedGb: null }) },
  "./chat-session": {
    createReplyRecorder: () => ({ add() {}, content: () => [], toolNames: () => [] }),
    snapshotChatTurn: async () => {
      snapshots++;
      return { fields: { enable_tools: true }, system: null, features: { tools: ["python"] } };
    },
    sessionTurnFields: async (_: unknown, history: unknown[], id: string) => ({
      session_id: id,
      messages: history,
    }),
    userMessage: (id: string) => ({ id }),
    assistantMessage: (id: string) => ({ id }),
  },
  "../lib/chat-hold": hold,
  "../lib/lora-fit": loraFit,
  "./chat-base": chatBase,
  "./quants": quants,
  "../lib/bench-math": math,
});

const loaded = async () => ({ model: MODEL });
/** A load that only ends when its request is dropped, as a slow one does for the page. */
const hangs = (signal?: AbortSignal) =>
  new Promise<Body>((_, reject) =>
    signal?.addEventListener("abort", () => reject(signal.reason), { once: true }),
  );
const loads = () => calls.filter((c) => c.path === LOAD);
const KV_ROWS = [{ label: "f16", load: { cache_type_kv: "f16" } }];

function run(
  patch: Partial<math.BenchConfig> = {},
  signal = new AbortController().signal,
  events: Partial<Runner.RunnerEvents> = {},
) {
  const config = {
    sweep: "kv",
    variants: KV_ROWS,
    baseline: null,
    promptSet: "custom",
    customPrompt: "hello",
    rotatePrompts: false,
    maxTokens: 8,
    warmup: 0,
    repetitions: 1,
    temperature: 0.7,
    seed: 1,
    restoreAfter: true,
    ...patch,
  } as math.BenchConfig;
  const quiet = { onStart() {}, onOutcome() {}, onResult() {}, onProgress() {} };
  return runBenchmark(config, { ...quiet, ...events, leaseHolder: HOLDER }, signal);
}

beforeEach(() => {
  calls = [];
  onLoad = loaded;
  onChat = null;
  kept = {};
  caps = {};
  disk = { Q4_K_M: 1e9, Q8_0: 2e9 };
  gpuGb = 24;
  saved = {};
  chatState.disableVision = false;
  system = {};
  hardware = {};
  adopted = [];
  chatState.params.checkpoint = MODEL;
  chatState.chatTemplateOverride = TEMPLATE;
  chatState.loadedLlamaExtraArgs = null;
  chatState.nParallel = null;
  chatState.customContextLength = chatState.loadedCustomContextLength = null;
  chatState.kvCacheDtype = null;
  chatState.loadedParallelSlots = null;
  chatState.loadedEffectiveKvCacheDtype = null;
  chatState.reasoningBudget = chatState.loadedReasoningBudget = -1;
  chatState.reasoningBudgetMessage = chatState.loadedReasoningBudgetMessage = "";
  flags = { defaultParallelSlots: 2, parallelSlotsClamped: false };
  status = {
    active_model: MODEL,
    gguf_variant: "Q4_K_M",
    is_gguf: true,
    chat_template_override: TEMPLATE,
  };
});

test("rows and the restore keep chat's custom template and Engram precision", async () => {
  const { outcomes } = await run();
  assert.equal(outcomes[0].state, "done");
  assert.equal(loads().length, 2);
  for (const { body } of loads()) {
    assert.equal(body.chat_template_override, TEMPLATE);
    assert.equal(body.engram_precision, "Q8_0");
  }
});

test("a tab opened on Benchmarks takes the loaded model's settings before the first row", async () => {
  chatState.params.checkpoint = "";
  chatState.chatTemplateOverride = "";
  await run();
  assert.equal(adopted.length, 1);
  assert.deepEqual(loads().map((c) => c.body.chat_template_override), [TEMPLATE, TEMPLATE]);
});

test("a model reloaded elsewhere is restored with its new settings, not the sheet's old ones", async () => {
  chatState.kvCacheDtype = "f16";
  status = { ...status, cache_type_kv: "q8_0" };
  await run({ sweep: "context", variants: [{ label: "4K", load: { max_seq_length: 4096 } }] });
  assert.deepEqual(loads().map((c) => c.body.cache_type_kv), ["q8_0", "q8_0"]);
});

test("a context this tab forgot is restored, and one set back to Auto is not", async () => {
  const restored = () => loads().at(-1)?.body.max_seq_length;
  status = { ...status, requested_context_length: 4096, context_length: 4096 };
  // The run says what its rows loaded with, not the Auto this tab shows.
  assert.equal(recorded(await run()).max_seq_length, "4K");
  assert.equal(restored(), 4096);
  status = { ...status, requested_context_length: 0 };
  assert.equal(recorded(await run()).max_seq_length, "Auto");
  assert.equal(restored(), 0);
  // An edit made on the page and not loaded yet.
  chatState.loadedCustomContextLength = 4096;
  status = { ...status, requested_context_length: 4096 };
  await run();
  assert.equal(restored(), 0);
});

test("a run on Vulkan records the card that held the model", async () => {
  // Read off a PC with both cards: Vulkan lists the small one first, torch may list either first.
  const card = (index: number, name: string, gb: number) => ({ index, name, memory_total_gb: gb });
  const small = card(0, "AMD Radeon RX6500 XT", 3.98);
  const big = card(1, "AMD Radeon RX 5700 XT", 7.98);
  const recorded = async (held: Body | null) => {
    status = { ...status, resident_vulkan_mib: held };
    const { meta } = await run();
    return [meta.gpu, meta.vramGb];
  };
  hardware = { gpu: { gpu_name: small.name, vram_total_gb: small.memory_total_gb } };
  system = { inference_gpu: { available: true, devices: [small, big] } };
  assert.deepEqual(await recorded({ "1": 973 }), [big.name, 7.98]);
  assert.deepEqual((await recorded({ "0": 200, "1": 973 }))[0], `${small.name} + ${big.name}`);
  system = { inference_gpu: { available: true, devices: [big, { ...big, index: 2 }] } };
  assert.deepEqual(await recorded({ "1": 500, "2": 500 }), [`2× ${big.name}`, 15.96]);
  // The card list failed to load: no name beats the wrong one.
  system = {};
  assert.deepEqual(await recorded({ "1": 973 }), [null, null]);
  // Off Vulkan nothing says which card, so torch's name stays.
  assert.deepEqual(await recorded(null), [small.name, 3.98]);
});

test("another model runs without chat's template, and the restore still has it", async () => {
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path };
    return loaded();
  };
  await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" });
  const [swap, row, restore] = loads().map((c) => c.body);
  assert.equal(swap.chat_template_override ?? null, null);
  assert.equal(row.chat_template_override ?? null, null);
  assert.equal(restore.model_path, MODEL);
  assert.equal(restore.chat_template_override, TEMPLATE);
});

test("Stop during a load cancels that load on the server before the restore", async () => {
  const stop = new AbortController();
  onLoad = async (_, signal) => {
    if (loads().length > 1) return loaded();
    setImmediate(() => stop.abort());
    return hangs(signal);
  };
  await run({}, stop.signal);
  const order = calls.filter((c) => c.path === LOAD || c.path === UNLOAD);
  assert.deepEqual(order.map((c) => c.path), [LOAD, UNLOAD, LOAD]);
  const cancel = order[1];
  assert.equal(cancel.body.cancel_load_request_id, loads()[0].body.load_request_id);
  assert.equal(cancel.headers["X-Unsloth-Bench-Lease"], HOLDER);
});

test("a load past its time limit does not skip the rows after it", async () => {
  const real = page.setTimeout;
  // Only the 8-minute load limit is shortened.
  page.setTimeout = (fn, ms) => real(fn, ms === 480_000 ? 10 : ms);
  onLoad = async (_, signal) => (loads().length === 1 ? hangs(signal) : loaded());
  const variants = [8192, 16384].map((n) => ({ label: `${n}`, load: { max_seq_length: n } }));
  try {
    status = { ...status, context_length: 16384 };
    const { outcomes } = await run({ sweep: "context", variants });
    assert.equal(outcomes[0].state, "error");
    assert.doesNotMatch(outcomes[0].reason ?? "", /out of memory/);
    assert.equal(loads()[1].body.max_seq_length, 16384);
  } finally {
    page.setTimeout = real;
  }
});

test("a tab closed mid-sweep sends the restore as it goes, and only then", async () => {
  onLoad = async () => {
    if (loads().length === 1) page.dispatchEvent(new Event("pagehide"));
    return loaded();
  };
  await run();
  const closing = loads().filter((c) => c.keepalive);
  assert.equal(closing.length, 1);
  assert.equal(closing[0].body.chat_template_override, TEMPLATE);
  assert.equal(closing[0].body.model_path, MODEL);
  assert.equal(closing[0].headers["X-Unsloth-Bench-Lease"], HOLDER);
  const before = calls.length;
  page.dispatchEvent(new Event("pagehide"));
  assert.equal(calls.length, before);
});

test("the close handler is reported before anything loads, so the store can release after it", async () => {
  // The store registered its release before the runner started, and moves it on this event.
  let restoresBefore = -1;
  const release = () => {
    restoresBefore = loads().filter((c) => c.keepalive).length;
  };
  page.addEventListener("pagehide", release);
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    if (loads().length === 1) page.dispatchEvent(new Event("pagehide"));
    return loaded();
  };
  const onCloseHandled = () => {
    page.removeEventListener("pagehide", release);
    page.addEventListener("pagehide", release);
  };
  try {
    await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" }, undefined, { onCloseHandled });
  } finally {
    page.removeEventListener("pagehide", release);
  }
  assert.equal(restoresBefore, 1);
});

test("a GGUF from the desktop file picker is refused before anything loads", async () => {
  status = { ...status, native_load_id: "abc" };
  await assert.rejects(run(), /opened with the file picker/);
  const other = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  await assert.rejects(run(other), /opened with the file picker/);
  assert.equal(loads().length, 0);
  // Another model with no restore never reloads it.
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    return loaded();
  };
  const { outcomes } = await run({ ...other, restoreAfter: false });
  assert.equal(outcomes[0].state, "done");
});

test("a sweep never replaces a model on another backend that it could not put back", async () => {
  const swap = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  for (const other of [{ is_gguf: false, load_in_4bit: false }, { engine: "strata" }]) {
    status = { active_model: MODEL, gguf_variant: null, is_gguf: true, ...other };
    await assert.rejects(run(swap), /can't put it back/);
    await assert.rejects(run(), /runs on another backend/);
    assert.equal(loads().length, 0);
  }
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    return loaded();
  };
  const { outcomes } = await run({ ...swap, restoreAfter: false });
  assert.equal(outcomes[0].state, "done");
});

test("a KV sweep keeps chat's ngram tuning on every row", async () => {
  chatState.loadedLlamaExtraArgs = math.ngramArgs({ match: 12, min: 8 });
  await run();
  for (const { body } of loads())
    assert.deepEqual(body.llama_extra_args, chatState.loadedLlamaExtraArgs);
});

test("a row that fails on a tool approval closes its open stream before the next load", async () => {
  let reply: AbortSignal | undefined;
  onChat = (signal) => {
    reply = signal;
    const event = { type: "tool_start", tool_name: "python", awaiting_confirmation: true };
    return new Response(
      new ReadableStream({
        start: (c) => c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`)),
      }),
    );
  };
  onLoad = async () => {
    if (reply) assert.equal(reply.aborted, true);
    return loaded();
  };
  const { outcomes } = await run();
  assert.match(outcomes[0].reason ?? "", /waiting for approval/);
  assert.equal(reply?.aborted, true);
  assert.equal(loads().length, 2);
});

test("a slots sweep judges its one-slot row on wall time, as it does the others", async () => {
  // 8 tokens at a 4000 tok/s decode rate behind a 50 ms prompt.
  onChat = () => {
    const chunk = {
      choices: [{ delta: { content: "hi" }, finish_reason: "stop" }],
      timings: { predicted_per_second: 4000, predicted_n: 8 },
    };
    return new Response(
      new ReadableStream({
        start: (c) =>
          void setTimeout(() => {
            c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`));
            c.close();
          }, 50),
      }),
    );
  };
  const variants = [1, 2].map((n) => ({ label: `${n}`, load: { n_parallel: n } }));
  const { outcomes } = await run({ sweep: "parallel", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done"]);
});

test("a picked model kept loaded beside the primary is the one measured", async () => {
  const other = "unsloth/other-GGUF";
  kept[`${other}:Q8_0`] = { active_model: other, gguf_variant: "Q8_0", is_gguf: true };
  const result = await run({ tuneModel: other, tuneVariant: "Q8_0" });
  assert.equal(result.model, other);
  assert.deepEqual(loads().map((c) => c.body.model_path), [other, other, MODEL]);
});

test("a picked model loads with its own Vision setting, not the one chat's model has", async () => {
  const other = "unsloth/other-GGUF";
  const vision = async () => {
    calls = [];
    status = { ...status, active_model: MODEL };
    const { base } = await run({ tuneModel: other, tuneVariant: "Q8_0" });
    return [loads().map((c) => c.body.disable_vision), base?.find((b) => b.field === "disable_vision")?.value];
  };
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path, gguf_variant: body.gguf_variant };
    return loaded();
  };
  chatState.disableVision = true;
  assert.deepEqual(await vision(), [[false, false, true], "on"]);
  saved[`${other}:Q8_0`] = { disableVision: true };
  chatState.disableVision = false;
  assert.deepEqual(await vision(), [[true, true, false], "off"]);
});

test("another quant takes the Vision setting chat would switch to, chat's own keeps the sheet's", async () => {
  onLoad = async (body) => {
    await servesQuants(body);
    status.is_vision = !body.disable_vision;
    return { model: String(body.model_path) };
  };
  const vision = async () => {
    calls = [];
    const done = await run({ sweep: "none", variants: await quantRows() });
    assert.deepEqual(done.outcomes.map((o) => o.state), ["done", "done"]);
    return [
      loads().map((c) => [c.body.gguf_variant, c.body.disable_vision]),
      done.base?.find((b) => b.field === "disable_vision")?.value,
    ];
  };
  const sent = (small: boolean, big: boolean) => [["Q4_K_M", small], ["Q8_0", big], ["Q4_K_M", small]];
  // Turned off in chat for the loaded quant only: chat turns it back on when it switches.
  chatState.disableVision = true;
  assert.deepEqual(await vision(), [sent(true, false), "each quant's own"]);
  saved[`${MODEL}:Q8_0`] = { disableVision: true };
  assert.deepEqual(await vision(), [sent(true, true), "off"]);
  chatState.disableVision = false;
  assert.deepEqual(await vision(), [sent(false, true), "each quant's own"]);
});

const applier = () =>
  loadWithStubs<typeof Apply>(api("apply-to-chat"), {
    "@/features/chat": {
      ...chat,
      useChatRuntimeStore: Object.assign(() => undefined, chat.useChatRuntimeStore, { setState: () => {} }),
    },
    "../lib/bench-math": math,
    "./chat-base": chatBase,
  }).applyVariantToChat;

test("applying a quant's row loads it with that quant's Vision setting", async () => {
  onLoad = servesQuants;
  chatState.disableVision = true;
  const applyVariantToChat = applier();
  // A run of several quants has none of its own.
  for (const row of await quantRows()) await applyVariantToChat(row, MODEL, null);
  saved[`${MODEL}:Q8_0`] = { disableVision: true };
  status.gguf_variant = "Q4_K_M";
  await applyVariantToChat((await quantRows())[1], MODEL, null);
  assert.deepEqual(loads().map((c) => [c.body.gguf_variant, c.body.disable_vision]), [
    ["Q4_K_M", true],
    ["Q8_0", false],
    ["Q8_0", true],
  ]);
});

test("applying a row to another model leaves chat's adapters behind", async () => {
  onLoad = servesQuants;
  chatState.loadedLlamaExtraArgs = ["--no-warmup", "--lora", "/loras/mine.gguf"];
  const apply = applier();
  const [row] = await quantRows();
  await apply(row, "unsloth/other-GGUF", null);
  status = { ...status, active_model: MODEL, gguf_variant: "Q4_K_M" };
  await apply(row, MODEL, null);
  assert.deepEqual(loads().map((c) => c.body.llama_extra_args), [
    ["--no-warmup"],
    ["--no-warmup", "--lora", "/loras/mine.gguf"],
  ]);
});

test("Benchmarks reads chat's own model, not the primary one", async () => {
  const mine = "unsloth/mine-GGUF";
  chatState.params.checkpoint = mine;
  kept[mine] = kept[`${mine}:Q4_K_M`] = { active_model: mine, gguf_variant: "Q4_K_M", is_gguf: true };
  await run();
  assert.equal(chatState.params.checkpoint, mine);
  assert.deepEqual(loads().map((c) => c.body.model_path), [mine, mine]);
});

test("an ngram sweep skips the combined rows a legacy build would run identically", async () => {
  caps = { ngram_mod_flavor: "legacy" };
  const step = (min: number) => math.ngramArgs({ match: 24, min });
  const variants = [
    { label: "ngram", load: { speculative_type: "ngram", llama_extra_args: step(8) } },
    { label: "both", load: { speculative_type: "mtp+ngram", llama_extra_args: step(8) } },
  ];
  onLoad = async (body) => {
    status = { ...status, speculative_type: body.speculative_type };
    return loaded();
  };
  const legacy = await run({ sweep: "ngram", variants });
  assert.deepEqual(legacy.outcomes.map((o) => o.state), ["done", "skipped"]);
  caps = { ngram_mod_flavor: "new" };
  const current = await run({ sweep: "ngram", variants });
  assert.deepEqual(current.outcomes.map((o) => o.state), ["done", "done"]);
});

test("a chat-session sweep reads chat once and gives each conversation its own sandbox", async () => {
  snapshots = 0;
  const finished = await run({ promptSet: "session", repetitions: 2 });
  assert.equal(snapshots, 1);
  assert.deepEqual(finished.meta.chat, { tools: ["python"] });
  const turns = calls.filter((c) => c.path === "/v1/chat/completions").map((c) => String(c.body.session_id));
  const ids = [...new Set(turns)];
  assert.ok(ids.length > 1);
  for (const id of ids) assert.equal(turns.filter((x) => x === id).length, math.SESSION_TURNS);
  assert.deepEqual(deleted, { ids, deleteFiles: true });
});

test("a context row whose KV fell back at start-up is skipped, with chat's KV set by hand", async () => {
  chatState.kvCacheDtype = "q4_0";
  status = { ...status, cache_type_kv: "q4_0", cache_type_kv_served: "q4_0" };
  onLoad = async (body) => {
    const fell = body.max_seq_length === 16384;
    status = { ...status, context_length: body.max_seq_length, cache_type_kv_served: fell ? "q4_0/f16" : "q4_0" };
    return loaded();
  };
  const rows = [8192, 16384].map((n) => ({ label: String(n), load: { max_seq_length: n } }));
  const { outcomes } = await run({ sweep: "context", variants: rows });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "skipped"]);
  assert.match(outcomes[1].reason ?? "", /KV q4_0\/f16 instead of the q4_0/);
});

const TLDR = { path: "/exports/tldr/tldr-lora-f16.gguf", name: "tldr", scale: 1 };
const ALPACA = { path: "C:\\loras\\alpaca.gguf", name: "alpaca", scale: 0.5 };

test("a LoRA sweep runs only each row's adapters, and chat gets its own back", async () => {
  const own = ["--threads", "8", "--lora-scaled", "/mine/chat.gguf:0.75", "--lora", TLDR.path];
  chatState.loadedLlamaExtraArgs = own;
  const { outcomes } = await run({ sweep: "none", variants: math.loraVariants([TLDR, ALPACA]) });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done", "done", "done"]);
  const threads = ["--threads", "8"];
  const tldr = ["--lora", TLDR.path];
  const alpaca = ["--lora-scaled", `${ALPACA.path}:0.5`];
  assert.deepEqual(loads().map((c) => c.body.llama_extra_args), [
    threads,
    [...threads, ...tldr],
    [...threads, ...alpaca],
    [...threads, ...tldr, ...alpaca],
    own,
  ]);
  // Not a field the load route knows.
  assert.equal(loads().some((c) => "loras" in c.body), false);
});

test("a stopped LoRA sweep still puts chat's adapters back", async () => {
  chatState.loadedLlamaExtraArgs = ["--lora", "/mine/chat.gguf"];
  const stop = new AbortController();
  onLoad = async () => {
    if (loads().length === 1) stop.abort();
    return loaded();
  };
  await run({ sweep: "none", variants: math.loraVariants([TLDR]) }, stop.signal);
  assert.deepEqual(loads().at(-1)?.body.llama_extra_args, ["--lora", "/mine/chat.gguf"]);
});

test("with no adapters picked every sweep keeps the adapters chat has loaded on every row", async () => {
  const own = ["--lora", TLDR.path, "--lora-scaled", `${ALPACA.path}:0.5`];
  chatState.loadedLlamaExtraArgs = own;
  for (const sweep of math.SWEEP_KINDS) {
    calls = [];
    await run({ sweep, variants: math.sweepVariants(sweep, 8192).slice(0, 2) });
    assert.ok(loads().length >= (sweep === "none" ? 1 : 2), sweep);
    for (const { body } of loads())
      assert.deepEqual((body.llama_extra_args as string[]).slice(0, own.length), own, sweep);
  }
});

test("a model that is itself a LoRA is refused, since its adapter would sit under every row", async () => {
  status = { ...status, gguf_lora: "tldr-lora-f16.gguf" };
  await assert.rejects(run({ sweep: "none", variants: math.loraVariants([ALPACA]) }), /itself a LoRA adapter/);
  assert.equal(loads().length, 0);
  const { outcomes } = await run();
  assert.equal(outcomes[0].state, "done");
});

const quantRows = async () => math.quantVariants(await quants.listDownloadedQuants(MODEL));
/** The server as it is after each load: the quant asked for, at the context asked for. */
const servesQuants = async (body: Body) => {
  status = { ...status, active_model: body.model_path, gguf_variant: body.gguf_variant };
  if (body.max_seq_length) status.context_length = body.max_seq_length;
  return { model: String(body.model_path) };
};
const quantsLoaded = () => loads().map((c) => c.body.gguf_variant);

test("comparing quants loads each downloaded quant with chat's settings, then chat's own back", async () => {
  chatState.kvCacheDtype = "q8_0";
  status = { ...status, cache_type_kv: "q8_0", context_length: 32768, parallel_slots: 2 };
  onLoad = servesQuants;
  const done = await run({ sweep: "none", variants: await quantRows() });
  assert.deepEqual(done.outcomes.map((o) => [o.label, o.state]), [["Q4_K_M", "done"], ["Q8_0", "done"]]);
  assert.deepEqual(quantsLoaded(), ["Q4_K_M", "Q8_0", "Q4_K_M"]);
  const [small, big, restore] = loads().map((c) => c.body);
  for (const row of [small, big]) {
    assert.equal(row.model_path, MODEL);
    assert.equal(row.cache_type_kv, "q8_0");
    assert.equal(row.chat_template_override, TEMPLATE);
    // Auto would give the smaller file a bigger window.
    assert.equal(row.max_seq_length, 32768);
    assert.equal(row.n_parallel, 2);
  }
  // Chat's Auto context stays Auto, not the size the rows were held at.
  assert.equal(restore.max_seq_length, 0);
  assert.equal(restore.n_parallel ?? null, null);
  assert.equal(done.ggufVariant, null);
});

test("a slot count this tab forgot is kept on every quant and the restore", async () => {
  status = { ...status, requested_parallel_slots: 4, parallel_slots: 4 };
  onLoad = servesQuants;
  // Picked from the model list as another quant, it is still chat's own model.
  await run({ sweep: "none", variants: await quantRows(), tuneModel: MODEL, tuneVariant: "Q8_0" });
  assert.deepEqual(loads().map((c) => [c.body.gguf_variant, c.body.n_parallel]), [
    ["Q4_K_M", 4],
    ["Q8_0", 4],
    ["Q4_K_M", 4],
  ]);
});

test("each quant's prompts go to that quant, not to whichever the repo id last meant", async () => {
  onLoad = servesQuants;
  await run({ sweep: "none", variants: await quantRows() });
  const asked = calls.filter((c) => c.path === "/v1/chat/completions").map((c) => c.body.model);
  assert.deepEqual(asked, [`${MODEL}:Q4_K_M`, `${MODEL}:Q8_0`]);
});

test("Stop while comparing quants still puts chat's quant back", async () => {
  status = { ...status, gguf_variant: "Q8_0" };
  chatState.activeGgufVariant = "Q8_0";
  const stop = new AbortController();
  onLoad = async (body) => {
    if (loads().length === 1) stop.abort();
    return servesQuants(body);
  };
  try {
    await run({ sweep: "none", variants: await quantRows() }, stop.signal);
  } finally {
    chatState.activeGgufVariant = "Q4_K_M";
  }
  assert.equal(quantsLoaded().at(-1), "Q8_0");
});

test("a quant deleted mid-run is skipped, never downloaded again", async () => {
  const variants = await quantRows();
  onLoad = async (body) => {
    if (body.gguf_variant === "Q4_K_M") delete disk.Q8_0;
    return servesQuants(body);
  };
  const { outcomes } = await run({ sweep: "none", variants });
  assert.equal(outcomes[1].state, "skipped");
  assert.match(outcomes[1].reason ?? "", /no longer downloaded/);
  assert.deepEqual(quantsLoaded(), ["Q4_K_M", "Q4_K_M"]);
});

test("chat's own quant deleted mid-run is reported, not downloaded by the restore", async () => {
  const variants = await quantRows();
  onLoad = async (body) => {
    if (body.gguf_variant === "Q8_0") delete disk.Q4_K_M;
    return servesQuants(body);
  };
  let failed = "";
  await run({ sweep: "none", variants }, undefined, { onRestoreError: (m) => void (failed = m) });
  assert.match(failed, /Q4_K_M is no longer downloaded/);
  assert.deepEqual(quantsLoaded(), ["Q4_K_M", "Q8_0"]);
});

test("a tab closed after chat's own quant was deleted doesn't download it as it goes", async () => {
  disk = { Q4_K_M: 1e9, Q6_K: 1.5e9, Q8_0: 2e9 };
  const variants = await quantRows();
  onLoad = async (body) => {
    if (body.gguf_variant === "Q6_K") delete disk.Q4_K_M;
    if (body.gguf_variant === "Q8_0") page.dispatchEvent(new Event("pagehide"));
    return servesQuants(body);
  };
  await run({ sweep: "none", variants });
  assert.deepEqual(quantsLoaded(), ["Q4_K_M", "Q6_K", "Q8_0"]);
});

test("a run that could only put chat's quant back by downloading it doesn't start", async () => {
  const variants = await quantRows();
  delete disk.Q4_K_M;
  onLoad = servesQuants;
  await assert.rejects(run({ sweep: "none", variants }), /Q4_K_M, which chat has loaded, is no longer downloaded/);
  assert.deepEqual(quantsLoaded(), []);
  // Nothing to put back, so nothing to refuse.
  await run({ sweep: "none", variants, restoreAfter: false });
  assert.deepEqual(quantsLoaded(), ["Q8_0"]);
});

test("a quant too big for the machine is skipped with the picker's reason, before it loads", async () => {
  gpuGb = 3;
  onLoad = servesQuants;
  const { outcomes } = await run({ sweep: "none", variants: await quantRows() });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "skipped"]);
  assert.equal(outcomes[1].reason, "exceeds memory");
  assert.ok(!quantsLoaded().includes("Q8_0"));
});

test("once a quant runs out of memory, the bigger ones are not tried", async () => {
  disk = { Q4_K_M: 1e9, Q6_K: 1.5e9, Q8_0: 2e9 };
  onLoad = async (body) => {
    if (body.gguf_variant === "Q6_K") throw new Error("CUDA out of memory");
    return servesQuants(body);
  };
  const { outcomes } = await run({ sweep: "none", variants: await quantRows() });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "error", "skipped"]);
  assert.match(outcomes[2].reason ?? "", /smaller quant already ran out of memory/);
  assert.deepEqual(quantsLoaded(), ["Q4_K_M", "Q6_K", "Q4_K_M"]);
});

test("comparing another model's quants switches on a downloaded quant and holds its context", async () => {
  const other = "unsloth/other-GGUF";
  onLoad = async (body) => {
    await servesQuants(body);
    status.context_length = body.max_seq_length || 8192;
    return { model: String(body.model_path) };
  };
  // The picked quant was never downloaded.
  await run({ sweep: "none", variants: await quantRows(), tuneModel: other, tuneVariant: "BF16" });
  const sent = loads().map((c) => [c.body.model_path, c.body.gguf_variant, c.body.max_seq_length]);
  assert.deepEqual(sent, [
    [other, "Q4_K_M", 0],
    [other, "Q4_K_M", 8192],
    [other, "Q8_0", 8192],
    [MODEL, "Q4_K_M", 0],
  ]);
});

/** Every downloaded quant at each of these settings. */
const quantsTimes = async (rows: math.Variant[]) => math.combineRows([await quantRows(), rows]);

test("quants with a setting run every row of one quant before the next", async () => {
  onLoad = servesQuants;
  const variants = await quantsTimes([8192, 16384].map((n) => ({ label: `${n / 1024}K`, load: { max_seq_length: n } })));
  const done = await run({ sweep: "context", variants });
  assert.deepEqual(done.outcomes.map((o) => [o.label, o.state]), [
    ["Q4_K_M \u00b7 8K", "done"],
    ["Q4_K_M \u00b7 16K", "done"],
    ["Q8_0 \u00b7 8K", "done"],
    ["Q8_0 \u00b7 16K", "done"],
  ]);
  assert.deepEqual(loads().map((c) => [c.body.gguf_variant, c.body.max_seq_length]), [
    ["Q4_K_M", 8192],
    ["Q4_K_M", 16384],
    ["Q8_0", 8192],
    ["Q8_0", 16384],
    ["Q4_K_M", 0],
  ]);
});

test("a setting that ran out of memory on a quant is skipped on bigger ones, the others still run", async () => {
  onLoad = async (body) => {
    if (body.max_seq_length === 16384) throw new Error("CUDA out of memory");
    return servesQuants(body);
  };
  const variants = await quantsTimes([8192, 16384].map((n) => ({ label: `${n}`, load: { max_seq_length: n } })));
  const { outcomes } = await run({ sweep: "context", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "error", "done", "skipped"]);
  assert.match(outcomes[3].reason ?? "", /smaller quant already ran out of memory/);
});

test("whether a drafter can run is asked for each quant, not once for the model", async () => {
  onLoad = async (body) => {
    status = { ...status, speculative_type: body.speculative_type };
    return servesQuants(body);
  };
  const variants = await quantsTimes([
    { label: "Off", load: { speculative_type: "off" } },
    { label: "DFlash", load: { speculative_type: "dflash" } },
  ]);
  const lacks = `${MODEL}:Q8_0`;
  Object.defineProperty(caps, "toJSON", {
    value: () => {
      const asked = new URL(calls.at(-1)!.path, "http://x").searchParams.get("model");
      return asked === lacks ? { drafters: { dflash: { available: false, reason: "no head" } } } : {};
    },
  });
  const { outcomes } = await run({ sweep: "spec", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done", "done", "skipped"]);
});

test("one quant other than chat's is saved as that quant", async () => {
  onLoad = servesQuants;
  const variants = math.combineRows([(await quantRows()).slice(1), KV_ROWS]);
  const done = await run({ variants });
  assert.deepEqual(done.outcomes.map((o) => [o.label, o.state]), [["f16", "done"]]);
  assert.equal(done.ggufVariant, "Q8_0");
  assert.deepEqual(quantsLoaded(), ["Q8_0", "Q4_K_M"]);
});

const byQuant = async (loras: math.BenchLora[]) =>
  math.combineRows([await quantRows(), math.loraVariants(loras), math.sweepVariants("none")]);

test("two quants with two adapters load each quant with each choice, one quant at a time", async () => {
  disk = { Q8_0: 2e9, Q4_K_M: 1e9 };
  onLoad = servesQuants;
  const { outcomes } = await run({ sweep: "none", variants: await byQuant([TLDR, ALPACA]) });
  assert.deepEqual(outcomes.map((o) => o.state), Array(8).fill("done"));
  assert.deepEqual(quantsLoaded().slice(0, 8), [...Array(4).fill("Q4_K_M"), ...Array(4).fill("Q8_0")]);
  const args = loads().map((c) => c.body.llama_extra_args);
  assert.deepEqual(args.slice(0, 4), args.slice(4, 8));
  assert.deepEqual(args[3], ["--lora", TLDR.path, "--lora-scaled", `${ALPACA.path}:0.5`]);
});

test("an adapter known to be for another model is never loaded, on any quant", async () => {
  disk = { Q8_0: 2e9, Q4_K_M: 1e9 };
  onLoad = servesQuants;
  const other = { ...TLDR, baseModel: "Qwen/Qwen3-14B" };
  const { outcomes } = await run({ sweep: "none", variants: await byQuant([other, ALPACA]) });
  assert.deepEqual(outcomes.map((o) => o.state), Array(2).fill(["done", "skipped", "done", "skipped"]).flat());
  for (const o of outcomes.filter((x) => x.state === "skipped"))
    assert.equal(o.reason, "tldr was made for Qwen3-14B, not this model");
  assert.equal(loads().some((c) => JSON.stringify(c.body).includes(TLDR.path)), false);
});

test("an adapter llama.cpp turns down is tried once, then skipped on every quant", async () => {
  disk = { Q8_0: 2e9, Q4_K_M: 1e9 };
  onLoad = async (body) => {
    if ((body.llama_extra_args as string[]).includes(TLDR.path))
      throw new Error("llama-server failed to start. LoRA tensor 'blk.0' has unexpected shape (hint: maybe wrong base model?)");
    return servesQuants(body);
  };
  const { outcomes } = await run({ sweep: "none", variants: await byQuant([TLDR, ALPACA]) });
  assert.deepEqual(outcomes.map((o) => o.state), Array(2).fill(["done", "skipped", "done", "skipped"]).flat());
  assert.equal(outcomes[1].reason, "tldr was made for another model");
  assert.equal(loads().filter((c) => (c.body.llama_extra_args as string[]).includes(TLDR.path)).length, 1);
});

test("a refused stack with no adapter named is tried once, and neither adapter is blamed alone", async () => {
  disk = { Q8_0: 2e9, Q4_K_M: 1e9 };
  onLoad = async (body) => {
    if (JSON.stringify(body).includes(TLDR.path)) throw new Error("model arch and LoRA arch mismatch");
    return servesQuants(body);
  };
  const rows = (await byQuant([TLDR, ALPACA])).filter((v) => v.load.loras?.length !== 1);
  const { outcomes } = await run({ sweep: "none", variants: rows });
  assert.deepEqual(outcomes.map((o) => o.state), Array(2).fill(["done", "skipped"]).flat());
  assert.equal(outcomes[3].reason, "tldr or alpaca was made for another model");
  assert.equal(loads().filter((c) => JSON.stringify(c.body).includes(TLDR.path)).length, 1);
});

test("a model picked in the header doesn't get the adapters of the one chat has loaded", async () => {
  chatState.loadedLlamaExtraArgs = ["--threads", "8", "--lora", TLDR.path];
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path, gguf_variant: body.gguf_variant ?? null };
    return { model: String(body.model_path) };
  };
  const done = await run({ sweep: "kv", variants: math.sweepVariants("kv"), tuneModel: "org/other-GGUF", tuneVariant: "Q4_K_M" });
  // The details say what the rows ran, not what chat had.
  assert.equal(recorded(done).llama_extra_args, "--threads 8");
  const before = chatBase.chatSettings(chatState as never, false, undefined, undefined, false);
  assert.equal(before.find((b) => b.field === "llama_extra_args")?.value, "--threads 8");
  const sent = loads().map((c) => c.body);
  assert.ok(sent.length > 3);
  for (const body of sent.slice(0, -1)) assert.deepEqual((body.llama_extra_args as string[]).slice(0, 3), ["--threads", "8"]);
  assert.deepEqual(sent.at(-1)?.llama_extra_args, ["--threads", "8", "--lora", TLDR.path]);
});

test("an adapter refused by another model skips its row, not the switch to that model", async () => {
  onLoad = async (body) => {
    if ((body.llama_extra_args as string[]).includes(TLDR.path)) throw new Error("maybe wrong base model?");
    status = { ...status, active_model: body.model_path, gguf_variant: body.gguf_variant ?? null };
    return { model: String(body.model_path) };
  };
  const variants = math.loraVariants([TLDR, ALPACA], { none: false, stacks: false });
  const { outcomes } = await run({ sweep: "none", variants, tuneModel: "org/other-GGUF", tuneVariant: "Q4_K_M" });
  assert.deepEqual(outcomes.map((o) => o.state), ["skipped", "done"]);
});

test("another quant of chat's model, picked in the header, keeps chat's adapters", async () => {
  chatState.loadedLlamaExtraArgs = ["--lora", TLDR.path];
  onLoad = servesQuants;
  assert.ok(loraFit.runsChatLoras(MODEL, status.active_model as string));
  await run({ sweep: "none", variants: math.sweepVariants("none"), tuneModel: MODEL, tuneVariant: "Q8_0" });
  assert.ok(quantsLoaded().includes("Q8_0"));
  for (const { body } of loads()) assert.deepEqual(body.llama_extra_args, ["--lora", TLDR.path]);
});

test("a base is compared by name, and a file on disk is left for llama.cpp to judge", () => {
  const { otherBase } = loraFit;
  assert.equal(otherBase("Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B-GGUF"), null);
  assert.equal(otherBase("Qwen/Qwen3-4B", "unsloth/Qwen3-0.6B-GGUF"), "Qwen3-4B");
  assert.equal(otherBase(null, "unsloth/Qwen3-0.6B-GGUF"), null);
  for (const file of ["/models/mine.gguf", "~/mine.gguf", "C:\\models\\mine.gguf"])
    assert.equal(otherBase("Qwen/Qwen3-0.6B", file), null, file);
});

const recorded = (r: math.BenchRun) => Object.fromEntries(r.base!.map((b) => [b.field, b.value]));

test("a reasoning budget the environment set stays unset on every row and the restore", async () => {
  // The Run settings page shows what was asked for: unlimited.
  chatState.reasoningBudget = chatState.loadedReasoningBudget = 2048;
  chatState.reasoningBudgetMessage = chatState.loadedReasoningBudgetMessage = "Wrap up.";
  const finished = await run();
  assert.equal(loads().length, 2);
  for (const { body } of loads()) {
    assert.equal(body.reasoning_budget, -1);
    assert.equal(body.reasoning_budget_message, "");
  }
  assert.equal(recorded(finished).reasoning_budget, "unlimited");
  assert.equal("reasoning_budget_message" in recorded(finished), false);
});

test("a slot count this tab forgot is kept on every row and the restore", async () => {
  status = { ...status, requested_parallel_slots: 4, parallel_slots: 4 };
  assert.equal(recorded(await run()).n_parallel, "4");
  assert.deepEqual(loads().map((c) => c.body.n_parallel), [4, 4]);
});

test("default slots are restored as Auto, and so is a count nothing can tell from the default", async () => {
  // The row holds the served count, so only the restore says what the model goes back to.
  const restored = () => loads().at(-1)?.body.n_parallel;
  status = { ...status, requested_parallel_slots: 2, parallel_slots: 2 };
  await run();
  assert.equal(restored(), null);
  status = { ...status, requested_parallel_slots: 4 };
  for (flags of [null, { defaultParallelSlots: 1, parallelSlotsClamped: true }]) {
    await run();
    assert.equal(restored(), null);
  }
});

test("a run records blank settings as the Run settings page shows them", async () => {
  chatState.loadedEffectiveKvCacheDtype = "q8_0";
  chatState.loadedParallelSlots = 2;
  const own = recorded(await run());
  assert.equal(own.cache_type_kv, "Auto (q8_0)");
  assert.equal(own.n_parallel, "Auto (2)");
  assert.equal(own.load_mode, "Auto");
  assert.equal(own.chat_template_override, "Custom");
  assert.equal(own.engram_precision, "Q8_0");
  // Another model loads without them, and chat's server says nothing about it.
  onLoad = async (body) => {
    status = { ...status, active_model: body.model_path };
    return loaded();
  };
  const other = recorded(await run({ tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" }));
  assert.equal(other.cache_type_kv, "Auto");
  assert.equal(other.n_parallel, "Auto");
  assert.equal("chat_template_override" in other, false);
  assert.equal("engram_precision" in other, false);
});
