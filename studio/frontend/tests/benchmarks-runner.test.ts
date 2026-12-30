// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import type * as Runner from "../src/features/benchmarks/api/bench-runner.ts";
import type * as ChatBase from "../src/features/benchmarks/api/chat-base.ts";
import type * as Engine from "../src/features/benchmarks/lib/bench-engine.ts";
import * as math from "../src/features/benchmarks/lib/bench-math.ts";
import * as sweeps from "../src/features/benchmarks/lib/engine-sweeps.ts";
import * as hold from "../src/features/benchmarks/lib/chat-hold.ts";
import * as managedEngine from "../src/lib/managed-engine.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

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
let answers: Record<string, unknown> = {};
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
  resolveInferenceCheckpointId: (st: Body) => st.model_identifier ?? st.active_model,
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
  if (path in answers) return Response.json(answers[path]);
  if (path.startsWith("/api/benchmarks/sweeps")) return Response.json(answers.sweeps ?? {});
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
const engine = loadWithStubs<typeof Engine>(
  new URL("../src/features/benchmarks/lib/bench-engine.ts", import.meta.url),
  { "@/lib/managed-engine": managedEngine },
);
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
const chatBase = loadWithStubs<typeof ChatBase>(api("chat-base"), {
  "../lib/engine-sweeps": sweeps,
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
  "@/lib/managed-engine": managedEngine,
  "../lib/bench-engine": engine,
  "../lib/bench-math": math,
});
const { runBenchmark } = loadWithStubs<typeof Runner>(api("bench-runner"), {
  "@/features/auth": { authFetch },
  "../lib/engine-sweeps": sweeps,
  "@/features/chat": chat,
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
  "../lib/bench-engine": engine,
  "../lib/chat-hold": hold,
  "./chat-base": chatBase,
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
  answers = {};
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

test("a GGUF picked while another engine is loaded runs on llama.cpp, and the engine comes back", async () => {
  const swap = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  status = { active_model: MODEL, gguf_variant: null, is_gguf: false, engine: "vllm", engine_seed: 7 };
  onLoad = async (body) => {
    if (body.engine !== "vllm")
      status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: true };
    return loaded();
  };
  const { outcomes } = await run(swap);
  assert.equal(outcomes[0].state, "done");
  const restore = loads().at(-1)?.body;
  assert.deepEqual([restore?.model_path, restore?.engine, restore?.engine_seed], [MODEL, "vllm", 7]);
});

test("a model that needed code approval is never swapped out with a restore owed", async () => {
  const swap = { tuneModel: "unsloth/other-GGUF", tuneVariant: "Q4_K_M" };
  status = { active_model: MODEL, is_gguf: false, engine: "vllm", requires_trust_remote_code: true };
  await assert.rejects(run(swap), /can't put it back/);
  assert.equal(loads().length, 0);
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

const AS_LOADED = { sweep: "loaded" as const, variants: math.sweepVariants("loaded") };
const reply = (timings: Body) => () => {
  const chunk = {
    choices: [{ delta: { content: "hi" }, finish_reason: "stop" }],
    usage: { completion_tokens: 8 },
    timings,
  };
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
};
const completions = () => calls.filter((c) => c.path === "/v1/chat/completions");

test("a vLLM model is measured as loaded, with no reload, and its speed is marked client-timed", async () => {
  status = { active_model: "Qwen/Qwen3.8-4B", is_gguf: false, engine: "vllm", context_length: 32768, engine_precision: "bf16", engine_parallelism: "data", engine_seed: 0 };
  answers["/api/engines"] = [{ engine: "vllm", name: "vLLM", installed_version: "0.30.0" }];
  answers["/api/llama/backend"] = { backend: "cuda", installed_tag: "b9999" };
  onChat = reply({ source: "studio", predicted_per_second: 62, predicted_n: 8 });
  const { outcomes, results, meta, base } = await run(AS_LOADED);
  assert.equal(outcomes[0].state, "done");
  assert.equal(calls.filter((c) => c.path === LOAD || c.path === UNLOAD).length, 0);
  assert.equal(completions()[0].body.model, "Qwen/Qwen3.8-4B");
  assert.equal(completions()[0].headers["X-Unsloth-Bench-Lease"], HOLDER);
  assert.deepEqual([results[0].tps, results[0].clientTps, results[0].loadMs], [null, 62, null]);
  assert.deepEqual([meta.engine, meta.engineVersion, meta.llamaTag], ["vLLM", "0.30.0", undefined]);
  const shown = Object.fromEntries((base ?? []).map((b) => [b.field, b.value]));
  assert.equal(shown.engine_precision, "BF16");
  assert.equal(shown.engine_parallelism, "Data");
  assert.equal(shown.engine_seed, "0");
  assert.equal(shown.max_seq_length, "32K");
  // Chat's llama.cpp sheet says nothing about this run.
  assert.equal(shown.cache_type_kv, undefined);
});

test("an NPU model gets no seed, goes by its load path, and may be slow", async () => {
  status = { active_model: "qwen3.8-4b-FLM", model_identifier: "lemonade:qwen3.8-4b-FLM", is_npu: true, is_gguf: false };
  answers["/api/npu/status"] = { hardware: { name: "XDNA 2" }, versions: { lemonade: "10.1.0" } };
  answers["/api/system/hardware"] = { gpu: { gpu_name: "Radeon 8060S", vram_total_gb: 96 } };
  onChat = reply({ predicted_per_second: 1.5, prompt_per_second: 200, predicted_n: 8 });
  const { outcomes, results, meta } = await run(AS_LOADED);
  assert.equal(outcomes[0].state, "done");
  assert.equal("seed" in completions()[0].body, false);
  assert.equal(completions()[0].body.model, "lemonade:qwen3.8-4b-FLM");
  assert.equal(results[0].tps, 1.5);
  assert.deepEqual([meta.engine, meta.gpu, meta.vramGb], ["AMD NPU", "XDNA 2", null]);
});

test("a GGUF from the desktop file picker can be measured as loaded", async () => {
  status = { ...status, native_load_id: "abc" };
  const { outcomes } = await run(AS_LOADED);
  assert.equal(outcomes[0].state, "done");
  assert.equal(completions()[0].body.seed, 1);
  assert.equal(loads().length, 0);
});

test("another model measured as loaded is loaded once, and chat's comes back", async () => {
  const other = "unsloth/other-GGUF";
  kept[`${other}:Q8_0`] = { active_model: other, gguf_variant: "Q8_0", is_gguf: true };
  const { outcomes } = await run({ ...AS_LOADED, tuneModel: other, tuneVariant: "Q8_0" });
  assert.equal(outcomes[0].state, "done");
  assert.deepEqual(loads().map((c) => c.body.model_path), [other, MODEL]);
});

test("a pick that another engine is serving is loaded on llama.cpp first, then goes back", async () => {
  status = { active_model: MODEL, gguf_variant: "Q4_K_M", is_gguf: false, engine: "strata" };
  onLoad = async (body) => {
    status = { active_model: body.model_path, gguf_variant: "Q4_K_M", is_gguf: !body.engine, engine: body.engine };
    return loaded();
  };
  const { outcomes } = await run({ tuneModel: MODEL, tuneVariant: "Q4_K_M" });
  assert.equal(outcomes[0].state, "done");
  assert.equal(loads()[0].body.engine, undefined);
  assert.equal(loads().at(-1)?.body.engine, "strata");
});

test("closing the tab during an as-loaded run reloads nothing", async () => {
  onChat = () => {
    page.dispatchEvent(new Event("pagehide"));
    return reply({ predicted_per_second: 50 })();
  };
  await run(AS_LOADED);
  assert.equal(calls.filter((c) => c.path === LOAD).length, 0);
});

const engineStatus = (body: Body): Body => ({ active_model: "org/model", is_gguf: false, context_length: 8192, ...body });
/** Each load changes the status the way the server would: asked settings echoed back. */
const echo = (extra: (body: Body) => Body = () => ({})) => async (body: Body) => {
  const { model_path: _path, max_seq_length: _ctx, ...asked } = body;
  status = { ...status, ...asked, ...extra(body) };
  return { model: "org/model" };
};
const offer = (engine: string, field: string, values: unknown[] | null): sweeps.EngineOffer => ({
  engine,
  name: engine,
  sweeps: [{ field, values: values as never }],
});

test("a vLLM precision sweep changes only precision, and the restore brings back every engine setting", async () => {
  status = engineStatus({
    engine: "vllm",
    engine_precision: "bf16",
    engine_kv_cache_dtype: "fp8",
    engine_gpu_memory_utilization: 0.7,
    engine_seed: 5,
    requested_context_length: 8192,
    requested_gpu_ids: [1],
  });
  onLoad = echo();
  onChat = reply({ source: "studio", predicted_per_second: 62, predicted_n: 8 });
  answers.sweeps = offer("vllm", "engine_precision", ["auto", "fp8"]);
  const variants = sweeps.engineVariants("precision", answers.sweeps as sweeps.EngineOffer);
  const { outcomes } = await run({ sweep: "precision", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done"]);
  const bodies = loads().map((c) => c.body);
  assert.deepEqual(bodies.map((b) => b.engine_precision), ["auto", "fp8", "bf16"]);
  for (const b of bodies) {
    assert.deepEqual(
      [b.engine, b.engine_kv_cache_dtype, b.engine_gpu_memory_utilization, b.engine_seed, b.max_seq_length, b.gpu_ids, b.load_in_4bit, b.force_reload],
      ["vllm", "fp8", 0.7, 5, 8192, [1], false, true],
    );
    // llama.cpp's own settings never reach another engine.
    for (const field of ["llama_extra_args", "cache_type_kv", "chat_template_override", "gpu_layers"])
      assert.equal(field in b, false, field);
  }
});

test("Strata's parallel sweep sends as many requests at once as the row allows", async () => {
  status = engineStatus({ engine: "strata", gguf_variant: "UD-IQ4_XS", engine_mtp: "auto", requested_context_length: 0 });
  onLoad = echo();
  answers.sweeps = offer("strata", "engine_parallel_requests", [1, 2]);
  const variants = sweeps.engineVariants("parallel", answers.sweeps as sweeps.EngineOffer);
  const { outcomes } = await run({ sweep: "parallel", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done"]);
  assert.equal(completions().length, 3);
  const bodies = loads().map((c) => c.body);
  // It sizes its own context, so the rows keep the loaded one; the restore lets it choose again.
  assert.deepEqual(bodies.map((b) => b.max_seq_length), [8192, 8192, 0]);
  assert.equal(bodies[0].gguf_variant, "UD-IQ4_XS");
});

test("an NPU power sweep reloads on the NPU, and a slow mode is not read as a spill", async () => {
  status = engineStatus({ model_identifier: "lemonade:org/model", is_npu: true, npu_power_mode: "turbo", npu_prefill_chunk_len: 512 });
  onLoad = echo((b) => ({ npu_power_mode: b.npu_power_mode === "default" ? null : b.npu_power_mode }));
  onChat = reply({ predicted_per_second: 1.5, predicted_n: 8 });
  answers.sweeps = offer("npu", "npu_power_mode", ["default", "powersaver"]);
  const variants = sweeps.engineVariants("power", answers.sweeps as sweeps.EngineOffer);
  const { outcomes } = await run({ sweep: "power", variants });
  assert.deepEqual(outcomes.map((o) => o.state), ["done", "done"]);
  const bodies = loads().map((c) => c.body);
  assert.deepEqual(bodies.map((b) => b.npu_power_mode), ["default", "powersaver", "turbo"]);
  assert.ok(bodies.every((b) => b.model_path === "lemonade:org/model" && b.npu_prefill_chunk_len === 512));
});

test("an MLX row the model can't run is skipped with the server's reason", async () => {
  status = engineStatus({ is_mlx: true, engine: "auto", load_in_4bit: true, mlx_kv_quant_requested: null, speculative_type: "auto", requested_context_length: 0 });
  onLoad = echo((b) => ({
    // What the backend reports for a cache it left alone.
    mlx_kv_quant: b.mlx_kv_quant === "8" ? "4" : "auto",
    mlx_kv_quant_reason: b.mlx_kv_quant === "4" ? "This model's cache cannot be quantized" : "",
  }));
  answers.sweeps = offer("mlx", "mlx_kv_quant", ["auto", "4", "tq-4", "8"]);
  const variants = sweeps.engineVariants("kv", answers.sweeps as sweeps.EngineOffer);
  const { outcomes } = await run({ sweep: "kv", variants });
  assert.deepEqual(outcomes.map((o) => [o.state, o.reason]), [
    ["done", undefined],
    ["skipped", "This model's cache cannot be quantized"],
    ["skipped", "MLX kept this model's KV cache unquantized"],
    ["skipped", "The server ran a KV cache of 4 instead of 8"],
  ]);
});

test("Vision turned off for an MLX model stays off on every row and the restore", async () => {
  // An adapter keeps its vision tower whatever was asked, so only `disable_vision` still says it.
  status = engineStatus({ is_mlx: true, engine: "auto", disable_vision: true, vision_disabled_by_user: false });
  onLoad = echo((b) => ({ mlx_kv_quant: b.mlx_kv_quant }));
  answers.sweeps = offer("mlx", "mlx_kv_quant", ["auto", "8"]);
  const variants = sweeps.engineVariants("kv", answers.sweeps as sweeps.EngineOffer);
  await run({ sweep: "kv", variants });
  assert.deepEqual(loads().map((c) => c.body.disable_vision), [true, true, true]);
});

test("a sweep the loaded engine doesn't take is refused before anything loads", async () => {
  status = engineStatus({ engine: "tabbyapi" });
  answers.sweeps = offer("tabbyapi", "max_seq_length", null);
  await assert.rejects(run(), /doesn't take this sweep's settings/);
  status = { active_model: MODEL, gguf_variant: "Q4_K_M", is_gguf: true };
  await assert.rejects(
    run({ sweep: "power", variants: [{ label: "Power", load: { npu_power_mode: "turbo" } }] }),
    /doesn't take this sweep's settings/,
  );
  assert.equal(loads().length, 0);
});

test("another engine's tab loads the same model there with its context, and chat's comes back", async () => {
  status = engineStatus({ engine: "vllm", requested_context_length: 4096, engine_seed: 7 });
  onLoad = async (body) => {
    status = engineStatus({ engine: body.engine, engine_seed: body.engine_seed });
    return { model: "org/model" };
  };
  const { outcomes } = await run({ ...AS_LOADED, engine: "sglang" });
  assert.equal(outcomes[0].state, "done");
  const [there, back] = loads().map((c) => c.body);
  assert.deepEqual(
    [there.model_path, there.engine, there.max_seq_length, there.engine_seed],
    ["org/model", "sglang", 4096, undefined],
  );
  assert.deepEqual([back.engine, back.engine_seed], ["vllm", 7]);
});

test("a model moved to MLX for a run keeps the Vision setting saved for it", async () => {
  const sent = async (engine: string) => {
    calls = [];
    status = engineStatus({ engine: "auto" });
    await run({ ...AS_LOADED, engine });
    return loads()[0].body.disable_vision;
  };
  onLoad = async (body) => {
    const own = !body.engine;
    status = engineStatus({ engine: body.engine ?? "auto", is_mlx: own && !status.is_mlx });
    return { model: "org/model" };
  };
  assert.equal(await sent("mlx"), false);
  saved["org/model:null"] = { disableVision: true };
  assert.equal(await sent("mlx"), true);
  // An installed engine has no such setting.
  assert.equal(await sent("vllm"), undefined);
});

test("a run on an engine never starts from files it can't load, or on an engine the server didn't use", async () => {
  status = engineStatus({ engine: "vllm" });
  await assert.rejects(run({ ...AS_LOADED, engine: "strata" }), /files don't fit this engine/);
  await assert.rejects(run({ ...AS_LOADED, engine: "npu" }), /Load an NPU model in chat/);
  assert.equal(loads().length, 0);
  await assert.rejects(run({ ...AS_LOADED, engine: "sglang" }), /on vLLM instead/);
  assert.equal(loads().at(-1)?.body.engine, "vllm");
});

test("the tab of the engine already loaded reloads nothing", async () => {
  status = engineStatus({ engine: "vllm" });
  await run({ ...AS_LOADED, engine: "vllm" });
  assert.equal(loads().length, 0);
});

test("a model picked for another engine never runs a context past its own window", async () => {
  status = engineStatus({ engine: "vllm" });
  onLoad = async (body) => {
    status = engineStatus({ engine: body.engine, context_length: body.max_seq_length || 8192 });
    return { model: "org/model" };
  };
  // The page may have built its rows before the model was downloaded.
  answers.sweeps = { ...offer("tabbyapi", "max_seq_length", null), context: 8192 };
  const variants = sweeps.engineVariants("context", answers.sweeps as sweeps.EngineOffer, 16384);
  const { outcomes } = await run({ sweep: "context", variants, engine: "tabbyapi", tuneModel: "org/model" });
  assert.deepEqual(outcomes.map((o) => [o.state, o.reason]), [
    ["done", undefined],
    ["done", undefined],
    ["skipped", "this model's own context window is 8K"],
  ]);
  assert.ok(loads().every((c) => Number(c.body.max_seq_length ?? 0) <= 8192));
});

test("weights the other engine can't read are refused before anything loads", async () => {
  status = engineStatus({ engine: "tabbyapi" });
  answers.sweeps = { engine: "vllm", name: "vLLM", sweeps: [], readable: false };
  await assert.rejects(run({ ...AS_LOADED, engine: "vllm" }), /can't read this model's weights/);
  assert.equal(loads().length, 0);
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
