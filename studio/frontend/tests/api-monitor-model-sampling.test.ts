// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import type { ApiModelOverride } from "../src/features/model-picker/api/model-overrides.ts";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const {
  describeSampling,
  forgottenSampling,
  overriddenSamplingFlags,
  samplingFlagsNote,
  parseSamplingDraft,
  readSamplingField,
  samplingDraft,
  saveModelSampling,
} = await import("../src/features/api-monitor/model-sampling.ts");
const { SAMPLING_FIELDS, SAMPLING_RANGES } = await import(
  "../src/features/chat/lib/sampling-memory.ts"
);
const { readAllSavedSampling, writeSavedSampling } = await import(
  "../src/features/chat/api/model-sampling-defaults-api.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

type Deps = Parameters<typeof saveModelSampling>[3];

function trace(write: () => Promise<void> = () => Promise.resolve()) {
  const calls: unknown[][] = [];
  const deps: Deps = {
    write: (modelId, sampling) => {
      calls.push(["write", modelId, sampling]);
      return write();
    },
    beginForget: (modelId, keys) => {
      calls.push(["beginForget", modelId, [...keys]]);
    },
    hydrate: () => {
      calls.push(["hydrate"]);
      return Promise.reject(new Error("offline"));
    },
    forget: (modelId, forgotten) => {
      calls.push(["forget", modelId, forgotten]);
    },
    remember: (modelId, patch) => {
      calls.push(["remember", modelId, patch]);
    },
    returnToRecommendation: (modelId, forgotten) => {
      calls.push(["return", modelId, forgotten]);
      return Promise.reject(new Error("status unavailable"));
    },
  };
  return { calls, deps };
}

test("a blank field follows the recommendation and a typed one is clamped as Chat's slider", () => {
  assert.equal(readSamplingField("temperature", "  "), null);
  assert.equal(readSamplingField("temperature", "warm"), undefined);
  assert.equal(readSamplingField("temperature", "3"), 2);
  assert.equal(readSamplingField("topP", "0.93"), 0.95);
  assert.equal(readSamplingField("topK", "20.4"), 20);
  assert.equal(readSamplingField("topK", "-1"), 0);
  assert.equal(readSamplingField("repetitionPenalty", "0.5"), 1);
  assert.equal(readSamplingField("presencePenalty", "0.27"), 0.3);
});

test("the draft shows saved values and blanks, and parses back to them", () => {
  const saved = { temperature: 0.3, topK: 20 };
  const draft = samplingDraft(saved);
  assert.equal(draft.temperature, "0.3");
  assert.equal(draft.topP, "");
  assert.deepEqual(parseSamplingDraft(draft), saved);
  assert.deepEqual(parseSamplingDraft(samplingDraft(null)), {});
  assert.equal(parseSamplingDraft({ ...draft, minP: "x" }), null);
});

test("forgotten is what was saved and is now blank", () => {
  assert.deepEqual(
    forgottenSampling({ temperature: 0.3, minP: 0.05, topK: 20 }, { topK: 40 }),
    { temperature: 0.3, minP: 0.05 },
  );
  assert.deepEqual(forgottenSampling(null, { topK: 40 }), {});
});

test("saving onto nothing writes the values and seeds Chat's memory", async () => {
  const { calls, deps } = trace();
  await saveModelSampling(
    "unsloth/Qwen3-8B-GGUF",
    { temperature: 0.3 },
    null,
    deps,
  );
  assert.deepEqual(calls, [
    ["write", "unsloth/Qwen3-8B-GGUF", { temperature: 0.3 }],
    ["remember", "unsloth/Qwen3-8B-GGUF", { temperature: 0.3 }],
  ]);
});

test("a saved Min P is remembered in Custom mode", async () => {
  const { calls, deps } = trace();
  await saveModelSampling("m", { minP: 0.05 }, null, deps);
  assert.deepEqual(calls.at(-1), [
    "remember",
    "m",
    { minP: 0.05, minPMode: "custom" },
  ]);
});

test("clearing a field forgets just that key, Min P with its mode, around the write", async () => {
  const { calls, deps } = trace();
  await saveModelSampling(
    "m",
    { topK: 40 },
    { temperature: 0.3, minP: 0.05, topK: 20 },
    deps,
  );
  assert.deepEqual(calls, [
    ["beginForget", "m", ["temperature", "minP", "minPMode"]],
    ["write", "m", { topK: 40 }],
    ["hydrate"],
    ["forget", "m", { temperature: 0.3, minP: 0.05 }],
    ["remember", "m", { topK: 40 }],
    ["return", "m", { temperature: 0.3, minP: 0.05 }],
  ]);
});

test("clearing every field forgets the model on the server and in Chat", async () => {
  const { calls, deps } = trace();
  await saveModelSampling("m", {}, { temperature: 0.3 }, deps);
  assert.deepEqual(
    calls.map(([name, , value]) => [name, value]),
    [
      ["beginForget", ["temperature"]],
      ["write", null],
      ["hydrate", undefined],
      ["forget", { temperature: 0.3 }],
      ["return", { temperature: 0.3 }],
    ],
  );
});

test("a failed write leaves Chat's memory alone and reaches the caller", async () => {
  const { calls, deps } = trace(() => Promise.reject(new Error("403")));
  await assert.rejects(
    saveModelSampling("m", { topK: 40 }, { temperature: 0.3 }, deps),
    /403/,
  );
  assert.deepEqual(
    calls.map(([name]) => name),
    ["beginForget", "write"],
  );
});

test("the API page and Chat's sliders share one set of ranges", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  const sampling = sheet.slice(
    sheet.indexOf('<CollapsibleSection label="Sampling"'),
    sheet.indexOf('<CollapsibleSection label="Tools"'),
  );
  for (const field of SAMPLING_FIELDS) {
    assert.ok(
      sampling.includes(`{...SAMPLING_RANGES.${field}}`),
      `${field} slider should take its range from SAMPLING_RANGES`,
    );
  }
  assert.deepEqual(SAMPLING_RANGES.topK, { min: 0, max: 100, step: 1 });
});

test("the summary names each saved value in Chat's words", () => {
  assert.deepEqual(describeSampling({ topK: 20, temperature: 0.3 }), [
    "Temperature 0.3",
    "Top K 20",
  ]);
  assert.deepEqual(describeSampling({}), []);
});

test("the list keeps only models with a usable saved value", async (t) => {
  t.after(() => setAuthFetchHandler(null));
  setAuthFetchHandler(
    () =>
      new Response(
        JSON.stringify({
          defaults: {
            "unsloth/Qwen3-8B-GGUF": { temperature: 0.3, top_k: 20 },
            "unsloth/gemma-3-4b-it-GGUF": { temperature: null },
          },
        }),
      ),
  );
  assert.deepEqual(await readAllSavedSampling(), {
    "unsloth/Qwen3-8B-GGUF": { temperature: 0.3, topK: 20 },
  });
});

test("a save sends every field, null for the ones left to the recommendation", async (t) => {
  t.after(() => setAuthFetchHandler(null));
  const bodies: unknown[] = [];
  setAuthFetchHandler((_url, init) => {
    bodies.push(JSON.parse(String(init?.body)));
    return new Response("{}");
  });
  await writeSavedSampling("m", { temperature: 0.3 });
  assert.deepEqual(bodies, [
    {
      model_id: "m",
      sampling: {
        temperature: 0.3,
        top_p: null,
        top_k: null,
        min_p: null,
        repetition_penalty: null,
        presence_penalty: null,
      },
    },
  ]);
});

test("the footer and the API page save through the same requests", () => {
  const imports =
    /\{\s*readRecommendedSampling,\s*(?:readSavedSampling,\s*)?writeSavedSampling,\s*\} from "[^"]*model-sampling-defaults-api";/;
  const footer = readSrc("features/chat/components/sampling-footer.tsx");
  assert.match(footer, imports);
  assert.doesNotMatch(footer, /authFetch/);
  assert.match(readSrc("features/api-monitor/model-sampling-save.ts"), imports);
});

test("Extra Arguments' sampling flags are named once each, as llama.cpp reads them", () => {
  assert.deepEqual(
    overriddenSamplingFlags([
      "--temp",
      "0.30",
      "--repeat-penalty",
      "1.1",
      "--temperature=0.4",
      "--temp",
      "0.5",
      "--frequency-penalty",
      "0.2",
      "-n",
      "512",
      "--ctx-size",
      "8192",
      "--top_k",
      "5",
      "--top-k=6",
      "-0.5",
    ]),
    ["--temp", "--repeat-penalty", "--temperature", "--top-k"],
  );
  assert.equal(samplingFlagsNote([]), null);
  assert.equal(
    samplingFlagsNote(["--temp"]),
    "--temp is this model's sampling default for API requests. Saved sampling, values a request sends and any UNSLOTH_SAMPLING_* pin win over it.",
  );
  assert.match(
    samplingFlagsNote(["--temp", "--top-k", "--repeat-penalty"]) ?? "",
    /^--temp, --top-k and --repeat-penalty are this model's sampling default for API requests\..* win over them\.$/,
  );
});

test("the load summary leaves Extra Arguments to their own line", () => {
  const source = readSrc(
    "features/api-monitor/components/saved-model-settings.tsx",
  );
  const describeOverride = new Function(
    `${stripTypeScriptTypes(source.slice(source.indexOf("function plural("), source.indexOf("export function SavedModelSettingsPanel")))}\nreturn describeOverride;`,
  )() as (override: ApiModelOverride) => string[];
  assert.deepEqual(
    describeOverride({
      chat_template_override: "{{ messages }}",
      llama_extra_args: ["--temp", "0.30"],
    }),
    ["custom chat template"],
  );
  assert.match(source, /Extra llama-server arguments:/);
});
