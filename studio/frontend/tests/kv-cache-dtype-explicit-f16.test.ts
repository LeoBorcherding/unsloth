// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

/** KV Cache Dtype: "f16" is a real pick, not an alias for Auto (null), which the loader may step to q8_0. */

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
const { normalizePerModelConfig, DEFAULT_PER_MODEL_CONFIG } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { normalizePresetLoadConfig } = await import(
  "../src/features/chat/presets/preset-load-config.ts"
);
const { toApiOverride, fromApiOverride } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);

test("a saved f16 survives the per-model config parser", () => {
  const config = normalizePerModelConfig({
    kvCacheDtype: "f16",
    speculativeType: "dflash",
    specDraftCacheDtype: "f16",
  });
  assert.equal(config.kvCacheDtype, "f16");
  assert.equal(config.specDraftCacheDtype, "f16");
  assert.equal(normalizePerModelConfig({}).kvCacheDtype, null);
  assert.equal(normalizePerModelConfig({ kvCacheDtype: "bogus" }).kvCacheDtype, null);
});

test("a preset keeps f16", () => {
  const preset = normalizePresetLoadConfig({
    kvCacheDtype: "f16",
    speculativeType: "dflash",
    specDraftCacheDtype: "f16",
  });
  assert.equal(preset?.kvCacheDtype, "f16");
  assert.equal(preset?.specDraftCacheDtype, "f16");
});

test("f16 round-trips through the server override", () => {
  const row = toApiOverride({ ...DEFAULT_PER_MODEL_CONFIG, kvCacheDtype: "f16" });
  assert.equal(row.kv_cache_dtype, "f16");
  assert.equal(fromApiOverride(row).kvCacheDtype, "f16");
  assert.equal("kv_cache_dtype" in toApiOverride(DEFAULT_PER_MODEL_CONFIG), false);
});

test("the dropdown has an Auto entry for null and an f16 entry that sends f16", () => {
  const src = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(src, /kvCacheDtype: v === KV_CACHE_DTYPE_AUTO \? null : v/);
  assert.match(src, /specDraftCacheDtype: v === KV_CACHE_DTYPE_AUTO \? null : v/);
  assert.equal(src.match(/<SelectItem value="f16">f16<\/SelectItem>/g)?.length, 2);
  assert.match(src, /served\?\.kvCacheDtype \? `Auto \(\$\{served\.kvCacheDtype\}\)` : "Auto"/);
  assert.doesNotMatch(src, /KV_CACHE_DTYPE_DEFAULT/);
});
