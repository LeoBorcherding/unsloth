// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();

const { residentReloadMeta } = await import(
  "../src/features/model-picker/model-config/model-config-handoff.ts"
);

const config = { nParallel: 2 } as never;

test("a native file reloads with the path lease it was loaded with", () => {
  const meta = residentReloadMeta(
    {
      checkpoint: "qwen3-0.6b-Q4_K_M.gguf",
      loadId: "load-a",
      nativePathToken: "lease-a",
      nativePathExpiresAtMs: 123,
      ggufVariant: "Q4_K_M",
      isLora: false,
      isGguf: true,
      isDiffusion: false,
    },
    config,
  );
  assert.equal(meta.loadId, "load-a");
  assert.equal(meta.nativePathToken, "lease-a");
  assert.equal(meta.nativePathExpiresAtMs, 123);
  assert.equal(meta.ggufVariant, "Q4_K_M");
  assert.equal(meta.forceReload, true);
  assert.equal(meta.config, config);
});

test("a hub model carries no token and keeps its diffusion flag", () => {
  const meta = residentReloadMeta(
    {
      checkpoint: "unsloth/Diffusion-GGUF",
      loadId: null,
      nativePathToken: null,
      nativePathExpiresAtMs: null,
      ggufVariant: null,
      isLora: false,
      isGguf: true,
      isDiffusion: true,
    },
    config,
  );
  assert.equal(meta.nativePathToken, undefined);
  assert.equal(meta.ggufVariant, undefined);
  assert.equal(meta.isDiffusion, true);
});
