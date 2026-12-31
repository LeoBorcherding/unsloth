// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadFailureToastParts } from "../src/features/chat/lib/load-failure-message.ts";
import type * as Shared from "../src/features/chat/lib/load-failure-toast.ts";
import type * as Code from "../src/features/coding/load-failure.ts";
import type { NativeState } from "../src/features/coding/run-types.ts";
import { LoadModelError } from "../src/lib/inference-response.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Shown = { title: string; options: Record<string, unknown> };
const shown: Shown[] = [];
let dismissed = 0;
const logs = (family: string, path?: string | null) => ({
  label: "View logs", onClick: () => {}, family, path: path ?? null,
});
const { showLoadFailure } = loadWithStubs<typeof Shared>(
  new URL("../src/features/chat/lib/load-failure-toast.ts", import.meta.url),
  {
    "@/features/settings/lib/model-memory-action": {
      engineSettingsAction: () => undefined,
      modelMemorySettingsAction: () => ({ label: "Open settings", onClick() {} }),
    },
    "@/features/settings/lib/view-logs-action": {
      failureLogPath: (message: string) => message.split("Full log: ")[1] ?? null,
      loadFailureLogFamily: () => "llama-server",
      managedEngineFailureLogsAction: () => undefined,
      viewLogsAction: logs,
    },
    "@/lib/inference-response": { LoadModelError },
    "@/lib/load-failure-toasts": {
      LOAD_FAILURE_TOAST_DURATION: 30_000,
      trackLoadFailureToast: (id: unknown) => id,
    },
    "@/lib/multi-model-refusal": {
      isMultiModelRefusal: () => false, MULTI_MODEL_REFUSAL_TITLE: "Model not loaded", refusalHeadersOf: () => null,
    },
    "@/lib/toast": {
      toast: { error: (title: string, options: Record<string, unknown>) => shown.push({ title, options }) },
    },
    "./load-failure-message": { loadFailureToastParts },
  },
);
let effect: (() => void) | null = null;
let ref: { current: unknown } | null = null;
const { loadFailureReason, showCodeLoadFailure, useLoadFailureToast } = loadWithStubs<typeof Code>(
  new URL("../src/features/coding/load-failure.ts", import.meta.url),
  {
    react: {
      useRef: (current: unknown) => (ref ??= { current }),
      useEffect: (run: () => void) => { effect = run; },
    },
    "@/features/chat": { loadFailureToastParts, showLoadFailure },
    "@/features/settings": { viewLogsAction: logs },
    "@/lib/load-failure-toasts": { dismissLoadFailureToasts: () => { dismissed++; } },
  },
);

const FAILURE = "Failed to load model: Out of memory.\n\nllama-server output:\nggml: failed";
const FULL = `${FAILURE}\n\nFull log: /logs/llama.log`;

test("Code's failed load is Chat's toast: same words, time and log button, always in one place", () => {
  showLoadFailure(new Error(FULL), { isGguf: true, toastId: "chat" });
  showCodeLoadFailure(new Error(FULL));
  const [chat, code] = shown.splice(0);
  assert.equal(code.title, "Failed to load model: Out of memory.");
  assert.equal(code.options.duration, 30_000);
  assert.deepEqual({ ...code.options, action: null, id: null }, { ...chat.options, action: null, id: null });
  assert.equal((code.options.action as { path: string }).path, "/logs/llama.log");
  showCodeLoadFailure(new Error("Another"));
  assert.equal(shown.splice(0)[0].options.id, code.options.id);
});

test("a message sent to a model that can't load tells once, while its chat is open", () => {
  const at = (phase: string | null, request = "one") => {
    useLoadFailureToast({
      execution_preparation: phase && { phase, request_id: request, message: `Studio couldn't load the model: ${FAILURE}` },
    } as unknown as NativeState);
    effect!();
    return shown.splice(0).length;
  };
  assert.equal(loadFailureReason(`Studio couldn't load the model: ${FAILURE}`), "Failed to load model: Out of memory.");
  assert.equal(at("failed"), 0, "a chat reopened later doesn't tell again");
  assert.equal(at(null), 0);
  assert.equal(at("loading", "two"), 0);
  assert.equal(at("failed", "two"), 1);
  assert.equal(at("failed", "two"), 0, "a redraw doesn't repeat it");
  at("loading", "three");
  assert.equal(at("failed", "three"), 1, "a retry that fails is a new failure");
  at("loading", "four");
  assert.equal(dismissed, 0);
  at(null, "four");
  assert.equal(dismissed, 1, "a load that works clears the failure");
  showCodeLoadFailure(new Error(FAILURE));
  assert.equal((shown.splice(0)[0].options.action as { family: string }).family, "llama-server", "still leads to the log");
});
