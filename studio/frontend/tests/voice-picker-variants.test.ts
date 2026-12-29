// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  VOICE_PICKER_ROLES,
  VOICE_PICKER_VARIANT_KEY,
  VOICE_ROLES,
  VOICE_ROLE_GROUPS,
  parseVoicePickerVariant,
  voiceRoleTag,
} from "../src/features/chat/voice/voice-picker.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

test("the variant key reads a, b or legacy and falls back to a", () => {
  assert.equal(VOICE_PICKER_VARIANT_KEY, "unsloth_voice_picker_variant");
  assert.equal(parseVoicePickerVariant(null), "a");
  assert.equal(parseVoicePickerVariant(""), "a");
  assert.equal(parseVoicePickerVariant("b"), "b");
  assert.equal(parseVoicePickerVariant(" LEGACY "), "legacy");
  assert.equal(parseVoicePickerVariant("c"), "a");
  assert.equal(parseVoicePickerVariant(2), "a");
});

test("every role sits in exactly one section, in the panel's order", () => {
  assert.deepEqual(VOICE_ROLES, [
    "listen",
    "transcribe",
    "decide",
    "speak",
    "voice",
  ]);
  const grouped = VOICE_ROLE_GROUPS.flatMap((g) => g.roles);
  assert.equal(new Set(grouped).size, grouped.length);
  assert.deepEqual(grouped, VOICE_ROLES);
  assert.ok(!VOICE_PICKER_ROLES.has("voice"));
  for (const role of VOICE_PICKER_ROLES) assert.ok(VOICE_ROLES.includes(role));
});

test("a role's tag says what Start will do before voice mode runs", () => {
  assert.deepEqual(voiceRoleTag({ state: "not_loaded", started: false }), {
    label: "voicePanel.state.loadsOnStart",
    tone: "neutral",
  });
  assert.deepEqual(voiceRoleTag({ state: "not_loaded", started: true }), {
    label: "voicePanel.state.notLoaded",
    tone: "warning",
  });
  assert.deepEqual(
    voiceRoleTag({
      state: "not_loaded",
      started: false,
      downloadsOnStart: true,
    }),
    { label: "voicePanel.state.downloadsOnStart", tone: "neutral" },
  );
  assert.deepEqual(
    voiceRoleTag({ state: "loaded", started: true, unset: true }),
    {
      label: "voicePanel.state.notSetUp",
      tone: "neutral",
    },
  );
  assert.deepEqual(
    voiceRoleTag({
      state: "loading",
      started: false,
      label: "voicePanel.state.downloading",
    }),
    { label: "voicePanel.state.downloading", tone: "downloading" },
  );
  assert.deepEqual(voiceRoleTag({ state: "loaded", started: true }), {
    label: "voicePanel.state.loaded",
    tone: "success",
  });
  assert.deepEqual(voiceRoleTag({ state: "error", started: false }), {
    label: "voicePanel.state.error",
    tone: "danger",
  });
});

test("the variant store reads and writes the same key", async () => {
  const saved = new Map<string, string>([[VOICE_PICKER_VARIANT_KEY, "b"]]);
  const globals = globalThis as { localStorage?: unknown };
  const had = globals.localStorage;
  globals.localStorage = {
    getItem: (k: string) => saved.get(k) ?? null,
    setItem: (k: string, v: string) => void saved.set(k, v),
  };
  try {
    const { useVoicePickerStore } = await import(
      "../src/features/chat/voice/voice-picker-store.ts"
    );
    assert.equal(useVoicePickerStore.getState().variant, "b");
    useVoicePickerStore.getState().setVariant("legacy");
    assert.equal(saved.get(VOICE_PICKER_VARIANT_KEY), "legacy");
    assert.equal(useVoicePickerStore.getState().variant, "legacy");
    const before = useVoicePickerStore.getState().voiceTabRequest;
    useVoicePickerStore.getState().requestVoiceTab();
    assert.equal(useVoicePickerStore.getState().voiceTabRequest, before + 1);
  } finally {
    globals.localStorage = had;
  }
});

test("the voice panel lays out one stack three ways", () => {
  const panel = readSrc("components/assistant-ui/voice-panel.tsx");
  assert.match(panel, /if \(variant === "legacy"\) return <VoicePanelView/);
  assert.match(
    panel,
    /if \(variant === "b" && anchor === "composer"\) return <VoiceTabTrigger \/>/,
  );
  assert.match(panel, /return <VoicePickerAPanel/);
  // Every view draws from the same hook, so a new role row lands in all three.
  assert.equal(panel.match(/useVoiceStack\(/g)?.length, 4);
});

test("variant b lists the voice stack as a tab in Chat's own model picker only", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /source\?\.voiceTab === true && !pane && !browseOnly && voicePickerVariant === "b"/,
  );
  // The next open lists models, not voice parts.
  assert.match(
    picker,
    /if \(next === VOICE_TAB\) \{\s*return;\s*\}\s*setLastTab\(next\);/,
  );
  assert.match(picker, /hasFoot && !configTarget && !onVoiceTab/);
  assert.match(readSrc("features/chat/chat-page.tsx"), /voiceTab: true,/);
  assert.match(
    readSrc("components/assistant-ui/composer-model-picker/context.ts"),
    /configRequest: null,\s*voiceTab: false,/,
  );
});
