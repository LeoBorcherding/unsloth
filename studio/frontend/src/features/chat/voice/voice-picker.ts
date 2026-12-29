// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { VoiceLoadState } from "./voice-decide-model";

export type VoiceRole = "listen" | "transcribe" | "decide" | "speak" | "voice";

/** Rows of the voice picker, grouped as its sections. A new role is one entry here plus its row and list. */
export const VOICE_ROLE_GROUPS = [
  { key: "hear", roles: ["listen", "transcribe", "decide"] },
  { key: "answer", roles: ["speak", "voice"] },
] as const satisfies readonly { key: string; roles: readonly VoiceRole[] }[];

export type VoiceRoleGroup = (typeof VOICE_ROLE_GROUPS)[number]["key"];

export const VOICE_ROLES: readonly VoiceRole[] = VOICE_ROLE_GROUPS.flatMap(
  (g) => g.roles,
);

/** Roles whose list is a full model picker, drawn edge to edge. */
export const VOICE_PICKER_ROLES: ReadonlySet<VoiceRole> = new Set([
  "listen",
  "transcribe",
  "decide",
  "speak",
]);

export const VOICE_PICKER_VARIANTS = ["a", "b", "legacy"] as const;
export type VoicePickerVariant = (typeof VOICE_PICKER_VARIANTS)[number];
export const VOICE_PICKER_VARIANT_KEY = "unsloth_voice_picker_variant";
export const DEFAULT_VOICE_PICKER_VARIANT: VoicePickerVariant = "a";

export function parseVoicePickerVariant(raw: unknown): VoicePickerVariant {
  const value = typeof raw === "string" ? raw.trim().toLowerCase() : "";
  return (VOICE_PICKER_VARIANTS as readonly string[]).includes(value)
    ? (value as VoicePickerVariant)
    : DEFAULT_VOICE_PICKER_VARIANT;
}

export type VoiceTagTone =
  | "neutral"
  | "success"
  | "downloading"
  | "danger"
  | "warning";

export type VoiceTagLabel =
  | "voicePanel.state.loaded"
  | "voicePanel.state.loading"
  | "voicePanel.state.notLoaded"
  | "voicePanel.state.error"
  | "voicePanel.state.loadsOnStart"
  | "voicePanel.state.downloadsOnStart"
  | "voicePanel.state.downloading"
  | "voicePanel.state.notSetUp"
  | "settings.voice.dictation.sttNotDownloaded";

const STATE_LABEL: Record<VoiceLoadState, VoiceTagLabel> = {
  loaded: "voicePanel.state.loaded",
  loading: "voicePanel.state.loading",
  not_loaded: "voicePanel.state.notLoaded",
  error: "voicePanel.state.error",
};

const STATE_TONE: Record<VoiceLoadState, VoiceTagTone> = {
  loaded: "success",
  loading: "downloading",
  not_loaded: "warning",
  error: "danger",
};

/** The status tag on a role row: not-yet-loaded reads as "loads on start" until voice mode runs. */
export function voiceRoleTag({
  state,
  unset = false,
  label,
  started,
  downloadsOnStart = false,
}: {
  state: VoiceLoadState;
  unset?: boolean;
  label?: VoiceTagLabel;
  started: boolean;
  downloadsOnStart?: boolean;
}): { label: VoiceTagLabel; tone: VoiceTagTone } {
  const waiting = !started && state === "not_loaded";
  return {
    label: unset
      ? "voicePanel.state.notSetUp"
      : downloadsOnStart
        ? "voicePanel.state.downloadsOnStart"
        : waiting
          ? "voicePanel.state.loadsOnStart"
          : (label ?? STATE_LABEL[state]),
    tone: unset || waiting ? "neutral" : STATE_TONE[state],
  };
}
