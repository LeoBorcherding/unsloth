// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  VOICE_PICKER_VARIANT_KEY,
  type VoicePickerVariant,
  parseVoicePickerVariant,
} from "./voice-picker";

function readVariant(): VoicePickerVariant {
  try {
    return parseVoicePickerVariant(
      localStorage.getItem(VOICE_PICKER_VARIANT_KEY),
    );
  } catch {
    return parseVoicePickerVariant(null);
  }
}

interface VoicePickerState {
  variant: VoicePickerVariant;
  setVariant: (variant: VoicePickerVariant) => void;
  /** Bumped to open the chat model picker on its Voice tab (variant b). */
  voiceTabRequest: number;
  requestVoiceTab: () => void;
}

export const useVoicePickerStore = create<VoicePickerState>((set) => ({
  variant: readVariant(),
  setVariant: (variant) => {
    try {
      localStorage.setItem(VOICE_PICKER_VARIANT_KEY, variant);
    } catch {
      // Unavailable storage: the choice holds for this session.
    }
    set({ variant });
  },
  voiceTabRequest: 0,
  requestVoiceTab: () =>
    set((s) => ({ voiceTabRequest: s.voiceTabRequest + 1 })),
}));

// A key set from devtools or another window applies without a reload.
if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === null || event.key === VOICE_PICKER_VARIANT_KEY) {
      useVoicePickerStore.setState({ variant: readVariant() });
    }
  });
}
