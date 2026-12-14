// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

interface CodingPanelPrefs {
  /** A subagent that starts opens in the side panel. */
  openAgentsOnStart: boolean;
  setOpenAgentsOnStart: (open: boolean) => void;
}

export const useCodingPanelPrefs = create<CodingPanelPrefs>()(
  persist(
    (set) => ({
      openAgentsOnStart: true,
      setOpenAgentsOnStart: (openAgentsOnStart) => set({ openAgentsOnStart }),
    }),
    {
      name: "unsloth_coding_panel",
      partialize: (state) => ({ openAgentsOnStart: state.openAgentsOnStart }),
      merge: (persisted, current) => ({
        ...current,
        openAgentsOnStart:
          (persisted as { openAgentsOnStart?: unknown } | undefined)
            ?.openAgentsOnStart !== false,
      }),
    },
  ),
);
