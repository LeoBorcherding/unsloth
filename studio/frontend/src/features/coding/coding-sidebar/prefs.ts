// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { DEFAULT_DISPLAY, type DisplayPrefs } from "./model";

interface CodingSidebarPrefs {
  display: DisplayPrefs;
  /** Project folders whose chats are folded away. */
  collapsed: string[];
  setDisplay: (change: Partial<DisplayPrefs>) => void;
  toggleProject: (path: string) => void;
}

const oneOf = <T extends string>(
  value: unknown,
  options: readonly T[],
  fallback: T,
) => (options.includes(value as T) ? (value as T) : fallback);
const flag = (value: unknown, fallback: boolean) =>
  typeof value === "boolean" ? value : fallback;

/** Keeps every stored choice that is still valid; the rest fall back. */
function storedDisplay(value: unknown): DisplayPrefs {
  const stored = (value ?? {}) as Partial<Record<keyof DisplayPrefs, unknown>>;
  const line = (stored.secondLine ?? {}) as Record<string, unknown>;
  const fallback = DEFAULT_DISPLAY;
  return {
    groupBy: oneOf(
      stored.groupBy,
      ["project", "status", "none"],
      fallback.groupBy,
    ),
    density: oneOf(
      stored.density,
      ["comfortable", "compact"],
      fallback.density,
    ),
    orderBy: oneOf(stored.orderBy, ["activity", "title"], fallback.orderBy),
    secondLine: {
      doing: flag(line.doing, fallback.secondLine.doing),
      branch: flag(line.branch, fallback.secondLine.branch),
      diff: flag(line.diff, fallback.secondLine.diff),
      model: flag(line.model, fallback.secondLine.model),
    },
    subagents: flag(stored.subagents, fallback.subagents),
    needsYouFirst: flag(stored.needsYouFirst, fallback.needsYouFirst),
    showArchived: flag(stored.showArchived, fallback.showArchived),
  };
}

export const useCodingSidebarPrefs = create<CodingSidebarPrefs>()(
  persist(
    (set) => ({
      display: DEFAULT_DISPLAY,
      collapsed: [],
      setDisplay: (change) =>
        set((state) => ({ display: { ...state.display, ...change } })),
      toggleProject: (path) =>
        set((state) => ({
          collapsed: state.collapsed.includes(path)
            ? state.collapsed.filter((item) => item !== path)
            : [...state.collapsed, path],
        })),
    }),
    {
      name: "unsloth_coding_sidebar",
      partialize: ({ display, collapsed }) => ({ display, collapsed }),
      merge: (persisted, current) => {
        const stored = persisted as
          | { display?: unknown; collapsed?: unknown }
          | undefined;
        return {
          ...current,
          display: storedDisplay(stored?.display),
          collapsed: Array.isArray(stored?.collapsed)
            ? stored.collapsed.filter((path) => typeof path === "string")
            : [],
        };
      },
    },
  ),
);
