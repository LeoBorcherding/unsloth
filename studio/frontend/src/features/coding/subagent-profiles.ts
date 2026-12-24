// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { loraAdapterLabel } from "../model-picker/model-config/lora-adapter-args.ts";
import type { RememberedLora } from "../model-picker/model-config/model-loras-store.ts";

export interface SubagentAdapter {
  name: string;
  scale: number;
}

/** `adapters` absent keeps the model's own Run settings scales; [] is the plain base model. */
export interface SubagentProfile {
  model?: string;
  adapters?: SubagentAdapter[];
}

export type SubagentProfiles = Record<string, SubagentProfile>;

export const BUILT_IN_SUBAGENTS = ["general-purpose", "explore", "plan", "review"] as const;

export type AdapterMode = "inherit" | "base" | "custom";

export function adapterMode(profile: SubagentProfile | undefined): AdapterMode {
  if (!profile?.adapters) return "inherit";
  return profile.adapters.length === 0 ? "base" : "custom";
}

export interface SubagentAdapterChoice {
  name: string;
  /** Models whose Run settings LoRA set has it: a subagent can use it only on one of them. */
  models: string[];
}

/**
 * Adapters some model loads, by the file name llama-server reports. A Hub download in no model's set
 * isn't loaded anywhere, so Studio would refuse it. Two adapters of one model with the same file name
 * go by their full paths, which Studio matches first.
 */
export function subagentAdapterChoices(
  byModel: Record<string, readonly RememberedLora[]>,
): SubagentAdapterChoice[] {
  const models = new Map<string, Set<string>>();
  for (const [model, loras] of Object.entries(byModel)) {
    const paths = new Map<string, Set<string>>();
    for (const lora of loras) {
      const label = loraAdapterLabel(lora.path);
      paths.set(label, (paths.get(label) ?? new Set<string>()).add(lora.path));
    }
    for (const [label, set] of paths) {
      for (const name of set.size > 1 ? set : [label]) {
        models.set(name, (models.get(name) ?? new Set<string>()).add(model));
      }
    }
  }
  return [...models]
    .map(([name, set]) => ({ name, models: [...set].sort((a, b) => a.localeCompare(b)) }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

/** Rows to show: built-ins first, then every saved custom agent, in name order. */
export function subagentRows(profiles: SubagentProfiles): string[] {
  const custom = Object.keys(profiles)
    .filter((name) => !(BUILT_IN_SUBAGENTS as readonly string[]).includes(name))
    .sort();
  return [...BUILT_IN_SUBAGENTS, ...custom];
}

export function isSubagentName(name: string): boolean {
  return /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(name) && name.length <= 64;
}

/** The profile without empty leftovers, so "inherit everything" removes the entry. */
function tidy(profiles: SubagentProfiles, name: string, profile: SubagentProfile): SubagentProfiles {
  const next = { ...profiles };
  if (profile.model === undefined && profile.adapters === undefined) delete next[name];
  else next[name] = profile;
  return next;
}

/** "custom" saves nothing until an adapter is on: an empty list on disk means the base model. */
export function withAdapterMode(profiles: SubagentProfiles, name: string, mode: AdapterMode): SubagentProfiles {
  const { adapters: _drop, ...rest } = profiles[name] ?? {};
  if (mode === "inherit") return tidy(profiles, name, rest);
  if (mode === "base") return tidy(profiles, name, { ...rest, adapters: [] });
  return profiles;
}

/** The mode a row shows: a row being edited as "custom" stays there while its set is still empty. */
export function shownAdapterMode(profile: SubagentProfile | undefined, editingCustom: boolean): AdapterMode {
  return editingCustom && !profile?.adapters?.length ? "custom" : adapterMode(profile);
}

export function withAdapterToggled(
  profiles: SubagentProfiles,
  name: string,
  adapter: string,
  on: boolean,
): SubagentProfiles {
  const profile = profiles[name] ?? {};
  const current = profile.adapters ?? [];
  const adapters = on
    ? current.some((a) => a.name === adapter)
      ? current
      : [...current, { name: adapter, scale: 1 }]
    : current.filter((a) => a.name !== adapter);
  return tidy(profiles, name, { ...profile, adapters });
}

export function withAdapterScale(
  profiles: SubagentProfiles,
  name: string,
  adapter: string,
  scale: number,
): SubagentProfiles {
  if (!Number.isFinite(scale)) return profiles;
  const profile = profiles[name] ?? {};
  const clamped = Math.min(10, Math.max(-10, scale));
  return tidy(profiles, name, {
    ...profile,
    adapters: (profile.adapters ?? []).map((a) => (a.name === adapter ? { ...a, scale: clamped } : a)),
  });
}
