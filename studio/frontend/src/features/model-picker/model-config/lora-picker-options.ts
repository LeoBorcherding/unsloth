// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { loraAdapterLabel } from "./lora-adapter-args";
import { loraBaseKey } from "./lora-base-match";

export type LoraSource = "trained" | "downloaded";
/** match: same base as the model; other: a different base; unknown: either side names none. */
export type LoraFit = "match" | "unknown" | "other";

export interface LoraOption {
  key: string;
  /** The GGUF --lora takes; null for a trained run with no GGUF export yet. */
  path: string | null;
  name: string;
  file: string | null;
  source: LoraSource;
  baseModel: string | null;
  architecture: string | null;
  fit: LoraFit;
  /** Export page `run` for a training output that still needs its GGUF. */
  exportRun: string | null;
  updatedAt: number;
}

/** A row of GET /api/models/loras, as the chat store keeps it. */
export interface TrainedLoraRow {
  id: string;
  name: string;
  baseModel?: string | null;
  source?: "training" | "exported";
  exportType?: "lora" | "merged" | "gguf";
  ggufAdapter?: string | null;
  sourceCheckpoint?: string | null;
  updatedAt?: number;
}

/** A row of GET /api/hub/cached-lora-adapters. */
export interface DownloadedLoraRow {
  repo_id: string;
  filename: string;
  path: string;
  base_model?: string | null;
  architecture?: string | null;
}

const FIT_ORDER: Record<LoraFit, number> = { match: 0, unknown: 1, other: 2 };

export function loraFit(baseModel: string | null | undefined, modelKey: string | null | undefined): LoraFit {
  const base = loraBaseKey(baseModel);
  const target = loraBaseKey(modelKey);
  if (!base || !target) {
    return "unknown";
  }
  return base === target ? "match" : "other";
}

/** "unsloth/Qwen3-0.6B-unsloth-bnb-4bit" -> "Qwen3-0.6B", for a chip. */
export function loraBaseLabel(baseModel: string): string {
  const name = baseModel.split(/[\\/]/).filter(Boolean).at(-1) ?? baseModel;
  return name.replace(/-(?:unsloth-)?bnb-4bit$/i, "").replace(/-unsloth$/i, "").replace(/-gguf$/i, "");
}

function knownBase(base: string | null | undefined): string | null {
  // The scan's placeholder for a run whose adapter_config.json names no base.
  return base && base !== "Unknown base model" ? base : null;
}

const PROJECT_MARKER = "__project-";

/** "unsloth_Qwen3-0.6B__project-my-run" -> "my-run": the project name, as the run was started. */
export function trainedRunLabel(name: string): string {
  let at = name.lastIndexOf(PROJECT_MARKER);
  // The run folder escapes a marker inside the model name as "__project--".
  while (at >= 0 && name.startsWith(`${PROJECT_MARKER}-`, at)) {
    at = at > 0 ? name.lastIndexOf(PROJECT_MARKER, at - 1) : -1;
  }
  const project = at >= 0 ? name.slice(at + PROJECT_MARKER.length) : "";
  return project || name;
}

/** Every adapter Run settings can offer for MODEL_KEY: best fit first, then newest. */
export function loraOptions(
  trained: readonly TrainedLoraRow[],
  downloaded: readonly DownloadedLoraRow[],
  modelKey: string | null | undefined,
): LoraOption[] {
  const seen = new Set<string>();
  const options: LoraOption[] = [];
  // A run already exported to an adapter GGUF is offered through that export.
  const exportedRuns = new Set(
    trained.filter((row) => row.ggufAdapter && row.sourceCheckpoint).map((row) => row.sourceCheckpoint),
  );
  for (const row of trained) {
    if (!row.ggufAdapter && exportedRuns.has(row.id)) {
      continue;
    }
    // Merged and full exports are whole models, not adapters. An exported LoRA with no GGUF beside it
    // can't be converted from the Export page (it lists training outputs); its training run is listed instead.
    if (!row.ggufAdapter && (row.exportType !== "lora" || row.source !== "training")) {
      continue;
    }
    const key = row.ggufAdapter ?? row.id;
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    const baseModel = knownBase(row.baseModel);
    options.push({
      key,
      path: row.ggufAdapter ?? null,
      name: row.source === "training" ? trainedRunLabel(row.name) : row.name,
      file: row.ggufAdapter ? loraAdapterLabel(row.ggufAdapter) : null,
      source: "trained",
      baseModel,
      architecture: null,
      fit: loraFit(baseModel, modelKey),
      exportRun: row.ggufAdapter ? null : (row.id.split(/[\\/]/).filter(Boolean).at(-1) ?? null),
      updatedAt: row.updatedAt ?? 0,
    });
  }
  for (const row of downloaded) {
    if (seen.has(row.path)) {
      continue;
    }
    seen.add(row.path);
    const baseModel = knownBase(row.base_model);
    options.push({
      key: row.path,
      path: row.path,
      // The file's folder is part of the name: a repo can hold a/adapter.gguf and b/adapter.gguf.
      name: [row.repo_id, ...row.filename.split("/").slice(0, -1)].join("/"),
      file: loraAdapterLabel(row.path),
      source: "downloaded",
      baseModel,
      architecture: row.architecture ?? null,
      fit: loraFit(baseModel, modelKey),
      exportRun: null,
      updatedAt: 0,
    });
  }
  return options.sort(
    (a, b) =>
      FIT_ORDER[a.fit] - FIT_ORDER[b.fit] ||
      b.updatedAt - a.updatedAt ||
      a.name.localeCompare(b.name),
  );
}

/** Every word of QUERY must appear in the name, file or base. */
export function searchLoraOptions(options: readonly LoraOption[], query: string): LoraOption[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) {
    return [...options];
  }
  return options.filter((option) => {
    const text = [option.name, option.file, option.baseModel].filter(Boolean).join(" ").toLowerCase();
    return words.every((word) => text.includes(word));
  });
}

export interface LoraPickerGroups {
  trained: LoraOption[];
  downloaded: LoraOption[];
  /** Adapters for another base, left out until asked for. */
  hiddenOther: number;
}

/** What the picker lists: not ATTACHED, and other-base adapters only when SHOW_OTHER or a search finds them. */
export function loraPickerGroups(
  options: readonly LoraOption[],
  attached: ReadonlySet<string>,
  query: string,
  showOther: boolean,
): LoraPickerGroups {
  const searching = query.trim() !== "";
  const free = searchLoraOptions(
    options.filter((o) => !o.path || !attached.has(o.path)),
    query,
  );
  const visible = free.filter((o) => o.fit !== "other" || showOther || searching);
  return {
    trained: visible.filter((o) => o.source === "trained"),
    downloaded: visible.filter((o) => o.source === "downloaded"),
    hiddenOther: free.length - visible.length,
  };
}

/** Radix onEscapeKeyDown for a popover hosting Run settings: Escape in the inline LoRA list closes only the list. */
export function keepOpenForLoraList(event: KeyboardEvent): void {
  if ((event.target as Element | null)?.closest?.("[data-lora-picker]")) {
    event.preventDefault();
  }
}
