// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The quants of a model that are on the server's disk. A load of any other would download it, so a
// quant sweep offers only these and looks again before each row.

import { type GgufVariantDetail, listGgufVariants } from "@/features/chat";
import { looksLikeLocalPath } from "@/features/hub";
import { chatGgufFit, fitVerdict } from "@/features/model-picker";
import { loadVramBudgetSettings } from "@/features/settings/api/vram-budget";
import { inferenceGpuInfo } from "@/hooks/use-gpu-info";
import { fetchSystemInfo } from "@/hooks/use-system";
import { translate } from "@/i18n";
import { classifyGgufFitWithLookupTables } from "@/lib/gguf-fit";
import { type DownloadedQuant, sameQuant } from "../lib/bench-math";

/** A model opened as one .gguf file: the loader opens that file whatever quant it is asked for. */
export const isSingleFile = (model: string): boolean => /\.gguf$/i.test(model.trim());

async function onDisk(model: string, signal?: AbortSignal): Promise<GgufVariantDetail[]> {
  if (isSingleFile(model)) return [];
  const { variants } = await listGgufVariants(model, undefined, { localOnly: true, signal });
  return variants.filter((v) => v.downloaded && !v.partial && !v.is_strata_ple);
}

export async function listDownloadedQuants(
  model: string,
  signal?: AbortSignal,
): Promise<DownloadedQuant[]> {
  return (await onDisk(model, signal)).map((v) => ({
    quant: v.quant,
    label: v.display_label || v.quant,
    sizeBytes: v.size_bytes,
  }));
}

/** Whether loading this quant would download it: its files were deleted while chat had it loaded. */
export async function needsDownload(
  model: string,
  quant: string | null | undefined,
): Promise<boolean> {
  // A model loaded from a folder is never downloaded, and one opened as a single file has no list to check.
  if (!quant || isSingleFile(model) || looksLikeLocalPath(model)) return false;
  const quants = await onDisk(model).catch(() => null);
  return quants !== null && !quants.some((v) => sameQuant(v.quant, quant));
}

/** The model picker's own verdict and words for a file this machine has no room for. */
async function tooBigReason(variant: GgufVariantDetail): Promise<string | null> {
  const [system, budget] = await Promise.all([
    fetchSystemInfo({ refreshMemory: true }).catch(() => null),
    loadVramBudgetSettings().catch(() => null),
  ]);
  if (!system) return null;
  const gpu = inferenceGpuInfo(system);
  const fit = classifyGgufFitWithLookupTables(
    (bytes) =>
      chatGgufFit(bytes, gpu, {
        budgetFraction: budget?.fraction,
        // Each row replaces the one before it.
        loadFreesResident: true,
      }) ?? "fits",
    variant,
  );
  if (fit !== "oom") return null;
  const verdict = fitVerdict(gpu.unifiedLoadCeilingGb == null ? "exceeds" : "oom", true);
  return verdict && translate(verdict.hintKey);
}

/** Why this quant can't run now, or null when it can. */
export async function quantSkipReason(
  model: string,
  quant: string | null | undefined,
  signal: AbortSignal,
): Promise<string | null> {
  let quants: GgufVariantDetail[];
  try {
    quants = await onDisk(model, signal);
  } catch {
    return "couldn't check that this quant is still downloaded";
  }
  const variant = quants.find((v) => sameQuant(v.quant, quant));
  return variant ? tooBigReason(variant) : "this quant is no longer downloaded";
}
