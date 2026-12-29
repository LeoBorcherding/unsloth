// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import {
  engineDisplayName,
  ggufOnManagedEngine,
  isGgufEngine,
  isManagedEngineId,
} from "@/lib/managed-engine";

type EngineStatus = Pick<
  InferenceStatusResponse,
  "is_gguf" | "is_mlx" | "is_npu" | "engine"
>;

export function onLlamaCpp(status: EngineStatus): boolean {
  return status.is_gguf !== false && !ggufOnManagedEngine(true, status.engine);
}

export function engineLabel(status: EngineStatus): string {
  if (status.is_npu) return "AMD NPU";
  if (isManagedEngineId(status.engine)) return engineDisplayName(status.engine);
  if (onLlamaCpp(status)) return "llama.cpp";
  return status.is_mlx ? "MLX" : "Transformers";
}

export const LLAMA_CPP = "llama.cpp";

/** An engine this machine can benchmark on, from GET /api/benchmarks/engines. */
export interface BenchEngine {
  engine: string;
  name: string;
  formats: string[];
}

/** The loaded model's engine, by the id that list uses. */
export function engineIdOf(status: EngineStatus): string {
  if (status.is_npu) return "npu";
  if (isManagedEngineId(status.engine)) return status.engine;
  if (onLlamaCpp(status)) return LLAMA_CPP;
  return status.is_mlx ? "mlx" : "transformers";
}

/** Engines that load the same files, so a picked model can move between them. */
export function takesGguf(engine: string): boolean {
  return engine === LLAMA_CPP || isGgufEngine(engine);
}

export function sameFiles(a: string, b: string): boolean {
  return a === b || (a !== "npu" && b !== "npu" && takesGguf(a) === takesGguf(b));
}

const EXL3 = /(?:^|[-_/.])exl3(?:[-_/.]|$)/i;

/** Whether a model on (or picked for) one engine can move to another tab. EXL3 weights look like any
 *  other non-GGUF model, but only an engine that lists the format reads them. */
export function canMove(model: string | null | undefined, from: string, to: BenchEngine): boolean {
  if (from === to.engine) return true;
  if (!sameFiles(from, to.engine)) return false;
  return !EXL3.test(model ?? "") || to.formats.includes("exl3");
}

/** What the load request calls it: only the installed engines have a name there. */
export function loadEngine(engine: string): string {
  return [LLAMA_CPP, "mlx", "transformers", "npu"].includes(engine) ? "auto" : engine;
}

/** One tab per engine, with the loaded model's own even when the list doesn't have it (yet). */
export function engineTabs(
  available: readonly BenchEngine[],
  status: (EngineStatus & { active_model?: string | null }) | null,
): BenchEngine[] {
  const rows = available.length
    ? [...available]
    : [{ engine: LLAMA_CPP, name: LLAMA_CPP, formats: ["gguf"] }];
  if (status?.active_model) {
    const id = engineIdOf(status);
    if (!rows.some((r) => r.engine === id))
      rows.push({ engine: id, name: engineLabel(status), formats: [] });
  }
  return rows;
}

/** Whether a saved run belongs under this tab. llama.cpp runs carry no engine name. */
export function ranOn(run: { meta?: { engine?: string | null } | null }, tab: BenchEngine): boolean {
  return (run.meta?.engine ?? LLAMA_CPP) === tab.name;
}
