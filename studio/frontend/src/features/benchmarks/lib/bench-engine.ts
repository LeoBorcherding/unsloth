// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import {
  engineDisplayName,
  ggufOnManagedEngine,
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
