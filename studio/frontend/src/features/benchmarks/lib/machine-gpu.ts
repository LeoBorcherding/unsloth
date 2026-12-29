// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import { gpuMemoryTotalsGb } from "@/hooks/gpu-vram";
import type { SystemInfoResponse } from "@/hooks/use-system";

/** The GPUs llama.cpp runs on. Its device list differs from torch's when it runs on Vulkan. */
export function machineGpu(
  sys: Pick<SystemInfoResponse, "gpu" | "inference_gpu">,
) {
  const display = gpuMemoryDisplay(
    sys.inference_gpu?.available ? sys.inference_gpu : sys.gpu,
  );
  const devices = display.sharedOnly
    ? display.sharedDevices
    : display.usageDevices;
  const names = devices.map((d) => d.name ?? "GPU");
  let label: string | null = null;
  if (names.length === 1) label = names[0];
  else if (names.length > 1)
    label =
      new Set(names).size === 1
        ? `${names.length}× ${names[0]}`
        : `${names[0]} +${names.length - 1}`;
  return {
    devices,
    label,
    totalGb: gpuMemoryTotalsGb(devices).total,
    sharedOnly: display.sharedOnly,
  };
}
