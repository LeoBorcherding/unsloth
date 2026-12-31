// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  expertSpillNote,
  type InferenceStatusResponse,
  loadFallbackNotice,
  type LoadModelResponse,
  offloadCountsFrom,
  offloadWarning,
  showLoadWarning,
} from "@/features/chat";
import { loadedModelLabel } from "@/features/loaded-models";
import { toast } from "@/lib/toast";

const TOAST_ID = "code-model-load";

/** Says what Chat says after a load. A load that went well stays quiet. */
export function showLoadNotice(
  name: string,
  loaded: LoadModelResponse | InferenceStatusResponse,
) {
  const counts = offloadCountsFrom(loaded);
  const { title, description, degraded } = loadFallbackNotice(
    `${loadedModelLabel({ name })} loaded`,
    loaded.cpu_fallback_reason,
    loaded.mmproj_fallback_reason,
    offloadWarning(counts),
    expertSpillNote(counts),
  );
  if (degraded) {
    toast.warning(title, { id: TOAST_ID, description, duration: 8000, closeButton: true });
  } else {
    toast.dismiss(TOAST_ID);
  }
  showLoadWarning(loaded.memory_warning);
}
