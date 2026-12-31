// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export const LOAD_WARNING_TOAST_ID = "model-load-warning";

export function showLoadWarning(
  warning: string | null | undefined,
  title = "Model loaded with a warning",
): void {
  if (!warning) {
    toast.dismiss(LOAD_WARNING_TOAST_ID);
    return;
  }
  toast.warning(title, {
    id: LOAD_WARNING_TOAST_ID,
    description: warning,
    duration: 12000,
    closeButton: true,
  });
}

/** A load answer names its model in `model`, a status in the other two. */
type WarnedModel = {
  model?: string | null;
  active_model?: string | null;
  model_identifier?: string | null;
  gguf_variant?: string | null;
  memory_warning?: string | null;
};

const namesOf = (loaded: WarnedModel) =>
  [loaded.model, loaded.active_model, loaded.model_identifier].filter(Boolean);

let toldByCode: WarnedModel | null = null;

export function showCodeLoadWarning(loaded: WarnedModel): void {
  toldByCode = loaded.memory_warning ? loaded : null;
  showLoadWarning(loaded.memory_warning);
}

/** For a model Chat finds loaded: quiet once if Code already warned about that load. */
export function showResidentLoadWarning(status: WarnedModel): void {
  const told = toldByCode;
  if (
    told &&
    told.memory_warning === status.memory_warning &&
    (told.gguf_variant ?? null) === (status.gguf_variant ?? null) &&
    namesOf(told).some((name) => namesOf(status).includes(name))
  ) {
    toldByCode = null;
    return;
  }
  showLoadWarning(status.memory_warning);
}
