// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export const LOAD_WARNING_TOAST_ID = "model-load-warning";

let lastShown: string | null = null;

export function showLoadWarning(
  warning: string | null | undefined,
  title = "Model loaded with a warning",
): void {
  lastShown = warning || null;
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

/** For a model that was already loaded: Code may have said this when it loaded it. */
export function showResidentLoadWarning(warning: string | null | undefined): void {
  if (!warning || warning !== lastShown) showLoadWarning(warning);
}
