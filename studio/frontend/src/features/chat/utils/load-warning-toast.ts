// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ExternalToast, toast } from "@/lib/toast";

export const LOAD_WARNING_TOAST_ID = "model-load-warning";

export function showLoadWarning(
  warning: string | null | undefined,
  title = "Model loaded with a warning",
  { id = LOAD_WARNING_TOAST_ID, action }: Pick<ExternalToast, "id" | "action"> = {},
): void {
  if (!warning) {
    toast.dismiss(id);
    return;
  }
  toast.warning(title, {
    id,
    description: warning,
    action,
    duration: 12000,
    closeButton: true,
  });
}
