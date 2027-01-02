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

const sameModel = (a: WarnedModel, b: WarnedModel) =>
  (a.gguf_variant ?? null) === (b.gguf_variant ?? null) &&
  namesOf(a).some((name) => namesOf(b).includes(name));

/** What Code warned about, until Chat finds that model. Several can stay loaded. */
let toldByCode: WarnedModel[] = [];

function takeTold(loaded: WarnedModel): WarnedModel | undefined {
  const told = toldByCode.find((known) => sameModel(known, loaded));
  toldByCode = toldByCode.filter((known) => known !== told);
  return told;
}

export function showCodeLoadWarning(loaded: WarnedModel): void {
  takeTold(loaded);
  if (loaded.memory_warning) toldByCode.push(loaded);
  showLoadWarning(loaded.memory_warning);
}

/** For a model Chat finds loaded: quiet once if Code already warned about that load. */
export function showResidentLoadWarning(status: WarnedModel): void {
  const told = takeTold(status);
  if (told && told.memory_warning === status.memory_warning) return;
  showLoadWarning(status.memory_warning);
}
