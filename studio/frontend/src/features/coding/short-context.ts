// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type InferenceStatusResponse, showLoadWarning } from "@/features/chat";

/** Mimir's own instructions take about 4,000 tokens, so half of this is left for the work. */
const CODE_MIN_CONTEXT = 8192;
const TOAST_ID = "code-short-context";

/** The context each loaded model was already warned about. Outlives the picker, which remounts per chat. */
const told = new Map<string, number>();
let reload: (() => void) | null = null;

export function contextTooShortForCode(status: InferenceStatusResponse | null) {
  const loaded = status?.context_length;
  if (!loaded || loaded >= CODE_MIN_CONTEXT) return null;
  const native = status.native_context_length;
  // A model built with a short context has nothing more to give.
  return native && loaded >= native ? null : loaded;
}

/** Says it once per load: closing the toast, switching chats or redrawing never brings it back. */
export function warnShortContext(model: string, tokens: number, retry: () => void) {
  reload = retry;
  if (told.get(model) === tokens) return;
  told.set(model, tokens);
  showLoadWarning(
    `This model loaded with room for only ${tokens.toLocaleString()} tokens, too few for Code. Close other apps to free memory, then retry, or set a larger context in the model's settings.`,
    undefined,
    { id: TOAST_ID, action: { label: "Retry", onClick: () => reload?.() } },
  );
}

/** `unloaded` names a model whose next load has to warn again. */
export function clearShortContext(unloaded?: string) {
  if (unloaded) told.delete(unloaded);
  reload = null;
  showLoadWarning(null, undefined, { id: TOAST_ID });
}
