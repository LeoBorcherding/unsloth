// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Whether an adapter was made for the model it would run on.

import { loraBaseKey } from "@/features/model-picker";
import { type BenchLora, modelShort } from "./bench-math";

/** Files on disk can have any name, so only a repo's name says what the model is. */
const isLocalFile = (model: string) =>
  /^(?:[/~.\\]|[A-Za-z]:[\\/])/.test(model) && !/models--[^/\\]+--/.test(model);

/** The model an adapter was made for, when that is known and isn't MODEL. */
export function otherBase(baseModel: string | null | undefined, model: string | null): string | null {
  const made = loraBaseKey(baseModel);
  const runs = model && !isLocalFile(model) ? loraBaseKey(model) : null;
  return made && runs && made !== runs ? modelShort(baseModel ?? "") : null;
}

/** Why a row's adapters can't run on MODEL. REFUSED holds the ones a load has already turned down. */
export function loraSkipReason(
  loras: readonly BenchLora[] | undefined,
  model: string,
  refused: ReadonlySet<string>,
): string | null {
  for (const lora of loras ?? []) {
    const base = otherBase(lora.baseModel, model);
    if (base) return `${modelShort(lora.name)} was made for ${base}, not this model`;
    if (refused.has(lora.path)) return `${modelShort(lora.name)} was made for another model`;
  }
  return null;
}

/** The adapter llama.cpp turned down because its layers don't match the model, if its error says which. */
export function refusedLora(loras: readonly BenchLora[] | undefined, message: string): BenchLora | null {
  if (!loras?.length || !/wrong base model|model arch and LoRA arch mismatch/i.test(message)) return null;
  return loras.length === 1 ? loras[0] : (loras.find((l) => message.includes(l.path)) ?? null);
}
