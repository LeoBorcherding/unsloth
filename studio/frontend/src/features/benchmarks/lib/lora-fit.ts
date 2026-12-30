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

const names = (loras: readonly BenchLora[]) => loras.map((l) => modelShort(l.name)).join(" or ");

/** Chat's adapters fit chat's model, any quant of it, so another model runs without them. */
export const runsChatLoras = (model: string | null, chatModel: string | null): boolean => model === chatModel;

/** Why a row's adapters can't run on MODEL. REFUSED holds the adapters loads have already turned down, together. */
export function loraSkipReason(
  loras: readonly BenchLora[] | undefined,
  model: string,
  refused: readonly (readonly BenchLora[])[],
): string | null {
  if (!loras?.length) return null;
  for (const lora of loras) {
    const base = otherBase(lora.baseModel, model);
    if (base) return `${modelShort(lora.name)} was made for ${base}, not this model`;
  }
  const seen = refused.find((set) => set.every((r) => loras.some((l) => l.path === r.path)));
  return seen ? `${names(seen)} was made for another model` : null;
}

/** The adapters llama.cpp turned down because their layers don't match the model: the one it names, else all of them. */
export function refusedLoras(loras: readonly BenchLora[] | undefined, message: string): BenchLora[] | null {
  if (!loras?.length || !/wrong base model|model arch and LoRA arch mismatch/i.test(message)) return null;
  const named = loras.filter((l) => message.includes(l.path));
  return named.length === 1 ? named : [...loras];
}
