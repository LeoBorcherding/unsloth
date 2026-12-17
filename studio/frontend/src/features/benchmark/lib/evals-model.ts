// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const sameQuant = (a: string | null | undefined, b: string | null | undefined) =>
  (a ?? "").toLowerCase() === (b ?? "").toLowerCase();

/** What a run asks the backend to score: a picked quant is pinned ("repo:Q8_0"), so the run is
 * refused if another quant of the repo is loaded instead of quietly scoring that one. */
export function evalsCheckpoint(model: string, ggufVariant: string | null | undefined): string {
  return ggufVariant ? `${model}:${ggufVariant}` : model;
}

/** A pick loads unless chat already holds that model at that quant. */
export function pickNeedsLoad(
  model: string,
  ggufVariant: string | null | undefined,
  residentModel: string | null,
  activeGgufVariant: string | null,
): boolean {
  if (!model) return false;
  if (model !== residentModel) return true;
  return !!ggufVariant && !sameQuant(ggufVariant, activeGgufVariant);
}

/** The quant to show after chat reloads the resident repo: no pick, or one that mirrored the old
 * loaded quant, follows the new one; a pick of a different quant keeps its pin. */
export function followResidentGgufVariant(
  selected: string | null,
  prevActive: string | null,
  nextActive: string | null,
): string | null {
  return selected == null || sameQuant(selected, prevActive) ? nextActive : selected;
}
