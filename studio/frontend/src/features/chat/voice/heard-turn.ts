// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// With no transcriber the model hears the clip itself: the user turn carries this text beside it.
export const HEARD_TURN_TEXT = "(voice message)";

const ONLY_HEARD = /^(?:\s*\(voice message\))+\s*$/;

export function isHeardTurn(text: string | null | undefined): boolean {
  return Boolean(text) && ONLY_HEARD.test(text!);
}

const MARKERS = /(?:\s*\(voice message\))+\s*/;

/** The turn carries a clip nobody wrote down yet, alone or behind words that were. */
export function holdsHeardTurn(text: string | null | undefined): boolean {
  return Boolean(text) && MARKERS.test(text!);
}

/** The words take the marker's place; text around it stays. */
export function writeHeard(text: string, words: string): string {
  return text.replace(MARKERS, () => ` ${words} `).trim();
}

/** Held fragments and parked turns fold into one marker, never "(voice message) (voice message)". */
export function joinHeard(texts: readonly string[]): string | null {
  const kept = texts.filter((t) => t.trim());
  return kept.length && kept.every(isHeardTurn) ? HEARD_TURN_TEXT : null;
}

/** No words to judge: Smart-Turn's audio verdict alone holds a turn it heard as unfinished. */
export function heardTurnUnfinished(input: {
  turnEnding: "smartTurnJudge" | "smartTurn" | "wait";
  soundedFinished: boolean;
  smartTurnOpen: boolean;
}): boolean {
  return input.turnEnding !== "wait" && !input.soundedFinished && input.smartTurnOpen;
}
