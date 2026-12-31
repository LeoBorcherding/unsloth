// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const HEADER = 44;
const FRAME = 320; // 20 ms at 16 kHz
const LOUD = 0.01; // the mic's speech bar
export const MIN_SPEECH_MS = 200;

/** How much of a 16 kHz 16-bit WAV clip is loud enough to be speech, in ms. */
export function speechMs(wavBase64: string): number {
  let bin: string;
  try {
    bin = atob(wavBase64);
  } catch {
    return Infinity;
  }
  // Not a clip this can measure: the speech model decides.
  if (bin.length <= HEADER) return Infinity;
  const samples = Math.floor((bin.length - HEADER) / 2);
  let loud = 0;
  for (let f = 0; f + FRAME <= samples; f += FRAME) {
    let sum = 0;
    for (let i = f; i < f + FRAME; i++) {
      const at = HEADER + i * 2;
      let v = bin.charCodeAt(at) | (bin.charCodeAt(at + 1) << 8);
      if (v & 0x8000) v -= 0x10000;
      sum += (v / 32768) ** 2;
    }
    if (Math.sqrt(sum / FRAME) >= LOUD) loud++;
  }
  return loud * 20;
}

// What the speech model writes for a clip with no words in it: a request, or an answer to one.
const INVENTED = [
  /^please transcribe (?:this|the) (?:audio|recording)\.?$/i,
  /\b(?:share|provide|send|upload)\b[^.?!]*\b(?:audio|recording|file)\b/i,
  /\b(?:I'd|I would|I'll|I will|I can|happy to)\b[^.?!]*\btranscri/i,
  /\b(?:no|any) (?:speech|words?) (?:in|was heard|detected)\b/i,
  /^the (?:audio|clip|recording) (?:contains|has|is)\b/i,
];

// Fast speech is about four words a second; more than this in a clip is the model answering it.
const WORDS_PER_SECOND = 5;

/** True when there are more words than the clip could hold. */
export function tooManyWords(text: string, clipMs: number): boolean {
  if (!(clipMs > 0)) return false;
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return words > 3 + (clipMs / 1000) * WORDS_PER_SECOND;
}

/** True when the "transcript" is the speech model talking, not words it heard. */
export function inventedTranscript(text: string, clipMs = Infinity): boolean {
  return tooManyWords(text, clipMs) || INVENTED.some((re) => re.test(text.trim()));
}
