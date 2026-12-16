// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { voiceSttRequestModel } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { useVoiceSettingsStore, withSttVariant } from "@/features/settings";
import { sttContextBody } from "@/features/settings/stores/stt-context";
import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudioInput } from "../api";
import { type AudioSourceSelection, sourceRefOf } from "../audio-run-request";
import { sttEngineForRepoId, sttSidecarKeyFor } from "../catalog";
import { isRetiredWhisperChoice } from "../stt-artifacts";

/** fills the prompt without a transcript entry or language hint for cross-lingual references. */
export function useReferenceTranscribe({
  sttRepo,
  settleSttRepo,
  onText,
  purpose = "reference",
}: {
  sttRepo: string | null;
  /** Resolves a saved whisper.cpp Transcribe pick against the host before it is used. */
  settleSttRepo?: (repo: string | null) => Promise<string | null>;
  onText: (text: string, reference: AudioSourceSelection) => void;
  /** "convert" transcribes up to Convert's cap instead of the 30 s clone reference. */
  purpose?: "reference" | "convert";
}) {
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const onTextRef = useRef(onText);
  onTextRef.current = onText;

  const transcribe = useCallback(
    async (reference: AudioSourceSelection | null) => {
      if (!reference) return;
      // a newer clip wins so its transcription is never skipped.
      abort.current?.abort();
      const controller = new AbortController();
      abort.current = controller;
      setTranscribing(true);
      setError(null);
      try {
        const repo = settleSttRepo ? await settleSttRepo(sttRepo) : sttRepo;
        if (controller.signal.aborted) return;
        const voice = useVoiceSettingsStore.getState();
        // A Transcribe selection is already resident; without one the Voice model runs with its
        // saved quant. whisper.cpp's repo comes back only for a pick the host could not settle:
        // the retired engine lets the server pick where it runs.
        const request = repo
          ? {
              model: sttSidecarKeyFor(repo),
              engine:
                repo !== sttRepo && isRetiredWhisperChoice(repo, "")
                  ? ("gguf" as const)
                  : sttEngineForRepoId(repo),
              ggufVariant: "",
            }
          : await voiceSttRequestModel();
        if (controller.signal.aborted) return;
        const { model, engine } = request;
        const result = await transcribeAudioInput(
          sourceRefOf(reference),
          {
            model: withSttVariant(model, request.ggufVariant),
            engine,
            device: voice.sttDevice,
            purpose,
            ...sttContextBody(model, engine, voice.sttContextLength),
          },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        const text = result.text.trim();
        if (text) {
          onTextRef.current(text, reference);
        } else {
          setError(
            "No speech was heard in the clip. Type what's said instead.",
          );
        }
      } catch (reason) {
        if (controller.signal.aborted) return;
        setError(
          reason instanceof Error && reason.message
            ? reason.message
            : "Could not transcribe the clip.",
        );
      } finally {
        if (abort.current === controller) {
          abort.current = null;
          setTranscribing(false);
        }
      }
    },
    [sttRepo, settleSttRepo, purpose],
  );

  const cancel = useCallback(() => {
    abort.current?.abort();
    abort.current = null;
    setTranscribing(false);
    setError(null);
  }, []);

  useEffect(() => () => abort.current?.abort(), []);

  return { transcribe, cancel, transcribing, error };
}
