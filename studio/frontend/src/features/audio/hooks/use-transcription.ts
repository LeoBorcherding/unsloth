// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import { AUTH_SESSION_ENDING_EVENT } from "@/features/auth";
import { useVoiceSettingsStore } from "@/features/settings";
import { isTauri } from "@/lib/api-base";
import { copyToClipboard, copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { AudioApiError } from "../api";
import { type AudioSourceSelection, sourceRefOf } from "../audio-run-request";
import { sttSameModel } from "../audio-page-policy";
import { sttRepoIdForSidecarKey, sttSidecarKeyFor } from "../catalog";
import {
  getTranscript,
  renameTranscriptSpeakers,
  transcribeSourceWithProgress,
} from "../transcribe-api";
import { downloadTranscript } from "../transcript-download";
import {
  type TranscriptExportFormat,
  needsSavedTimings,
  toTxt,
  transcriptExportFromRecord,
} from "../transcript-export";
import {
  readTranscriptDraft,
  transcriptDraftKey,
  writeTranscriptDraft,
} from "../transcript-draft";
import {
  EMPTY_TRANSCRIPT_DETAILS,
  type TranscriptDetails,
  detailsFrom,
} from "../transcript-model";
import type {
  TranscriptProgress,
  TranscriptRecord,
} from "../transcript-stream";
import type { AudioHostState } from "./audio-host-state";
import type { SttSidecar } from "./use-stt-sidecar";

function withName(
  names: Record<string, string>,
  id: string,
  name: string | undefined,
): Record<string, string> {
  const next = { ...names };
  if (name) next[id] = name;
  else delete next[id];
  return next;
}

export interface TranscriptDiscardPrompt {
  message: string;
  action: string;
  resolve: (discard: boolean) => void;
}

function toastFailure(what: string, error: unknown) {
  toast.error(
    error instanceof Error && error.message
      ? `${what}: ${error.message}`
      : `${what}.`,
  );
}

export function useTranscription({
  activeRef,
  busyRef,
  setBusy,
  lastSttRepo,
  selectedSttRepoRef,
  setSelectedSttRepo,
  sttLoadedModel,
  sttLoadedEngine,
  ensureSttLoaded,
  setLastSttRepo,
  refreshSttStatus,
  sttEngineFor,
  readSttResidency,
  sttLoadGeneration,
}: Pick<AudioHostState, "activeRef" | "busyRef" | "setBusy"> &
  Pick<
    SttSidecar,
    | "lastSttRepo"
    | "selectedSttRepoRef"
    | "setSelectedSttRepo"
    | "sttLoadedModel"
    | "sttLoadedEngine"
    | "ensureSttLoaded"
    | "setLastSttRepo"
    | "refreshSttStatus"
    | "sttEngineFor"
    | "readSttResidency"
    | "sttLoadGeneration"
  >) {
  const [draftKey] = useState(transcriptDraftKey);
  const [recoveredTranscript] = useState(() => readTranscriptDraft(draftKey));
  const [transcript, setTranscript] = useState(recoveredTranscript?.text ?? "");
  const [transcribedName, setTranscribedName] = useState<string | null>(recoveredTranscript?.title ?? null);
  const [transcriptModel, setTranscriptModel] = useState(recoveredTranscript?.model ?? "");
  const [transcriptDetails, setTranscriptDetails] = useState<TranscriptDetails>(
    () => recoveredTranscript?.details ?? EMPTY_TRANSCRIPT_DETAILS,
  );
  const [speakerNames, setSpeakerNames] = useState<Record<string, string>>(
    () => recoveredTranscript?.speakerNames ?? {},
  );
  const [transcriptRecord, setTranscriptRecord] = useState<TranscriptRecord | null>(null);
  const [transcriptExported, setTranscriptExported] = useState(false);
  const transcriptVersion = useRef(0);
  const [transcriptionStartedAt, setTranscriptionStartedAt] = useState<number | null>(null);
  const [transcriptionFinishedAt, setTranscriptionFinishedAt] = useState<number | null>(null);
  const [transcriptionStopping, setTranscriptionStopping] = useState(false);
  const [transcriptionProgress, setTranscriptionProgress] = useState<TranscriptProgress | null>(null);
  const [transcriptError, setTranscriptError] = useState<string | null>(null);
  const transcriptionAbort = useRef<AbortController | null>(null);
  // An in-app dialog, not window.confirm: in Unsloth Desktop the dialog plugin makes that async,
  // so it returned a truthy Promise and the transcript was discarded without asking.
  const [transcriptDiscardPrompt, setTranscriptDiscardPrompt] =
    useState<TranscriptDiscardPrompt | null>(null);
  const discardPromptRef = useRef<TranscriptDiscardPrompt | null>(null);
  const askToDiscardTranscript = useCallback(
    (message: string, action: string) =>
      new Promise<boolean>((resolve) => {
        discardPromptRef.current?.resolve(false);
        const prompt = { message, action, resolve };
        discardPromptRef.current = prompt;
        setTranscriptDiscardPrompt(prompt);
      }),
    [],
  );
  const answerTranscriptDiscard = useCallback((discard: boolean) => {
    const prompt = discardPromptRef.current;
    discardPromptRef.current = null;
    setTranscriptDiscardPrompt(null);
    prompt?.resolve(discard);
  }, []);

  const clearTranscript = useCallback(() => {
    transcriptVersion.current += 1;
    setTranscript("");
    setTranscribedName(null);
    setTranscriptError(null);
    setTranscriptModel("");
    setTranscriptRecord(null);
    setTranscriptExported(false);
    setTranscriptDetails(EMPTY_TRANSCRIPT_DETAILS);
    setSpeakerNames({});
  }, []);

  const confirmTranscriptReplacement = useCallback(async () => {
    if (busyRef.current !== null) return false;
    if (!transcript || transcriptRecord !== null || transcriptExported) return true;
    return askToDiscardTranscript(
      "This transcript could not be saved. Download it before continuing, or continue and discard it?",
      "Discard and continue",
    );
  }, [transcript, transcriptRecord, transcriptExported, askToDiscardTranscript]);

  useEffect(() => {
    const unsaved = Boolean(
      transcript && transcriptRecord === null && !transcriptExported,
    );
    if (!writeTranscriptDraft(
      draftKey,
      unsaved ? {
        text: transcript,
        title: transcribedName ?? "Transcript",
        model: transcriptModel,
        details: transcriptDetails,
        speakerNames,
      } : null,
    )) {
      toast.error("Could not update transcript recovery. Download unsaved text before leaving.");
    }
    if (isTauri) {
      void import("@tauri-apps/api/core")
        .then(({ invoke }) =>
          invoke("set_renderer_activity", {
            kind: "unsaved_transcript",
            active: unsaved,
          }),
        )
        .catch(() =>
          toast.error("Could not update transcript close protection."),
        );
    }
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    // Logout needs its answer now and the dialog answers later, so hold it; once the
    // transcript is discarded nothing is unsaved and the next Log out goes through.
    const confirmLogout = (event: Event) => {
      event.preventDefault();
      void askToDiscardTranscript(
        "This transcript could not be saved. Download it before logging out, or discard it and log out again.",
        "Discard transcript",
      ).then((discard) => {
        if (!discard) return;
        if (!writeTranscriptDraft(draftKey, null)) {
          toast.error("Could not discard the transcript recovery copy. Try again.");
          return;
        }
        clearTranscript();
        toast.info("Transcript discarded. Log out again to finish.");
      });
    };
    window.addEventListener("beforeunload", warn);
    window.addEventListener(AUTH_SESSION_ENDING_EVENT, confirmLogout);
    return () => {
      window.removeEventListener("beforeunload", warn);
      window.removeEventListener(AUTH_SESSION_ENDING_EVENT, confirmLogout);
    };
  }, [draftKey, transcript, transcribedName, transcriptModel, transcriptRecord, transcriptExported, transcriptDetails, speakerNames, askToDiscardTranscript, clearTranscript]);

  const prepareTranscriptionModel = useCallback(async () => {
    const repo = selectedSttRepoRef.current ?? lastSttRepo;
    if (!repo) {
      toast.info("Pick a speech-to-text model first.");
      return null;
    }
    selectedSttRepoRef.current = repo;
    setSelectedSttRepo(repo);
    const model = sttSidecarKeyFor(repo);
    const engine = sttEngineFor(repo);
    // An Eject or another pick during the read below bumps this.
    const generation = sttLoadGeneration.current;
    // Page state lags an idle unload; transcribing against it skipped the load and hit a 409.
    const resident = await readSttResidency(engine).catch(() =>
      sttLoadedModel && sttLoadedEngine
        ? { model: sttLoadedModel, engine: sttLoadedEngine }
        : null,
    );
    // Nothing is busy during that read, so an Eject, a pick or leaving the page meanwhile wins; a
    // status refresh that cleared the selection (nothing resident yet) does not.
    if (sttLoadGeneration.current !== generation || !activeRef.current) return null;
    const current = selectedSttRepoRef.current;
    if (current !== null && current !== repo) return null;
    if (current === null) {
      selectedSttRepoRef.current = repo;
      setSelectedSttRepo(repo);
    }
    if (
      !resident ||
      resident.engine !== engine ||
      !sttSameModel(
        repo,
        resident.model,
        sttSidecarKeyFor,
        engine,
        sttRepoIdForSidecarKey,
      )
    ) {
      if (!(await ensureSttLoaded(repo, model, engine))) return null;
    }
    setLastSttRepo(repo);
    return { model, engine };
  }, [
    lastSttRepo,
    sttLoadedModel,
    sttLoadedEngine,
    sttEngineFor,
    readSttResidency,
    ensureSttLoaded,
    setLastSttRepo,
  ]);

  const runTranscription = useCallback(
    async (
      source: AudioSourceSelection,
      {
        connection,
        ...options
      }: {
        language: string;
        timestamps: boolean;
        speakers: boolean;
        speakerAccent?: string;
        connection?: { providerId: string; modelId: string } | null;
      },
      onSourceExpired?: () => void,
      confirmedVersion?: number,
    ) => {
      const idle = () => !transcriptionAbort.current && busyRef.current === null;
      if (!idle()) return;
      if (
        confirmedVersion !== transcriptVersion.current &&
        !(await confirmTranscriptReplacement())
      ) return;
      // The dialog waits on the user; a run started meanwhile wins.
      if (!idle()) return;
      let started = false;
      const controller = new AbortController();
      transcriptionAbort.current = controller;
      try {
        const target = connection
          ? { model: connection.modelId, engine: "" }
          : await prepareTranscriptionModel();
        if (!target || controller.signal.aborted || !activeRef.current) return;
        setBusy("transcribing");
        clearTranscript();
        setTranscribedName(source.name);
        setTranscriptModel(target.model);
        started = true;
        setTranscriptionStartedAt(Date.now());
        setTranscriptionFinishedAt(null);
        setTranscriptionStopping(false);
        setTranscriptionProgress(null);
        const result = await transcribeSourceWithProgress(
          sourceRefOf(source),
          source.name,
          {
            ...target,
            device: connection ? "" : useVoiceSettingsStore.getState().sttDevice,
            providerId: connection?.providerId,
            ...options,
            signal: controller.signal,
          },
          (progress) => {
            if (!controller.signal.aborted) setTranscriptionProgress(progress);
          },
        );
        if (controller.signal.aborted) return;
        setTranscript(result.text);
        setTranscriptModel(result.model);
        setTranscriptRecord(result.record);
        setTranscriptDetails(detailsFrom(result));
        if (!result.text)
          toast.info("The model heard no speech in that audio.");
        else if (!result.record)
          toast.error(
            "Transcript could not be saved. Download a copy to keep it.",
          );
      } catch (error) {
        if (controller.signal.aborted) {
          setTranscriptError("Transcription cancelled.");
          return;
        }
        if (
          error instanceof AudioApiError &&
          error.status === 404 &&
          source.kind === "input"
        ) {
          onSourceExpired?.();
          return;
        }
        const message =
          error instanceof Error ? error.message : "Transcription failed.";
        setTranscriptError(message);
        toast.error(message);
      } finally {
        if (transcriptionAbort.current === controller) {
          transcriptionAbort.current = null;
          if (started) setTranscriptionFinishedAt(Date.now());
          setBusy(null);
          if (activeRef.current) void refreshSttStatus();
        }
      }
    },
    [
      clearTranscript,
      confirmTranscriptReplacement,
      prepareTranscriptionModel,
      refreshSttStatus,
    ],
  );

  useEffect(() => () => transcriptionAbort.current?.abort(), []);

  const selectRecord = useCallback((record: TranscriptRecord) => {
    const version = ++transcriptVersion.current;
    setTranscript(record.text);
    setTranscribedName(record.title);
    setTranscriptModel(record.model);
    setTranscriptRecord(record);
    setTranscriptError(null);
    setTranscriptExported(false);
    setTranscriptionStartedAt(null);
    setTranscriptDetails(detailsFrom(record));
    setSpeakerNames(record.speaker_names ?? {});
    if (!(record.segment_count || record.has_words)) return;
    getTranscript(record.id)
      .then((full) => {
        if (transcriptVersion.current !== version) return;
        setTranscriptDetails(detailsFrom(full));
        setSpeakerNames(full.speaker_names ?? {});
      })
      .catch((error: unknown) => {
        if (transcriptVersion.current === version)
          toastFailure("Could not load this transcript's timing", error);
      });
  }, []);

  const renameSpeaker = useCallback(
    (id: string, name: string) => {
      const previous = speakerNames[id];
      setSpeakerNames((current) => withName(current, id, name));
      if (!transcriptRecord) return;
      const version = transcriptVersion.current;
      renameTranscriptSpeakers(transcriptRecord.id, {
        [id]: name || null,
      }).catch((error: unknown) => {
        // Only this speaker, unless renamed since: a whole-map rollback erased saved renames.
        if (transcriptVersion.current !== version) return;
        setSpeakerNames((current) =>
          (current[id] ?? "") === name ? withName(current, id, previous) : current,
        );
        toastFailure("Could not rename the speaker", error);
      });
    },
    [speakerNames, transcriptRecord],
  );

  const handleCopyTranscript = useCallback(async () => {
    const ok =
      transcriptRecord &&
      !transcriptDetails.segments.length &&
      needsSavedTimings("txt", transcriptRecord)
        ? await copyToClipboardFrom(async () =>
            toTxt(transcriptExportFromRecord(await getTranscript(transcriptRecord.id))),
          )
        : await copyToClipboard(toTxt({
            title: transcribedName ?? "transcript",
            text: transcript,
            model: transcriptModel,
            details: transcriptDetails,
            names: speakerNames,
          }));
    if (ok) toast.success("Transcript copied");
    else toast.error("Could not copy the transcript.");
  }, [speakerNames, transcript, transcriptDetails, transcriptModel, transcriptRecord, transcribedName]);

  const handleDownloadTranscript = useCallback(
    async (format: TranscriptExportFormat) => {
      const version = transcriptVersion.current;
      let details = transcriptDetails;
      let names = speakerNames;
      if (
        transcriptRecord &&
        !details.segments.length &&
        !details.words.length &&
        needsSavedTimings(format, transcriptRecord)
      ) {
        try {
          // A listed row can predate a rename; nothing is renamed here before timings load.
          const full = await getTranscript(transcriptRecord.id);
          details = detailsFrom(full);
          names = full.speaker_names ?? {};
        } catch (error) {
          toastFailure("Could not load this transcript's timing", error);
          return;
        }
      }
      if (
        (await downloadTranscript(format, {
          title: transcribedName ?? "transcript",
          text: transcript,
          model: transcriptModel,
          details,
          names,
        })) &&
        transcriptVersion.current === version
      )
        setTranscriptExported(true);
    },
    [transcript, transcribedName, transcriptModel, transcriptDetails, transcriptRecord, speakerNames],
  );

  return {
    transcript,
    setTranscript,
    transcribedName,
    setTranscribedName,
    transcriptModel,
    setTranscriptModel,
    transcriptRecord,
    setTranscriptRecord,
    transcriptExported,
    setTranscriptExported,
    transcriptVersion,
    transcriptionStartedAt,
    setTranscriptionStartedAt,
    transcriptionFinishedAt,
    transcriptionStopping,
    setTranscriptionStopping,
    transcriptionProgress,
    transcriptError,
    setTranscriptError,
    transcriptDetails,
    speakerNames,
    transcriptionAbort,
    clearTranscript,
    confirmTranscriptReplacement,
    transcriptDiscardPrompt,
    answerTranscriptDiscard,
    runTranscription,
    selectRecord,
    renameSpeaker,
    handleCopyTranscript,
    handleDownloadTranscript,
  };
}

export type Transcription = ReturnType<typeof useTranscription>;
