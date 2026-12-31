// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { audioModelsForTask } from "@/features/audio/catalog";
import { isNpuSttModel, npuSttModels } from "@/features/audio/npu-speech";
import { audioRowMatchesWorkflow } from "@/features/audio/picker-filter";
import {
  sttRepoIdForSidecarKey,
  sttSidecarKeyFor,
} from "@/features/audio/stt-artifacts";
import { fetchSttStatusLight } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { type ModelOption, ModelSelector } from "@/features/model-picker";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import {
  MTMD_STT_MODELS,
  STT_PICKER_MODELS,
  type SttModel,
  sttModelName,
} from "@/features/settings/stores/stt-model-catalog";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type FC, useEffect, useMemo, useState } from "react";

interface SttModelSelectorProps {
  value: string;
  ggufVariant?: string;
  onValueChange: (id: string, variant?: string) => void;
  ready?: boolean;
  onClose?: () => void;
}

const NO_NPU = { all: [], downloaded: [] };

const transcribeRow = (row: Parameters<typeof audioRowMatchesWorkflow>[0]) =>
  audioRowMatchesWorkflow(row, "transcribe");

export function sttRepoForKey(key: string): string {
  if (isAudioCppFolderId(key) || isNpuSttModel(key)) return key;
  if (key.startsWith("audiocpp-"))
    return sttRepoIdForSidecarKey(key, "audiocpp");
  if (MTMD_STT_MODELS.has(key as SttModel))
    return sttRepoIdForSidecarKey(key, "mtmd");
  return sttRepoIdForSidecarKey(key, "transformers");
}

export const SttModelSelector: FC<SttModelSelectorProps> = ({
  value,
  ggufVariant,
  onValueChange,
  ready = false,
  onClose,
}) => {
  const t = useT();
  const [npu, setNpu] = useState<{ all: ModelOption[]; downloaded: ModelOption[] }>(NO_NPU);
  useEffect(() => {
    let cancelled = false;
    fetchSttStatusLight().then(
      (status) => {
        if (cancelled) return;
        const all = npuSttModels(status).map((id) => ({
          id,
          name: sttModelName(id),
          description: "Speech-to-text",
        }));
        const here = status.npu?.downloaded_models ?? [];
        setNpu({ all, downloaded: all.filter(({ id }) => here.includes(id)) });
      },
      () => {},
    );
    return () => {
      cancelled = true;
    };
  }, []);
  const models = useMemo(() => [...npu.all, ...audioModelsForTask("stt")], [npu]);
  const repo = sttRepoForKey(value);
  return (
    <ModelSelector
      models={models}
      additionalOnDeviceModels={npu.downloaded}
      rowFilter={transcribeRow}
      value={repo}
      activeGgufVariant={ggufVariant || undefined}
      loaded={ready}
      loadedModelIdOverride={ready ? repo : undefined}
      onValueChange={(picked, meta) => {
        const key = sttSidecarKeyFor(picked);
        if (
          !isAudioCppFolderId(key) &&
          !isNpuSttModel(key) &&
          !STT_PICKER_MODELS.includes(key as SttModel)
        ) {
          toast.info(t("voicePanel.cantListenWith"));
          return;
        }
        onValueChange(key, meta.ggufVariant);
      }}
      variant="ghost"
      className="!h-8.5"
      task={["automatic-speech-recognition"]}
      catalog={AUDIO_CATALOG}
      embedded={true}
      open={true}
      onOpenChange={(next) => {
        if (!next) onClose?.();
      }}
    />
  );
};
