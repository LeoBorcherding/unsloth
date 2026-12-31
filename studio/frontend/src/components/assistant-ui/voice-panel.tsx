// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { codeToolsOn, studioToolsOn, useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  setVoiceDecision,
  useVoiceDecision,
  type VoiceLoadState,
} from "@/features/chat/voice/voice-decide-model";
import { useChatModelStatus } from "@/features/chat/voice/chat-model-ready";
import { useVadDetectors } from "@/features/chat/voice/use-vad-detectors";
import { vadDisplayName } from "@/features/chat/voice/vad-client";
import { primeVoiceCapture, requestVoiceOff } from "@/features/chat/voice/voice-loop-bridge";
import { chatModelHearsItself, isChatModelVoice, splitVoiceRef, VOICE_CHAT_MODEL_VOICE, voiceRef } from "@/features/chat/voice/voice-models";
import { clearVoiceModelRest } from "@/features/chat/voice/voice-models-client";
import { voicePillIconClass } from "@/features/chat/voice/voice-pill-tone";
import { ORB_IDLE_GRADIENT } from "@/features/chat/voice/orb-config";
import { DotTag } from "@/features/hub";
import { useVoiceSettingsStore, voiceTtsOptionsKey } from "@/features/settings";
import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import { downloadSttNow } from "@/features/settings/lib/stt-download-now";
import { isTrackingSttDownload } from "@/features/settings/lib/stt-download-mirror";
import { sttModelName, sttModelSize } from "@/features/settings/stores/stt-model-catalog";
import {
  fetchSttStatus,
  sttEngineStatusFor,
} from "@/features/chat/adapters/studio-model-dictation-adapter";
// Deep import: through the eager model-picker index it would land in the startup bundle.
// eslint-disable-next-line no-restricted-imports
import { DecisionPicker } from "@/features/model-picker/components/model-selector/decision-picker";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type FC, type ReactNode, useEffect, useId, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { SttModelSelector, sttRepoForKey } from "./stt-model-selector";
import { VadModelSelector } from "./vad-model-selector";
import {
  useVoicePreset,
  VoiceModelSelector,
  VoicePresetPanel,
} from "./voice-model-selector";
import {
  VOICE_PICKER_ROLES as PICKER_ROLES,
  VOICE_ROLES as ROLES,
  type VoiceRole as Role,
  type VoiceTagLabel,
  type VoiceTagTone,
  voiceRoleTag,
} from "@/features/chat/voice/voice-picker";
import { isNpuSttModel, npuTtsModelFor } from "@/features/audio/npu-speech";
import { useVoicePickerStore } from "@/features/chat/voice/voice-picker-store";
import { VoicePickerA, VoiceStackBody } from "./voice-picker-a";

const SPEED_FORMAT = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });

interface VoicePanelProps {
  vadModelId: string;
  onVadModelChange: (ref: string) => void;
  vadLoaded: boolean;
  sttModelId: string;
  sttVariant: string;
  onSttModelChange: (id: string, variant?: string) => void;
  sttLoaded: boolean;
  sttDownload: "needed" | "downloading" | null;
  onSttDownload: () => void;
  ttsModelId: string;
  ttsVariant: string;
  onTtsModelChange: (id: string, variant?: string) => void;
  ttsLoading: boolean;
  ttsLoaded: boolean;
  disabled?: boolean;
  anchor?: "header" | "composer";
}

function useVoicePanelProps(): Omit<VoicePanelProps, "anchor"> {
  const s = useChatRuntimeStore(
    useShallow((s) => ({
      vadModelId: s.selectedVadModelId,
      onVadModelChange: s.setSelectedVadModelId,
      vadLoaded: s.vadSlotLoaded,
      sttModelId: s.selectedSttModelId,
      sttVariant: s.selectedSttVariant,
      onSttModelChange: s.setSelectedSttModelId,
      sttLoaded: s.sttSlotLoaded,
      sttDownload: s.sttSlotDownload,
      ttsModelId: s.selectedVoiceModelId,
      ttsVariant: s.selectedVoiceVariant,
      onTtsModelChange: s.setSelectedVoiceModelId,
      ttsLoading: s.voiceSlotLoading,
      ttsLoaded: s.voiceSlotLoaded,
      disabled: !s.params.checkpoint,
    })),
  );
  return { ...s, onSttDownload: () => requestSttDownload(s.sttModelId, { ggufVariant: s.sttVariant || undefined, voice: true }) };
}

function shortName(id: string): string {
  const npu = isNpuSttModel(id) ? sttModelName(id) : npuTtsModelFor(id)?.name;
  if (npu) return npu;
  const leaf = id.split(/[\\/]/).filter(Boolean).pop() ?? id;
  return leaf.replace(/-GGUF$/i, "");
}

// Read from the sidecar: Dictate, Settings or the idle timeout can load or unload it under the panel.
function useSttState(
  modelKey: string,
  refreshKey: unknown,
): VoiceLoadState | null {
  const [state, setState] = useState<VoiceLoadState | null>(null);
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = async () => {
      try {
        const engine = sttEngineStatusFor(
          await fetchSttStatus(undefined, modelKey),
          modelKey,
        );
        if (cancelled) return;
        const next: VoiceLoadState = engine?.loading
          ? "loading"
          : engine?.loaded_model === modelKey
            ? "loaded"
            : "not_loaded";
        setState(next);
        if (next === "loading") timer = setTimeout(read, 1500);
      } catch {
        if (!cancelled) setState(null);
      }
    };
    void read();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [modelKey, refreshKey]);
  return state;
}


const DOT_TONE: Record<VoiceTagTone, Parameters<typeof DotTag>[0]["tone"]> = {
  neutral: "neutral",
  success: "success",
  downloading: "downloading",
  danger: "danger",
  warning: "warning",
};

export interface VoiceRoleRow {
  name: string;
  state: VoiceLoadState | null;
  enabled: boolean;
  title?: string;
  unset?: boolean;
  /** This setup never runs the role. */
  unused?: boolean;
  /** Null when the row has no load state to show (a failed decision route). */
  tag: { label: VoiceTagLabel; tone: VoiceTagTone } | null;
}

/** Everything a voice picker view draws; each variant lays out the same stack. */
export interface VoiceStack {
  rows: Record<Role, VoiceRoleRow>;
  states: (VoiceLoadState | null)[];
  summary: string;
  started: boolean;
  chatSwitching: boolean;
  disabled: boolean;
  startHint: string;
  /** The start hint, only when Start needs something first or downloads. */
  startNote: string | null;
  /** One model both hears the turn and speaks the reply. */
  hearsAndSpeaks: boolean;
  /** Shown while voice mode runs without its transcriber on disk. */
  transcriberMissing: string | null;
  /** Shown when the chat model hears and speaks for itself with tools on: those turns skip tools. */
  toolsNote: string | null;
  downloadTranscriber: () => void;
  think: {
    shown: boolean;
    chatThinks: boolean;
    on: boolean;
    set: (on: boolean) => void;
  };
  /** Voice agent mode: the speech model talks, the chat model does the work. */
  agent: {
    on: boolean;
    model: string;
    set: (on: boolean) => void;
  };
  start: () => void;
  renderRole: (role: Role, back: () => void) => ReactNode;
}

function useVoiceStack(
  {
    vadModelId,
    onVadModelChange,
    vadLoaded,
    sttModelId,
    sttVariant,
    onSttModelChange,
    sttLoaded,
    sttDownload,
    onSttDownload,
    ttsModelId,
    ttsVariant,
    onTtsModelChange,
    ttsLoading,
    ttsLoaded,
    disabled = false,
  }: Omit<VoicePanelProps, "anchor">,
  open: boolean,
): VoiceStack {
  const t = useT();
  const decision = useVoiceDecision(open);
  const voiceAgent = useVoiceSettingsStore((s) => s.voiceAgent);
  // The voice agent speaks with the LFM3 speakers whatever the Speak pick is.
  const spokenId = voiceAgent ? VOICE_CHAT_MODEL_VOICE : ttsModelId;
  const preset = useVoicePreset(spokenId, ttsLoaded);
  const voiceSpeed = useVoiceSettingsStore(
    (s) => s.voiceTtsOptions[voiceTtsOptionsKey(spokenId)]?.speed,
  );
  const vadDetectors = useVadDetectors();
  const pickedDetector = splitVoiceRef(vadModelId);
  const started = useChatRuntimeStore((s) => s.voiceMode === "active");
  const chatModel = useChatModelStatus();
  const canThink = useChatRuntimeStore((s) => s.supportsReasoning && !s.reasoningAlwaysOn);
  // Voice thinking needs the chat model's Thinking on, or the switch does nothing.
  const chatThinks = useChatRuntimeStore((s) => s.reasoningEnabled);
  const voiceThinking = useVoiceSettingsStore((s) => s.voiceThinking);
  const voiceAgentModel = useVoiceSettingsStore((s) => s.voiceAgentModel);
  const setVoiceAgent = useVoiceSettingsStore((s) => s.setVoiceAgent);
  const setVoiceThinking = useVoiceSettingsStore((s) => s.setVoiceThinking);
  const hearsItself = useChatRuntimeStore(chatModelHearsItself);
  const chatModelId = useChatRuntimeStore((s) => s.params.checkpoint);
  // The model that hears the turn when no transcriber is needed.
  const hearer = voiceAgent ? voiceAgentModel : hearsItself ? chatModelId : null;
  const toolsOn = useChatRuntimeStore((s) =>
    studioToolsOn({
      supportsTools: s.supportsTools,
      toolsEnabled: s.toolsEnabled,
      codeTools: codeToolsOn(s),
      mcp: s.mcpEnabledForChat,
      rag: s.ragEnabled,
      deepResearch: s.deepResearchEnabled,
      turnTools: false,
    }),
  );
  useEffect(() => {
    if (!open || started || sttLoaded || hearer) return;
    let cancelled = false;
    fetchSttStatus(undefined, sttModelId)
      .then((status) => {
        if (cancelled) return;
        const engine = sttEngineStatusFor(status, sttModelId);
        if (!engine) return;
        const rt = useChatRuntimeStore.getState();
        if (rt.selectedSttModelId !== sttModelId || rt.voiceMode === "active") return;
        if (engine.downloaded_models.includes(sttModelId)) {
          if (rt.sttSlotDownload === "needed") rt.setSttSlotDownload(null);
        } else if (rt.sttSlotDownload === null) {
          rt.setSttSlotDownload(isTrackingSttDownload(sttModelId) ? "downloading" : "needed");
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, started, sttLoaded, sttModelId, hearer]);
  const sttState = useSttState(sttModelId, open);
  const sttLoadState: VoiceLoadState =
    sttDownload === "downloading" ? "loading" : (sttState ?? (sttLoaded ? "loaded" : "not_loaded"));
  const downloadOnStart = !hearer && !started && sttDownload === "needed" && !sttLoaded;
  const sttSize = sttModelSize(sttModelId);
  const start = () => {
    const store = useChatRuntimeStore.getState();
    // Start is the consent for the transcriber download the panel showed.
    if (downloadOnStart) {
      store.setSttSlotDownload("downloading");
      void downloadSttNow({ model: sttModelId, ggufVariant: sttVariant || undefined, voice: true });
    }
    // Safari and Firefox start mic audio only in a user gesture.
    primeVoiceCapture();
    store.setVoiceOrbCollapsed(false);
    store.setVoiceMode("active");
  };

  const ttsState: VoiceLoadState = ttsLoading
    ? "loading"
    : ttsLoaded
      ? "loaded"
      : "not_loaded";
  const decideModel = decision.status?.models.find(
    (m) => m.name === decision.status?.current,
  );
  const decideName = decision.status
    ? decision.status.current
      ? shortName(decideModel?.label ?? decision.status.current)
      : t("voicePanel.builtinClassifiers")
    : "";
  const decideUnset =
    decision.status?.current === null &&
    decision.status.builtin_configured === false;
  const notNeeded = hearer && {
    name: t("voicePanel.transcribeNotNeeded", { model: shortName(hearer) }),
    state: null,
    enabled: false,
    unused: true,
  };
  const base: Record<
    Role,
    Omit<VoiceRoleRow, "tag"> & { label?: VoiceTagLabel }
  > = {
    listen: {
      name: vadDisplayName(pickedDetector.id, vadDetectors),
      state: vadLoaded ? "loaded" : "not_loaded",
      enabled: true,
    },
    transcribe: notNeeded || {
      name: shortName(sttRepoForKey(sttModelId)),
      state: sttLoadState,
      enabled: true,
      label: sttLoaded
        ? undefined
        : sttDownload === "downloading"
          ? "voicePanel.state.downloading"
          : sttDownload === "needed"
            ? "settings.voice.dictation.sttNotDownloaded"
            : undefined,
    },
    // It reads transcripts, so it has nothing to do either when the model hears the turn itself.
    decide: notNeeded || {
      name: decision.failed
        ? t(
            decision.failed.ownerOnly
              ? "voicePanel.decideOwnerOnly"
              : "voicePanel.decideUnavailable",
          )
        : decideName,
      state: decision.failed ? null : decision.state,
      enabled: !decision.failed && decision.status !== null,
      title: decideUnset
        ? t("voicePanel.decideNotSetUp")
        : decision.failed
          ? decision.failed.detail
        : decision.state === "error" && decision.status?.error
          ? `${decideName}: ${decision.status.error}`
          : undefined,
      unset: decideUnset,
    },
    speak: {
      name: voiceAgent
        ? shortName(voiceAgentModel)
        : isChatModelVoice(ttsModelId)
          ? t("voicePanel.chatModelVoice")
          : shortName(ttsModelId),
      state: ttsState,
      enabled: !voiceAgent,
    },
    voice: {
      name:
        (preset.label ??
          t(
            preset.newVoiceEachSession
              ? "voicePanel.newVoiceEachSession"
              : "voicePanel.modelsOwnVoice",
          )) +
        (typeof voiceSpeed === "number" && voiceSpeed !== 1
          ? ` · ${t("voicePanel.speedValue", { speed: SPEED_FORMAT.format(voiceSpeed) })}`
          : ""),
      state: ttsState,
      enabled: preset.choosable,
    },
  };
  const rows = Object.fromEntries(
    ROLES.map((r) => {
      const { label, ...row } = base[r];
      return [
        r,
        {
          ...row,
          tag: row.state
            ? voiceRoleTag({
                state: row.state,
                unset: row.unset,
                label,
                started,
                downloadsOnStart: r === "transcribe" && downloadOnStart,
              })
            : null,
        },
      ];
    }),
  ) as Record<Role, VoiceRoleRow>;
  const states = ROLES.map((r) => (rows[r].unset ? null : rows[r].state));
  const summary = chatModel !== "ready"
    ? t(chatModel === "switching" ? "voicePanel.chatModelLoading" : "voicePanel.chatModelWaiting")
    : !hearer && sttDownload === "downloading"
    ? t("voicePanel.downloadingTranscriber")
    : states.includes("loading")
    ? t("voicePanel.loading")
    : states.includes("error")
      ? t("voicePanel.error")
      : !hearer && sttDownload === "needed" && !sttLoaded
          ? t("voicePanel.downloadNeeded")
          : t("voicePanel.ready", {
            n: states.filter((s) => s === "loaded").length,
          });

  const startNote = disabled
    ? t("voicePanel.selectChatModelFirst")
    : downloadOnStart
      ? sttSize
        ? t("voicePanel.startHintDownload", { size: sttSize })
        : t("voicePanel.startHintDownloadUnsized")
      : null;

  const renderRole = (role: Role, back: () => void): ReactNode => {
    const pickDecision = async (name: string | null) => {
      try {
        decision.switched(await setVoiceDecision(name));
        clearVoiceModelRest();
        back();
      } catch (e) {
        toast.error(t("voicePanel.decideSwitchFailed"), {
          description: e instanceof Error ? e.message : undefined,
        });
      }
    };
    switch (role) {
      case "listen":
        return (
          <VadModelSelector
            value={pickedDetector.id}
            ggufVariant={pickedDetector.variant}
            onValueChange={(id, variant = "") => onVadModelChange(voiceRef(id, variant))}
            loaded={vadLoaded}
            onClose={back}
          />
        );
      case "transcribe":
        return (
          <SttModelSelector
            value={sttModelId}
            ggufVariant={sttVariant}
            onValueChange={onSttModelChange}
            ready={sttLoadState === "loaded"}
            onClose={back}
          />
        );
      case "speak":
        return (
          <VoiceModelSelector
            value={ttsModelId}
            ggufVariant={ttsVariant}
            onValueChange={onTtsModelChange}
            loaded={ttsLoaded}
            onClose={back}
          />
        );
      case "voice":
        return (
          <VoicePresetPanel
            preset={preset}
            labels={{
              builtin: t("voicePanel.builtinSpeakers"),
              saved: t("voicePanel.savedVoices"),
            }}
            onClose={back}
          />
        );
      case "decide":
        return decision.status ? (
          <div className="w-[min(var(--picker-panel-w),calc(100vw-1rem))] max-w-[calc(100vw-1rem)] pt-2 pl-4 pr-2">
            {decideUnset && (
              <p className="pb-2 pl-1 pr-2 text-xs leading-snug text-muted-foreground">
                {t("voicePanel.decideNotSetUp")}
              </p>
            )}
            <DecisionPicker
              models={decision.status.models}
              current={decision.status.current}
              state={decision.state}
              error={decision.status.error}
              launchDefault={decision.status.launch_default}
              fromSetting={decision.status.source === "setting"}
              onPick={(name) => void pickDecision(name)}
              onFoldersChange={decision.reload}
            />
          </div>
        ) : null;
      default:
        return null;
    }
  };

  return {
    rows,
    states,
    summary,
    started,
    chatSwitching: chatModel === "switching",
    disabled,
    startHint: startNote ?? t("voicePanel.startHint"),
    startNote,
    hearsAndSpeaks: hearer !== null,
    transcriberMissing:
      !hearer && started && sttDownload === "needed" && !sttLoaded
        ? t("voicePanel.transcriberMissing", { model: rows.transcribe.name })
        : null,
    downloadTranscriber: onSttDownload,
    toolsNote: hearsItself && !voiceAgent && toolsOn ? t("voicePanel.toolsOffWhileSpeaking") : null,
    think: {
      // The voice agent never thinks, and the chat model follows its own Thinking setting.
      shown: canThink && !voiceAgent,
      chatThinks,
      on: chatThinks && voiceThinking,
      set: setVoiceThinking,
    },
    agent: {
      on: voiceAgent,
      model: shortName(voiceAgentModel),
      set: setVoiceAgent,
    },
    start,
    renderRole,
  };
}

const ROW =
  "group/row flex w-full items-center gap-2 rounded-full py-1.5 pl-2.5 pr-2 text-left text-sm transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50";

const StateTag: FC<{ tag: NonNullable<VoiceRoleRow["tag"]> }> = ({ tag }) => {
  const t = useT();
  return (
    <DotTag
      tone={DOT_TONE[tag.tone]}
      label={t(tag.label)}
      className="h-[calc(18px*var(--ui-space-scale,1))] gap-1 rounded-md px-1.5"
      dotClassName="size-[calc(5px*var(--ui-space-scale,1))]"
    />
  );
};

type Anchor = "header" | "composer";

export const VoicePanel: FC<{ anchor?: Anchor }> = ({ anchor = "header" }) => {
  const variant = useVoicePickerStore((s) => s.variant);
  const props = useVoicePanelProps();
  if (variant === "legacy") return <VoicePanelView {...props} anchor={anchor} />;
  if (variant === "b" && anchor === "composer") return <VoiceTabTrigger />;
  return <VoicePickerAPanel {...props} anchor={anchor} />;
};

/** The chat model picker's Voice tab (variant b). */
export const VoicePickerVoiceTab: FC<{ onDone: () => void }> = ({ onDone }) => {
  const stack = useVoiceStack(useVoicePanelProps(), true);
  return <VoiceStackBody stack={stack} onStarted={onDone} />;
};

// Variant b: setting up voice opens the chat model picker on its Voice tab.
const VoiceTabTrigger: FC = () => {
  const t = useT();
  const request = useVoicePickerStore((s) => s.requestVoiceTab);
  useEffect(() => {
    request();
  }, [request]);
  return (
    <button
      type="button"
      aria-label={t("voiceControls.setUp")}
      title={t("voiceControls.setUp")}
      onClick={request}
      className="flex size-8 items-center justify-center rounded-full transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    >
      <span
        aria-hidden
        className="size-4 rounded-full ring-2 ring-primary/40"
        style={{ background: ORB_IDLE_GRADIENT }}
      />
    </button>
  );
};

function usePanelOpen(composer: boolean) {
  const [open, setOpen] = useState(composer);
  // Focus goes to Start voice mode when cancelling setup removes the trigger.
  const focusAfterCancelRef = useRef<Element | null>(null);
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const onOpenChange = (next: boolean) => {
    setOpen(next);
    // Leaving "configuring" set would hide the voice and dictate buttons.
    if (!next && composer && useChatRuntimeStore.getState().voiceMode === "configuring") {
      focusAfterCancelRef.current =
        anchorRef.current?.closest(".aui-composer-action-wrapper") ?? null;
      requestVoiceOff();
    }
  };
  const onCloseAutoFocus = (event: Event) => {
    const wrapper = focusAfterCancelRef.current;
    if (!wrapper) return;
    focusAfterCancelRef.current = null;
    const startButton = wrapper.querySelector<HTMLElement>("button[data-voice-start]");
    if (!startButton) return;
    event.preventDefault();
    startButton.focus();
  };
  return { open, setOpen, onOpenChange, onCloseAutoFocus, anchorRef };
}

const VoicePickerAPanel: FC<VoicePanelProps> = ({ anchor = "header", ...props }) => {
  const composer = anchor === "composer";
  const panel = usePanelOpen(composer);
  const stack = useVoiceStack(props, panel.open);
  return (
    <VoicePickerA
      stack={stack}
      anchor={anchor}
      open={panel.open}
      onOpenChange={panel.onOpenChange}
      onCloseAutoFocus={panel.onCloseAutoFocus}
      anchorRef={panel.anchorRef}
    />
  );
};

const VoicePanelView: FC<VoicePanelProps> = ({ anchor = "header", ...props }) => {
  const t = useT();
  const uid = useId();
  const composer = anchor === "composer";
  const { open, setOpen, onOpenChange, onCloseAutoFocus, anchorRef } = usePanelOpen(composer);
  const [role, setRole] = useState<Role | null>(null);
  const rowRefs = useRef<Partial<Record<Role, HTMLButtonElement | null>>>({});
  const stack = useVoiceStack(props, open);
  const { rows, states, summary, started } = stack;

  const back = () => {
    const from = role;
    setRole(null);
    if (from) requestAnimationFrame(() => rowRefs.current[from]?.focus());
  };

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next);
        if (!next) setRole(null);
      }}
    >
      <div ref={anchorRef} className="flex min-w-0 items-center">
        {/* Status is announced here, not only shown in the pill. */}
        {!composer && (
          <output className="sr-only" aria-live="polite" aria-atomic="true">
            {summary}
          </output>
        )}
        <PopoverTrigger asChild={true}>
          {composer ? (
            <button
              type="button"
              aria-label={t("voiceControls.setUp")}
              title={t("voiceControls.setUp")}
              className="flex size-8 items-center justify-center rounded-full transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring data-[state=open]:bg-nav-surface-hover"
            >
              <span
                aria-hidden
                className="size-4 rounded-full ring-2 ring-primary/40"
                style={{ background: ORB_IDLE_GRADIENT }}
              />
            </button>
          ) : (
          <button
            type="button"
            aria-label={t("voicePanel.pillAria")}
            className="flex !h-8.5 min-w-0 items-center gap-2 rounded-[10px] pl-3 pr-1.5 text-sm transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            {states.includes("loading") || stack.chatSwitching ? (
              <Spinner className="size-3.5 shrink-0 text-amber-500" />
            ) : (
              <HugeiconsIcon
                icon={AiSpeechIcon}
                strokeWidth={1.75}
                className={cn("size-3.5 shrink-0", voicePillIconClass(states))}
              />
            )}
            <span className="whitespace-nowrap font-heading text-ui-16 font-medium leading-tight text-black dark:text-foreground">
              {t("voicePanel.pill")}
            </span>
            <span className="truncate text-xs leading-tight text-muted-foreground">
              {summary}
            </span>
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.75}
              className="size-3.5 shrink-0 text-muted-foreground"
            />
          </button>
          )}
        </PopoverTrigger>
      </div>
      <PopoverContent
        {...(composer
          ? { side: "top", align: "end", sideOffset: 10 }
          : { side: "bottom", align: "start", alignOffset: 10 })}
        dropdownGlow="picker"
        onEscapeKeyDown={(event) => {
          if (role) {
            event.preventDefault();
            back();
          }
        }}
        onCloseAutoFocus={onCloseAutoFocus}
        className={cn(
          "unsloth-model-selector-menu menu-soft-surface ring-0 max-w-[calc(100vw-1rem)] min-w-0 gap-0",
          role && PICKER_ROLES.has(role)
            ? "w-auto p-0"
            : "w-[min(calc(var(--picker-panel-w)*0.85),calc(100vw-1rem))] p-1.5",
        )}
      >
        {role ? (
          <>
            <button
              type="button"
              onClick={back}
              className={cn(
                "flex items-center gap-1 self-start rounded-full py-1 pl-1.5 pr-2.5 text-ui-13 font-medium text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground focus-visible:bg-sidebar-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                PICKER_ROLES.has(role) && "ml-2.5 mt-2.5",
              )}
            >
              <HugeiconsIcon
                icon={ChevronLeftStandardIcon}
                strokeWidth={1.75}
                className="size-3.5"
                aria-hidden="true"
              />
              {/* Visible name leads the accessible name for voice control. */}
              {t(`voicePanel.roles.${role}`)}
              <span className="sr-only">, {t("voicePanel.back")}</span>
            </button>
            {stack.renderRole(role, back)}
          </>
        ) : (
          <div className="flex flex-col gap-0.5">
            <div role="list" className="flex flex-col gap-0.5">
            {ROLES.map((r) => {
              const row = rows[r];
              return (
                <div role="listitem" key={r}>
                  <button
                    ref={(el) => {
                      rowRefs.current[r] = el;
                    }}
                    type="button"
                    disabled={!row.enabled}
                    onClick={() => setRole(r)}
                    className={ROW}
                  >
                    <span className="w-[calc(4.75rem*var(--ui-font-scale,1))] shrink-0 text-ui-13 text-muted-foreground">
                      {t(`voicePanel.roles.${r}`)}
                    </span>
                    <span
                      // Two lines, not an ellipsis: one line held ~10 characters at 320 px.
                      className="line-clamp-2 min-w-0 flex-1 leading-tight [overflow-wrap:anywhere]"
                      title={row.title ?? row.name}
                    >
                      {row.name}
                    </span>
                    {/* Title is hover-only; this sr-only copy is what screen readers read. */}
                    {row.title ? <span className="sr-only">{row.title}</span> : null}
                    {row.tag && <StateTag tag={row.tag} />}
                    <HugeiconsIcon
                      icon={ChevronRightStandardIcon}
                      strokeWidth={1.75}
                      className="size-3.5 shrink-0 text-muted-foreground"
                      aria-hidden="true"
                    />
                  </button>
                </div>
              );
            })}
            </div>
            {stack.transcriberMissing && (
              <div className="mt-1 flex items-center gap-3 border-t border-border/60 pb-1 pl-2.5 pr-1 pt-2">
                <p className="min-w-0 flex-1 text-xs leading-snug text-muted-foreground">
                  {stack.transcriberMissing}
                </p>
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  onClick={() => {
                    setOpen(false);
                    stack.downloadTranscriber();
                  }}
                >
                  {t("settings.voice.dictation.sttDownload")}
                </Button>
              </div>
            )}
            {stack.toolsNote && (
              <p className="mt-1 border-t border-border/60 pb-1 pl-2.5 pr-2 pt-2 text-xs leading-snug text-muted-foreground">
                {stack.toolsNote}
              </p>
            )}
            {stack.think.shown && (
              <label
                className={cn(
                  "mt-1 flex items-center gap-3 border-t border-border/60 py-2 pl-2.5 pr-2",
                  stack.think.chatThinks ? "cursor-pointer" : "cursor-default",
                )}
              >
                <span className="min-w-0 flex-1">
                  <span id={`${uid}-think`} className={cn("block text-sm", !stack.think.chatThinks && "text-muted-foreground")}>
                    {t("voicePanel.thinkFirst")}
                  </span>
                  <span id={`${uid}-think-hint`} className="block text-xs leading-snug text-muted-foreground">
                    {t(stack.think.chatThinks ? "voicePanel.thinkFirstHint" : "voicePanel.thinkNeedsChatThinking")}
                  </span>
                </span>
                <Switch
                  aria-labelledby={`${uid}-think`}
                  aria-describedby={`${uid}-think-hint`}
                  checked={stack.think.on}
                  disabled={!stack.think.chatThinks}
                  onCheckedChange={stack.think.set}
                />
              </label>
            )}
            <label className="mt-1 flex cursor-pointer items-center gap-3 border-t border-border/60 py-2 pl-2.5 pr-2">
              <span className="min-w-0 flex-1">
                <span id={`${uid}-agent`} className="block text-sm">
                  {t("voicePanel.voiceAgent")}
                </span>
                <span id={`${uid}-agent-hint`} className="block text-xs leading-snug text-muted-foreground">
                  {t("voicePanel.voiceAgentHint", { model: stack.agent.model })}
                </span>
              </span>
              <Switch
                aria-labelledby={`${uid}-agent`}
                aria-describedby={`${uid}-agent-hint`}
                checked={stack.agent.on}
                onCheckedChange={stack.agent.set}
              />
            </label>
            {!started && (
              <div className="mt-1 flex items-center gap-3 border-t border-border/60 pb-1 pl-2.5 pr-1 pt-2">
                <p id={`${uid}-start-hint`} className="min-w-0 flex-1 text-xs leading-snug text-muted-foreground">
                  {stack.startHint}
                </p>
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  disabled={stack.disabled}
                  aria-describedby={`${uid}-start-hint`}
                  onClick={() => {
                    stack.start();
                    setOpen(false);
                    setRole(null);
                  }}
                >
                  {t("voiceControls.start")}
                </Button>
              </div>
            )}
          </div>
        )}
      </PopoverContent>
    </Popover>
  );
};
