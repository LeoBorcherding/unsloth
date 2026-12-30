// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup column's footer: what Run will load and send, then the button. A live run reuses the rows.

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  type InferenceStatusResponse,
  useChatRuntimeStore,
} from "@/features/chat";
import { cn } from "@/lib/utils";
import { ArrowRight01Icon, Rocket01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import {
  type OtherModel,
  loadedSettings,
  switchContext,
  switchSettings,
  useChatSettings,
} from "../api/chat-base";
import { snapshotChatTurn } from "../api/chat-session";
import {
  type BaseSetting,
  type ChatFeatures,
  type Variant,
  chatFeaturesShort,
  chatFeaturesText,
  modelShort,
  SESSION_PROMPT_ID,
  pinnedFields,
  settingsTitle,
  variedFields,
} from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { ErrorNote, MetaRow } from "./bench-parts";
import { DETAILS_POPOVER, RUN_BUTTON } from "./bench-ui";

/** What a chat-session turn would send with chat's settings right now, rebuilt as they change. */
function useChatSessionFeatures(on: boolean): ChatFeatures | null {
  const [features, setFeatures] = useState<ChatFeatures | null>(null);
  useEffect(() => {
    if (!on) {
      setFeatures(null);
      return;
    }
    let alive = true;
    let timer: number | undefined;
    const read = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        snapshotChatTurn()
          .then((r) => alive && setFeatures(r.features))
          .catch(() => alive && setFeatures(null));
      }, 250);
    };
    // Only the settings a turn's request depends on; the store also changes on every status poll.
    const key = (st: ReturnType<typeof useChatRuntimeStore.getState>) =>
      JSON.stringify([
        st.params.checkpoint,
        st.params.systemPrompt,
        st.supportsTools,
        st.toolsEnabled,
        st.codeToolsEnabled,
        st.codeToolsDeclinedUnderFullAccess,
        st.mcpEnabledForChat,
        st.ragEnabled,
        st.deepResearchEnabled,
        st.permissionMode,
        st.supportsReasoning,
        st.reasoningEnabled,
        st.reasoningEffort,
        st.preserveThinking,
      ]);
    let last = key(useChatRuntimeStore.getState());
    read();
    const unsubscribe = useChatRuntimeStore.subscribe((st) => {
      const next = key(st);
      if (next === last) return;
      last = next;
      read();
    });
    return () => {
      alive = false;
      window.clearTimeout(timer);
      unsubscribe();
    };
  }, [on]);
  return features;
}

const pinnedLabel = (v: string) =>
  /^\d+$/.test(v) ? Number(v).toLocaleString() : v;

/** Chat's Run Settings, with what these rows change or hold instead. */
export function SettingsList({
  settings,
  variants,
}: {
  settings: BaseSetting[];
  variants: Variant[];
}): ReactElement {
  const varied = variedFields(variants);
  const pinned = pinnedFields(variants);
  return (
    <div className="flex flex-col gap-1">
      {settings.map((b) => {
        const pin = pinned.get(b.field);
        const value = varied.has(b.field)
          ? "swept"
          : pin === undefined
            ? b.value
            : `${pinnedLabel(pin)} (pinned)`;
        return <DetailRow key={b.field} label={b.label} value={value} />;
      })}
    </div>
  );
}

export function DetailRow({
  label,
  value,
}: {
  label: string;
  value: string;
}): ReactElement {
  return (
    <div className="flex justify-between gap-4 text-xs">
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span className="truncate font-medium tabular-nums" title={value}>
        {value}
      </span>
    </div>
  );
}

function SettingsPopover({
  settings,
  variants,
  fromChat,
}: {
  settings: BaseSetting[];
  variants: Variant[];
  fromChat: boolean;
}): ReactElement {
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          className="inline-flex items-center gap-1 transition-colors hover:text-foreground"
        >
          View all
          <HugeiconsIcon
            icon={ArrowRight01Icon}
            strokeWidth={1.75}
            className="size-3"
          />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className={cn(DETAILS_POPOVER, "w-80")}>
        <p className="mb-2 text-xs font-semibold">{settingsTitle(fromChat)}</p>
        <SettingsList settings={settings} variants={variants} />
      </PopoverContent>
    </Popover>
  );
}

const SHOWN_SETTINGS = ["max_seq_length", "cache_type_kv", "n_parallel"];

/** The Run Settings every row shares: the live run's own, or what chat has set right now. */
export function SettingsRows({
  other = null,
  otherEngine = false,
  unread = false,
  adapt,
}: {
  /** The model the run loads first; null when it measures chat's own as it stands. */
  other?: OtherModel | null;
  /** The rows load on an engine other than llama.cpp, so chat's sheet isn't where they come from. */
  otherEngine?: boolean;
  /** The rows here are another engine's, so none of them says what is swept. */
  unread?: boolean;
  /** What the rows start from, given chat's settings; left out when chat's are used as they are. */
  adapt?: (chat: BaseSetting[]) => BaseSetting[];
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const live = useBenchmarksStore((s) => s.live);
  const active =
    live?.run.config.variants ??
    (unread ? [] : config.variants.filter((v) => !disabled.includes(v.label)));
  const varied = variedFields(active);
  const pinned = pinnedFields(active);
  const chatSettings = useChatSettings(other);
  const settings = live?.run.base ?? adapt?.(chatSettings) ?? chatSettings;
  const fromChat =
    (live?.run.config.sweep ?? config.sweep) !== "loaded" &&
    !(live ? live.run.meta.engine : otherEngine);
  const shown = settings.filter((b) => SHOWN_SETTINGS.includes(b.field));
  const session =
    (live?.run.config.promptSet ?? config.promptSet) === SESSION_PROMPT_ID;
  const previewFeatures = useChatSessionFeatures(session && !live);
  const chatFeatures = live ? (live.run.meta.chat ?? null) : previewFeatures;
  return (
    <>
      {shown.map((b) => (
        <MetaRow
          key={b.field}
          label={b.label}
          value={
            varied.has(b.field)
              ? "swept"
              : pinned.has(b.field)
                ? `${pinnedLabel(pinned.get(b.field) ?? "")} (pinned)`
                : b.value
          }
        />
      ))}
      {session && chatFeatures && (
        <MetaRow
          label="Chat"
          value={chatFeaturesShort(chatFeatures)}
          title={chatFeaturesText(chatFeatures)}
        />
      )}
      <MetaRow
        label="Run settings"
        value={
          <SettingsPopover settings={settings} variants={active} fromChat={fromChat} />
        }
      />
    </>
  );
}

/** What Run measures on this tab. */
interface RunTarget {
  status: InferenceStatusResponse | null;
  /** The tab's engine when it isn't llama.cpp. */
  engineName: string | null;
  /** The rows here aren't this engine's: its list of sweeps isn't in yet. */
  unread: boolean;
  /** The run loads the model on this engine before it measures. */
  loadsFirst: boolean;
  /** Why the loaded model can't be used here; null when it can. */
  noModel: string | null;
}

/** The model the next run measures, and whether it is the one chat has loaded. */
function useRunModel({ status, engineName, loadsFirst, noModel }: RunTarget) {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const models = useChatRuntimeStore((s) => s.models);
  const rows = config.variants.filter((v) => !disabled.includes(v.label)).length;
  const tuneModel = noModel ? null : (config.tuneModel ?? null);
  const ownModel =
    !tuneModel ||
    (tuneModel === status?.active_model &&
      (config.tuneVariant ?? null) === (status?.gguf_variant ?? null));
  const loaded = status?.active_model && !noModel ? status : null;
  const adapt = (chat: BaseSetting[]) =>
    loaded && !loadsFirst && (engineName || config.sweep === "loaded")
      ? loadedSettings(loaded, chat)
      : engineName
        ? switchSettings(switchContext(loaded, Boolean(tuneModel)), chat)
        : chat;
  const modelPath = tuneModel
    ? (models.find((m) => m.id === tuneModel)?.name ?? tuneModel)
    : loaded
      ? loaded.active_model
      : null;
  // Chat's own model counts too when this tab moves it off the engine it is on.
  const other =
    tuneModel && !ownModel
      ? { id: tuneModel, variant: config.tuneVariant ?? null }
      : !tuneModel && loaded?.active_model && loadsFirst
        ? { id: loaded.active_model, variant: loaded.gguf_variant ?? null }
        : null;
  return { config, rows, other, modelPath, adapt };
}

export function RunSummary(target: RunTarget): ReactElement {
  const { config, rows, other, adapt } = useRunModel(target);
  return (
    <>
      <MetaRow
        label="Generations"
        value={target.unread ? "–" : rows * (config.warmup + config.repetitions)}
      />
      <SettingsRows
        other={other}
        otherEngine={Boolean(target.engineName)}
        unread={target.unread}
        adapt={adapt}
      />
    </>
  );
}

export function RunFooter({
  metadataPending = false,
  metadataError = null,
  onRetryMetadata,
  onRun,
  ...target
}: RunTarget & {
  metadataPending?: boolean;
  metadataError?: string | null;
  onRetryMetadata?: () => void;
  onRun: () => void;
}): ReactElement {
  const { noModel, loadsFirst } = target;
  const { config, rows, modelPath } = useRunModel(target);
  const hasModel = Boolean(modelPath);
  const ready =
    hasModel && rows > 0 && !target.unread && !metadataPending && !metadataError;

  return (
    <>
      {metadataError && (
        <ErrorNote>
          {metadataError}
          {onRetryMetadata && (
            <button
              type="button"
              onClick={onRetryMetadata}
              className="ml-1.5 font-medium underline underline-offset-2 hover:no-underline"
            >
              Try again
            </button>
          )}
        </ErrorNote>
      )}

      <div className="flex flex-col gap-2">
        <Button
          size="lg"
          className={RUN_BUTTON}
          onClick={onRun}
          disabled={!ready}
        >
          <HugeiconsIcon
            icon={Rocket01Icon}
            strokeWidth={1.75}
            className="size-4"
          />
          {!hasModel
            ? noModel
              ? "No model for this engine"
              : "Load a model first"
            : rows === 0 && !target.unread
              ? "Pick a row to compare"
              : config.sweep === "tune"
                ? "Run auto-tune"
                : "Run benchmark"}
        </Button>
        {noModel ? (
          <p className="text-center text-ui-11p5 leading-relaxed text-muted-foreground">
            {noModel}
          </p>
        ) : (
          loadsFirst &&
          hasModel && (
            <p className="truncate text-center text-ui-11p5 text-muted-foreground" title={modelPath ?? undefined}>
              Loads {modelShort(modelPath)} first
            </p>
          )
        )}
      </div>
    </>
  );
}
