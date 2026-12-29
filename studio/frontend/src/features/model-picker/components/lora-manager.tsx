// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Cancel01Icon,
  File01Icon,
  PlusSignIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { usePlatformStore } from "@/config/env";
import { useChatRuntimeStore } from "@/features/chat";
import { useCachedLoraAdapters } from "@/features/hub";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  loraAdapterLabel,
  loraAdapterPathPlaceholder,
  loraArgsSignature,
  withLoraScale,
  withoutLoraAdapter,
} from "../model-config/lora-adapter-args";
import {
  type LoraOption,
  type LoraSource,
  loraBaseLabel,
  loraOptions,
  loraPickerGroups,
} from "../model-config/lora-picker-options";
import { normalizeModelIdentity } from "../model-config/model-identity";
import { type ModelLora, modelLoras, useModelLorasStore } from "../model-config/model-loras-store";
import type { PerModelConfig } from "../model-config/per-model-config";

const ROW_CLASS = "config-row flex min-h-8 items-center justify-between gap-3";
const LABEL_CLASS_WRAP =
  "min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
// The model picker's section label and chip, so the list reads like a small copy of it.
const GROUP_LABEL_CLASS =
  "px-2 pb-1 pt-2 text-ui-10 font-semibold uppercase tracking-wider text-muted-foreground";
const CHIP_CLASS =
  "inline-flex h-[calc(18px*var(--ui-space-scale,1))] min-w-0 max-w-[16ch] shrink-0 items-center overflow-hidden rounded-md px-1.5 text-ui-10";
const MUTED_CHIP_CLASS = `${CHIP_CLASS} bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] font-mono text-muted-foreground dark:bg-muted`;
const MAX_SCALE = 2;
const SCALE_STEP = 0.05;

export function loraReloadPending(
  isActiveModel: boolean,
  draftArgs: readonly string[] | null | undefined,
  loadedArgs: readonly string[] | null | undefined,
): boolean {
  return isActiveModel && loraArgsSignature(draftArgs) !== loraArgsSignature(loadedArgs);
}

function clampScale(value: number): number {
  return Math.round(Math.min(MAX_SCALE, Math.max(0, value)) * 100) / 100;
}

/** A LoRA scale, 0 to 2 in 0.05 steps, with its value beside it; commits once per drag or key press. */
export function LoraScaleSlider({
  value,
  dimmed,
  label,
  title,
  onCommit,
}: {
  value: number;
  /** The adapter is switched off. */
  dimmed: boolean;
  label: string;
  title: string;
  onCommit: (value: number) => void;
}) {
  // Local while dragging, so the args (and the reload notice) change once per drag.
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return (
    // Stays usable while the adapter is off, so its scale can be set before switching it on.
    <div className={cn("flex min-w-0 flex-1 items-center gap-2", dimmed && "opacity-60")} title={title}>
      <Slider
        value={[Math.min(MAX_SCALE, Math.max(0, draft))]}
        min={0}
        max={MAX_SCALE}
        step={SCALE_STEP}
        aria-label={label}
        onValueChange={([next]) => setDraft(next)}
        onValueCommit={([next]) => {
          const scale = clampScale(next);
          if (scale !== value) {
            onCommit(scale);
          }
        }}
        className="min-w-0 flex-1"
      />
      {/* The real value: Extra Arguments may hold one outside the slider's range. */}
      <span
        className={cn(
          "w-[4ch] shrink-0 text-right text-ui-12 tabular-nums",
          dimmed ? "text-muted-foreground" : "text-foreground",
        )}
      >
        {draft.toFixed(2)}
      </span>
    </div>
  );
}

function SourceBadge({ source }: { source: LoraSource | "file" }) {
  const t = useT();
  const text =
    source === "trained"
      ? t("modelConfigPage.lora.sourceTrained")
      : source === "downloaded"
        ? t("modelConfigPage.lora.sourceDownloaded")
        : t("modelConfigPage.lora.sourceFile");
  return (
    <span
      data-lora-source={source}
      className={cn(
        CHIP_CLASS,
        "border border-border font-medium",
        source === "trained" ? "text-indigo-700 dark:text-indigo-300" : "text-muted-foreground",
      )}
    >
      {text}
    </span>
  );
}

function OptionRow({ option, onPick }: { option: LoraOption; onPick: (path: string) => void }) {
  const t = useT();
  const navigate = useNavigate();
  const usable = option.path !== null && option.fit !== "other";
  let trailing: ReactNode;
  if (option.path === null) {
    trailing = (
      <>
        <span
          className={cn(CHIP_CLASS, "bg-status-warning/15 font-medium text-status-warning")}
          title={t("modelConfigPage.lora.needsGgufHint")}
        >
          {t("modelConfigPage.lora.needsGguf")}
        </span>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          className="h-6 rounded-full px-2 text-ui-11"
          onClick={() =>
            void navigate({
              to: "/export",
              search: option.exportRun ? { run: option.exportRun } : {},
            })
          }
        >
          {t("modelConfigPage.lora.export")}
        </Button>
      </>
    );
  } else if (option.fit === "other" && option.baseModel) {
    trailing = (
      <span className="truncate text-ui-11 text-muted-foreground">
        {t("modelConfigPage.lora.forBase", { base: loraBaseLabel(option.baseModel) })}
      </span>
    );
  } else if (option.baseModel) {
    trailing = <span className={MUTED_CHIP_CLASS}>{loraBaseLabel(option.baseModel)}</span>;
  } else {
    trailing = (
      <span className="shrink-0 text-ui-11 text-muted-foreground">
        {option.architecture
          ? t("modelConfigPage.lora.baseUnknownArch", { arch: option.architecture })
          : t("modelConfigPage.lora.baseUnknown")}
      </span>
    );
  }
  const name = (
    <span className="min-w-0 flex-1 truncate">
      {option.name}
      {option.file && option.file !== option.name ? (
        <span className="text-muted-foreground"> · {option.file}</span>
      ) : null}
    </span>
  );
  return (
    <li
      data-lora-option={option.fit}
      data-lora-option-source={option.source}
      className="flex min-w-0 items-center gap-1.5"
    >
      {option.path !== null ? (
        <button
          type="button"
          disabled={!usable}
          title={option.path}
          onClick={() => option.path && onPick(option.path)}
          className="flex min-w-0 flex-1 items-center gap-2 rounded-full px-2 py-1.5 text-left text-ui-13 transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-55 disabled:hover:bg-transparent dark:disabled:opacity-50"
        >
          {name}
          {trailing}
        </button>
      ) : (
        <div
          className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-ui-13"
          title={option.exportRun ?? undefined}
        >
          <span className="min-w-0 flex-1 truncate text-muted-foreground">{option.name}</span>
          {trailing}
        </div>
      )}
    </li>
  );
}

/** The searchable adapter list Run settings and Benchmarks open from their Add buttons. */
export function LoraAdapterPicker({
  options,
  attached,
  onPick,
  onClose,
}: {
  options: readonly LoraOption[];
  attached: ReadonlySet<string>;
  onPick: (path: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const deviceType = usePlatformStore((s) => s.deviceType);
  const [query, setQuery] = useState("");
  const [showOther, setShowOther] = useState(false);
  const [pathOpen, setPathOpen] = useState(false);
  const [pathDraft, setPathDraft] = useState("");
  const groups = loraPickerGroups(options, attached, query, showOther);
  const listed = groups.trained.length + groups.downloaded.length;
  const anyOption = options.some((o) => !o.path || !attached.has(o.path));
  const attachDraft = () => {
    if (pathDraft.trim()) {
      onPick(pathDraft.trim());
    }
  };

  return (
    <div
      data-lora-picker=""
      className="rounded-2xl bg-primary/5 p-1.5"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          // Close this list only, not the model picker around it.
          event.stopPropagation();
          onClose();
        }
      }}
    >
      {anyOption ? (
        <div className="relative">
          <HugeiconsIcon
            icon={Search01Icon}
            className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground"
          />
          <Input
            autoFocus={true}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("modelConfigPage.lora.searchPlaceholder")}
            aria-label={t("modelConfigPage.lora.searchPlaceholder")}
            className="field-soft h-8 border-0 pl-8 text-ui-13"
          />
        </div>
      ) : (
        <p className="px-2 py-1.5 text-ui-12 text-muted-foreground" data-lora-empty="">
          {t("modelConfigPage.lora.empty")}
        </p>
      )}
      {anyOption ? (
        <div className="max-h-[calc(240px*var(--ui-space-scale,1))] overflow-y-auto">
          {groups.trained.length > 0 && (
            <>
              <div className={GROUP_LABEL_CLASS}>{t("modelConfigPage.lora.trained")}</div>
              <ul aria-label={t("modelConfigPage.lora.trained")}>
                {groups.trained.map((option) => (
                  <OptionRow key={option.key} option={option} onPick={onPick} />
                ))}
              </ul>
            </>
          )}
          {groups.downloaded.length > 0 && (
            <>
              <div className={GROUP_LABEL_CLASS}>{t("modelConfigPage.lora.downloaded")}</div>
              <ul aria-label={t("modelConfigPage.lora.downloaded")}>
                {groups.downloaded.map((option) => (
                  <OptionRow key={option.key} option={option} onPick={onPick} />
                ))}
              </ul>
            </>
          )}
          {listed === 0 && (
            <p className="px-2 py-1.5 text-ui-12 text-muted-foreground">
              {t("modelConfigPage.lora.noMatches")}
            </p>
          )}
        </div>
      ) : null}
      <div className="mt-1 flex flex-col border-t border-border pt-1">
        {(groups.hiddenOther > 0 || (showOther && !query.trim())) && (
          <button
            type="button"
            data-lora-show-other=""
            onClick={() => setShowOther((on) => !on)}
            className="rounded-full px-2 py-1.5 text-left text-ui-12 text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground"
          >
            {showOther
              ? t("modelConfigPage.lora.hideOther")
              : t("modelConfigPage.lora.showOther", { count: groups.hiddenOther })}
          </button>
        )}
        {pathOpen ? (
          <div className="flex items-center gap-1.5 px-0.5 py-0.5">
            <input
              type="text"
              value={pathDraft}
              spellCheck={false}
              autoFocus={true}
              placeholder={loraAdapterPathPlaceholder(deviceType)}
              aria-label={t("modelConfigPage.lora.pathAria")}
              onChange={(event) => setPathDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  attachDraft();
                }
              }}
              className="panel-field h-8 min-w-0 flex-1 truncate"
            />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={!pathDraft.trim()}
              onClick={attachDraft}
            >
              {t("modelConfigPage.lora.attach")}
            </Button>
          </div>
        ) : (
          <button
            type="button"
            data-lora-enter-path=""
            onClick={() => setPathOpen(true)}
            className="flex items-center gap-2 rounded-full px-2 py-1.5 text-left text-ui-12 text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground"
          >
            <HugeiconsIcon icon={File01Icon} className="size-3.5" />
            {t("modelConfigPage.lora.enterPath")}
          </button>
        )}
      </div>
    </div>
  );
}

/** Edits the same extra args the load sends. */
export function LoraManager({
  config,
  update,
  modelKey,
  reloadPending = false,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  modelKey: string;
  reloadPending?: boolean;
}) {
  const t = useT();
  const trained = useChatRuntimeStore((s) => s.loras);
  const downloaded = useCachedLoraAdapters();
  const options = useMemo(
    () => loraOptions(trained, downloaded, modelKey),
    [trained, downloaded, modelKey],
  );
  const optionOf = useMemo(
    () => new Map(options.flatMap((o) => (o.path ? [[o.path, o] as const] : []))),
    [options],
  );
  const args = config.llamaExtraArgs;
  const remembered = useModelLorasStore((s) => s.byModel[normalizeModelIdentity(modelKey)]);
  const remember = useModelLorasStore((s) => s.remember);
  const collection = modelLoras(remembered ?? [], args);
  const attached = new Set(collection.map((e) => e.path));
  const [pickerOpen, setPickerOpen] = useState(false);

  const setEntry = (entry: ModelLora) => {
    const { path, scale, enabled } = entry;
    const current = collection.find((e) => e.path === path);
    if (enabled) {
      update({ llamaExtraArgs: withLoraScale(args, path, scale) });
    } else if (current?.enabled) {
      update({ llamaExtraArgs: withoutLoraAdapter(args, path) });
    }
    remember(modelKey, current ? collection.map((e) => (e === current ? entry : e)) : [...collection, entry]);
  };

  const attach = (path: string) => {
    const known = collection.find((e) => e.path === path);
    setEntry({ path, scale: known?.scale ?? 1, enabled: true });
    setPickerOpen(false);
  };
  const remove = (entry: ModelLora) => {
    if (entry.enabled) {
      update({ llamaExtraArgs: withoutLoraAdapter(args, entry.path) });
    }
    remember(modelKey, collection.filter((e) => e !== entry));
  };

  return (
    <div className="space-y-2" data-lora-adapter-row="">
      <div className={`${ROW_CLASS} gap-2`}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>{t("modelConfigPage.lora.label")}</span>
          <InfoHint>{t("modelConfigPage.lora.hint")}</InfoHint>
        </div>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          aria-expanded={pickerOpen}
          aria-label={t("modelConfigPage.lora.addAria")}
          onClick={() => setPickerOpen((open) => !open)}
          className="h-7 shrink-0 gap-1 rounded-full px-2.5 text-ui-12"
        >
          <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
          {t("modelConfigPage.lora.add")}
        </Button>
      </div>
      {pickerOpen && (
        <LoraAdapterPicker
          options={options}
          attached={attached}
          onPick={attach}
          onClose={() => setPickerOpen(false)}
        />
      )}
      {collection.length > 0 && (
        <ul className="space-y-1" aria-label={t("modelConfigPage.lora.listAria")}>
          {collection.map((entry) => {
            const known = optionOf.get(entry.path);
            // Same name as in the list; a typed path falls back to its file name.
            const label = known?.name ?? loraAdapterLabel(entry.path);
            return (
              <li
                key={entry.path}
                data-lora-entry=""
                data-enabled={entry.enabled ? "" : undefined}
                className="space-y-1 rounded-xl bg-primary/5 py-1.5 pl-2 pr-1"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <Switch
                    size="sm"
                    className="shrink-0"
                    checked={entry.enabled}
                    aria-label={
                      entry.enabled
                        ? t("modelConfigPage.lora.switchOff", { name: label })
                        : t("modelConfigPage.lora.switchOn", { name: label })
                    }
                    onCheckedChange={(on) => setEntry({ ...entry, enabled: on })}
                  />
                  <span
                    title={entry.path}
                    className={cn(
                      "min-w-0 flex-1 truncate text-ui-13",
                      entry.enabled ? "text-foreground" : "text-muted-foreground",
                    )}
                  >
                    {label}
                  </span>
                  <SourceBadge source={known?.source ?? "file"} />
                  <button
                    type="button"
                    aria-label={t("modelConfigPage.lora.removeAria", { name: label })}
                    className="grid size-6 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-primary/15 hover:text-foreground"
                    onClick={() => remove(entry)}
                  >
                    <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
                  </button>
                </div>
                <div className="pl-[calc(34px*var(--ui-space-scale,1))] pr-2">
                  <LoraScaleSlider
                    value={entry.scale}
                    dimmed={!entry.enabled}
                    label={t("modelConfigPage.lora.scaleAria", { name: label })}
                    title={t("modelConfigPage.lora.scaleHint")}
                    onCommit={(scale) => setEntry({ ...entry, scale })}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      )}
      {reloadPending && (
        <p className="px-2 text-ui-11 font-medium text-control-accent" data-lora-pending="">
          {t("modelConfigPage.lora.reloadToApply")}
        </p>
      )}
    </div>
  );
}
