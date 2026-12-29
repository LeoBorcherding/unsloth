// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { ORB_IDLE_GRADIENT } from "@/features/chat/voice/orb-config";
import {
  VOICE_PICKER_ROLES,
  VOICE_ROLE_GROUPS,
  type VoiceRole,
  type VoiceTagTone,
} from "@/features/chat/voice/voice-picker";
import { voicePillIconClass } from "@/features/chat/voice/voice-pill-tone";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  AudioWave01Icon,
  Layers01Icon,
  Route01Icon,
  SubtitleIcon,
  VoiceIdIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type FC, type RefObject, useId, useState } from "react";
import {
  LoadedDot,
  SectionHeader,
  type SourceTab,
  StatusTag,
  SwitchRow,
  TabButton,
} from "./composer-model-picker/composer-model-picker";
import type { VoiceStack } from "./voice-panel";

const VOICE_ROLE_ICON: Record<VoiceRole, IconSvgElement> = {
  listen: AudioWave01Icon,
  transcribe: SubtitleIcon,
  decide: Route01Icon,
  speak: VolumeHighIcon,
  voice: VoiceIdIcon,
};

const TAG_TONE: Record<VoiceTagTone, Parameters<typeof StatusTag>[0]["tone"]> =
  {
    neutral: "muted",
    success: "loaded",
    downloading: "amber",
    warning: "amber",
    danger: "danger",
  };

export type VoiceView = "all" | VoiceRole;

const glyph = (icon: IconSvgElement) => (
  <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
);

/**
 * The voice stack in the chat model picker's look: grouped rows, then think and Start.
 * `nav="tabs"` moves between roles with a tab strip; `"back"` (inside the model picker, which has its own tabs) with a back row.
 */
export const VoiceStackBody: FC<{
  stack: VoiceStack;
  onStarted: () => void;
  nav?: "tabs" | "back";
  view?: VoiceView;
  onViewChange?: (view: VoiceView) => void;
}> = ({ stack, onStarted, nav = "tabs", view: controlled, onViewChange }) => {
  const t = useT();
  const uid = useId();
  const [own, setOwn] = useState<VoiceView>("all");
  const view = controlled ?? own;
  const setView = onViewChange ?? setOwn;
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(new Set());
  const back = () => setView("all");
  const tabs: SourceTab[] = [
    { value: "all", label: t("voicePicker.allTab"), icon: glyph(Layers01Icon) },
    ...VOICE_ROLE_GROUPS.flatMap((g) => g.roles).map((role) => ({
      value: role,
      label: t(`voicePanel.roles.${role}`),
      icon: glyph(VOICE_ROLE_ICON[role]),
    })),
  ];
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      {nav === "back" ? (
        view === "all" ? null : (
          <button
            type="button"
            onClick={back}
            className="flex shrink-0 items-center gap-1 self-start rounded-full py-1 pr-2.5 pl-1.5 text-ui-13 font-medium text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground focus-visible:bg-sidebar-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            <HugeiconsIcon
              icon={ChevronLeftStandardIcon}
              strokeWidth={1.75}
              className="size-3.5"
              aria-hidden={true}
            />
            {t(`voicePanel.roles.${view}`)}
            <span className="sr-only">, {t("voicePanel.back")}</span>
          </button>
        )
      ) : (
        <div
          role="tablist"
          aria-label={t("voicePicker.tabsLabel")}
          className="composer-tab-strip flex min-w-0 shrink-0 items-center gap-1 overflow-x-auto"
        >
          {tabs.map((tab) => {
            const role = tab.value === "all" ? null : (tab.value as VoiceRole);
            const enabled = !role || stack.rows[role].enabled;
            return (
              <span
                key={tab.value}
                className={cn(
                  "contents",
                  !enabled &&
                    "[&>button]:pointer-events-none [&>button]:opacity-40",
                )}
              >
                <TabButton
                  tab={tab}
                  shown={view === tab.value}
                  onSelect={() => setView(tab.value as VoiceView)}
                />
              </span>
            );
          })}
        </div>
      )}
      {view === "all" ? (
        <div
          role="list"
          className="composer-model-list flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto overflow-x-hidden pt-[calc(9px*var(--ui-space-scale,1))] pb-[calc(10px*var(--ui-space-scale,1))]"
        >
          {VOICE_ROLE_GROUPS.map((group, index) => {
            const folded = collapsed.has(group.key);
            return (
              <div key={group.key} className="flex shrink-0 flex-col gap-0.5">
                <SectionHeader
                  section={group.key}
                  label={t(`voicePicker.groups.${group.key}`)}
                  divider={index > 0}
                  collapsed={folded}
                  onToggle={() =>
                    setCollapsed((old) => {
                      const next = new Set(old);
                      if (!next.delete(group.key)) next.add(group.key);
                      return next;
                    })
                  }
                />
                {!folded &&
                  group.roles.map((role) => {
                    const row = stack.rows[role];
                    const loaded = row.state === "loaded" && !row.unset;
                    return (
                      <div role="listitem" key={role} className="flex shrink-0">
                        <button
                          type="button"
                          disabled={!row.enabled}
                          onClick={() => setView(role)}
                          aria-label={`${t(`voicePanel.roles.${role}`)}: ${row.name}`}
                          title={row.title ?? row.name}
                          className="group/row flex h-[calc(32px*var(--ui-space-scale,1))] min-w-0 flex-1 cursor-pointer items-center gap-2 rounded-full pr-[calc(6px*var(--ui-space-scale,1))] pl-3 text-left text-ui-14 transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent focus-visible:outline-none disabled:cursor-default disabled:opacity-50 max-md:h-10"
                        >
                          <HugeiconsIcon
                            icon={VOICE_ROLE_ICON[role]}
                            strokeWidth={1.75}
                            className="size-[calc(16px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
                          />
                          <span className="flex min-w-0 flex-1 items-center gap-1.5">
                            <span className="truncate">{row.name}</span>
                            {loaded ? <LoadedDot /> : null}
                          </span>
                          {row.title ? (
                            <span className="sr-only">{row.title}</span>
                          ) : null}
                          <span className="shrink-0 text-ui-12 text-muted-foreground">
                            {t(`voicePanel.roles.${role}`)}
                          </span>
                          {row.tag && !loaded ? (
                            <StatusTag
                              tone={TAG_TONE[row.tag.tone]}
                              label={t(row.tag.label)}
                            />
                          ) : null}
                          <HugeiconsIcon
                            icon={ChevronRightStandardIcon}
                            strokeWidth={1.75}
                            aria-hidden={true}
                            className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
                          />
                        </button>
                      </div>
                    );
                  })}
              </div>
            );
          })}
        </div>
      ) : (
        <div
          role="tabpanel"
          aria-label={t(`voicePanel.roles.${view}`)}
          className={cn(
            "flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto overflow-x-hidden pt-1",
            VOICE_PICKER_ROLES.has(view) &&
              "-mx-2 [&_.unsloth-model-selector-menu]:shadow-none",
          )}
        >
          {stack.renderRole(view, back)}
        </div>
      )}
      <div className="flex shrink-0 flex-col gap-0.5 border-t border-border pt-[calc(5px*var(--ui-space-scale,1))]">
        {stack.transcriberMissing ? (
          <div className="flex items-center gap-3 py-1 pr-1 pl-3">
            <p className="min-w-0 flex-1 text-ui-12 leading-snug text-muted-foreground">
              {stack.transcriberMissing}
            </p>
            <Button
              type="button"
              variant="primary"
              size="sm"
              onClick={() => {
                onStarted();
                stack.downloadTranscriber();
              }}
            >
              {t("settings.voice.dictation.sttDownload")}
            </Button>
          </div>
        ) : null}
        {stack.toolsNote ? (
          <p className="py-1 pr-1 pl-3 text-ui-12 leading-snug text-muted-foreground">{stack.toolsNote}</p>
        ) : null}
        {stack.think.shown ? (
          <SwitchRow
            label={t("voicePanel.thinkFirst")}
            hint={t(
              stack.think.chatThinks
                ? "voicePanel.thinkFirstHint"
                : "voicePanel.thinkNeedsChatThinking",
            )}
            checked={stack.think.on}
            disabled={!stack.think.chatThinks}
            onChange={stack.think.set}
          />
        ) : null}
        <SwitchRow
          label={t("voicePanel.voiceAgent")}
          hint={t("voicePanel.voiceAgentShortHint")}
          checked={stack.agent.on}
          onChange={stack.agent.set}
        />
        {stack.started ? null : (
          <div className="flex items-center gap-3 py-1 pr-1 pl-3">
            <p
              id={`${uid}-start-hint`}
              className="min-w-0 flex-1 text-ui-12 leading-snug text-muted-foreground"
            >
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
                setView("all");
                onStarted();
              }}
            >
              {t("voiceControls.start")}
            </Button>
          </div>
        )}
      </div>
    </div>
  );
};

/** Variant a: a standalone voice picker built from the chat model picker's parts. */
export const VoicePickerA: FC<{
  stack: VoiceStack;
  anchor: "header" | "composer";
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCloseAutoFocus: (event: Event) => void;
  anchorRef: RefObject<HTMLDivElement | null>;
}> = ({ stack, anchor, open, onOpenChange, onCloseAutoFocus, anchorRef }) => {
  const t = useT();
  const composer = anchor === "composer";
  const [view, setView] = useState<VoiceView>("all");
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next);
        if (!next) setView("all");
      }}
    >
      <div ref={anchorRef} className="flex min-w-0 items-center">
        {!composer && (
          <output className="sr-only" aria-live="polite" aria-atomic="true">
            {stack.summary}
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
                aria-hidden={true}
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
              {stack.states.includes("loading") || stack.chatSwitching ? (
                <Spinner className="size-3.5 shrink-0 text-amber-500" />
              ) : (
                <HugeiconsIcon
                  icon={AiSpeechIcon}
                  strokeWidth={1.75}
                  className={cn(
                    "size-3.5 shrink-0",
                    voicePillIconClass(stack.states),
                  )}
                />
              )}
              <span className="whitespace-nowrap font-heading text-ui-16 font-medium leading-tight text-black dark:text-foreground">
                {t("voicePanel.pill")}
              </span>
              <span className="truncate text-xs leading-tight text-muted-foreground">
                {stack.summary}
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
        collisionPadding={8}
        onEscapeKeyDown={(event) => {
          if (view !== "all") {
            event.preventDefault();
            setView("all");
          }
        }}
        onOpenAutoFocus={(event) => {
          // Radix would focus the first tab and flash its tooltip, as in the model picker.
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        onCloseAutoFocus={onCloseAutoFocus}
        className={cn(
          "unsloth-plus-menu composer-model-picker relative flex max-h-[var(--radix-popover-content-available-height,calc(100dvh-16px))] gap-0 overflow-hidden p-2",
          view !== "all" && VOICE_PICKER_ROLES.has(view)
            ? "w-auto min-w-(--composer-picker-w) max-w-[calc(100vw-1rem)]"
            : "w-(--composer-picker-w)",
        )}
      >
        <VoiceStackBody
          stack={stack}
          view={view}
          onViewChange={setView}
          onStarted={() => onOpenChange(false)}
        />
      </PopoverContent>
    </Popover>
  );
};
