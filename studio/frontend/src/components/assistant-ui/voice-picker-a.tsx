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
  VOICE_ROLES,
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
  Route01Icon,
  SubtitleIcon,
  VoiceIdIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type FC, type RefObject, useId, useState } from "react";
import {
  LoadedDot,
  StatusTag,
  SwitchRow,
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

/** The voice stack in the chat model picker's look: what each part runs, then the switches and Start. */
export const VoiceStackBody: FC<{
  stack: VoiceStack;
  onStarted: () => void;
  /** Off inside the model picker, whose own tab already names it. */
  titled?: boolean;
  view?: VoiceView;
  onViewChange?: (view: VoiceView) => void;
}> = ({ stack, onStarted, titled = false, view: controlled, onViewChange }) => {
  const t = useT();
  const uid = useId();
  const [own, setOwn] = useState<VoiceView>("all");
  const view = controlled ?? own;
  const setView = onViewChange ?? setOwn;
  const back = () => setView("all");
  const roleLabel = (role: VoiceRole) =>
    role === "speak" && stack.hearsAndSpeaks
      ? t("voicePicker.hearAndSpeak")
      : t(`voicePanel.roles.${role}`);
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      {view !== "all" ? (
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
          {roleLabel(view)}
          <span className="sr-only">, {t("voicePanel.back")}</span>
        </button>
      ) : titled ? (
        <h2 className="shrink-0 px-3 pt-1.5 pb-1 text-ui-13 font-medium text-muted-foreground">
          {t("voicePicker.allTab")}
        </h2>
      ) : null}
      {view === "all" ? (
        <div
          role="list"
          className="composer-model-list flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto overflow-x-hidden pb-[calc(6px*var(--ui-space-scale,1))]"
        >
          {VOICE_ROLES.map((role) => {
            const row = stack.rows[role];
            if (row.unused) return null;
            const loaded = row.state === "loaded" && !row.unset;
            // Every idle part loads on Start: only what differs from that gets a tag.
            const tag =
              loaded || row.tag?.label === "voicePanel.state.loadsOnStart"
                ? null
                : row.tag;
            return (
              <div role="listitem" key={role} className="flex shrink-0">
                <button
                  type="button"
                  disabled={!row.enabled}
                  onClick={() => setView(role)}
                  aria-label={`${roleLabel(role)}: ${row.name}${tag ? `, ${t(tag.label)}` : ""}`}
                  title={row.title ?? row.name}
                  className="flex h-[calc(34px*var(--ui-space-scale,1))] min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-full pr-[calc(8px*var(--ui-space-scale,1))] pl-3 text-left text-ui-14 transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent focus-visible:outline-none disabled:pointer-events-none max-md:h-10"
                >
                  <HugeiconsIcon
                    icon={VOICE_ROLE_ICON[role]}
                    strokeWidth={1.75}
                    aria-hidden={true}
                    className="size-[calc(16px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
                  />
                  <span className="shrink-0">{roleLabel(role)}</span>
                  <span className="ml-auto flex min-w-0 items-center gap-1.5 pl-3">
                    {tag ? (
                      <StatusTag
                        tone={TAG_TONE[tag.tone]}
                        label={t(tag.label)}
                      />
                    ) : null}
                    {loaded ? <LoadedDot /> : null}
                    <span className="truncate text-ui-13 text-muted-foreground">
                      {row.name}
                    </span>
                    {row.title ? (
                      <span className="sr-only">{row.title}</span>
                    ) : null}
                  </span>
                  <HugeiconsIcon
                    icon={ChevronRightStandardIcon}
                    strokeWidth={1.75}
                    aria-hidden={true}
                    className={cn(
                      "size-[calc(14px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground",
                      // Kept as space so fixed rows line up with the ones that open.
                      !row.enabled && "invisible",
                    )}
                  />
                </button>
              </div>
            );
          })}
        </div>
      ) : (
        <div
          role="tabpanel"
          aria-label={roleLabel(view)}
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
          <div className="flex flex-col gap-1.5 px-1 pt-1.5 pb-1">
            {stack.startNote ? (
              <p
                id={`${uid}-start-note`}
                className="px-2 text-ui-12 leading-snug text-muted-foreground"
              >
                {stack.startNote}
              </p>
            ) : null}
            <Button
              type="button"
              variant="primary"
              className="w-full"
              disabled={stack.disabled}
              aria-describedby={
                stack.startNote ? `${uid}-start-note` : undefined
              }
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
          titled={true}
          view={view}
          onViewChange={setView}
          onStarted={() => onOpenChange(false)}
        />
      </PopoverContent>
    </Popover>
  );
};
