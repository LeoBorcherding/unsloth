// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { formatNumber, formatTimingMs } from "@/components/assistant-ui/reply-timing-format";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { FC, ReactNode } from "react";

export const Row: FC<{ label: string; plain?: boolean; children: ReactNode }> = ({ label, plain, children }) => (
  <div className="flex items-center justify-between gap-4">
    <span className="text-muted-foreground">{label}</span>
    <span className={plain ? undefined : "font-mono tabular-nums"}>{children}</span>
  </div>
);

/** The speed under a finished reply and the card behind it, shared by chat and Code. */
export const ReplyTiming: FC<{
  badge: string;
  className?: string;
  side?: "top" | "right" | "bottom" | "left";
  children: ReactNode;
}> = ({ badge, className, side = "right", children }) => {
  const t = useT();
  return (
    // Hoverable, so the figures can be selected and copied from the card.
    <Tooltip disableHoverableContent={false}>
      <TooltipTrigger asChild>
        <button
          type="button"
          data-slot="message-timing-trigger"
          aria-label={t("generationStats.timing.trigger")}
          className={cn(
            "flex items-center rounded-[10px] p-1 font-mono text-chat-icon-fg text-ui-13 tabular-nums transition-colors hover:bg-chat-icon-bg-hover hover:text-chat-icon-fg-hover",
            className,
          )}
        >
          {badge}
        </button>
      </TooltipTrigger>
      <TooltipContent
        side={side}
        sideOffset={8}
        variant="rich"
        className="[&_span>svg]:hidden!"
      >
        <div className="grid min-w-40 gap-1.5 text-xs">{children}</div>
      </TooltipContent>
    </Tooltip>
  );
};

/** A model server's own figures; any that isn't known leaves its line out. */
export interface ReplyTimingFigures {
  promptMs?: number | null;
  /** Prompt time measured from outside the server, so only near the real one. */
  promptApprox?: boolean;
  promptRate?: number | null;
  generationMs?: number | null;
  rate?: number | null;
  answerTokens?: number | null;
  tokens?: number | null;
  draftN?: number | null;
  draftAccepted?: number | null;
  firstTokenMs?: number | null;
  denoisingSteps?: number | null;
  denoisingBlocks?: number | null;
  cacheHits?: number | null;
  cacheWrites?: number | null;
  totalMs?: number | null;
  chunks?: number | null;
  stopReason?: string | null;
}

export const ReplyTimingRows: FC<ReplyTimingFigures> = (figures) => {
  const t = useT();
  const draftN = figures.draftN ?? 0;
  const draftAccepted = figures.draftAccepted;
  const draftText =
    draftN > 0 && typeof draftAccepted === "number" && Number.isFinite(draftAccepted)
      ? `${formatNumber(draftAccepted)} / ${formatNumber(draftN)} (${Math.round((draftAccepted / draftN) * 100)}%)`
      : null;
  const cacheHits = figures.cacheHits ?? 0;
  const cacheWrites = figures.cacheWrites ?? 0;
  const footer =
    figures.totalMs != null || figures.chunks != null || figures.stopReason != null;
  return (
    <>
      {figures.promptMs != null && (
        <Row label={t("generationStats.timing.promptEval")}>
          {figures.promptApprox ? "~" : ""}
          {formatTimingMs(figures.promptMs)}
        </Row>
      )}
      {figures.promptRate != null && figures.promptRate > 0 && (
        <Row label={t("generationStats.timing.promptSpeed")}>
          {figures.promptRate.toFixed(1)} tok/s
        </Row>
      )}
      {figures.generationMs != null && (
        <Row label={t("generationStats.timing.generation")}>{formatTimingMs(figures.generationMs)}</Row>
      )}
      {figures.rate != null && (
        <Row label={t("generationStats.timing.speed")}>{figures.rate.toFixed(1)} tok/s</Row>
      )}
      {figures.answerTokens != null && (
        <Row label={t("generationStats.timing.answerTokens")}>{formatNumber(figures.answerTokens)}</Row>
      )}
      {figures.tokens != null && (
        <Row label={t("generationStats.timing.tokens")}>{formatNumber(figures.tokens)}</Row>
      )}
      {draftText !== null && <Row label={t("generationStats.timing.draftAccepted")}>{draftText}</Row>}
      {figures.firstTokenMs != null && (
        <Row label={t("generationStats.timing.firstToken")}>
          {formatTimingMs(figures.firstTokenMs)}
        </Row>
      )}
      {figures.denoisingSteps != null && (
        <Row label={t("generationStats.timing.denoisingSteps")}>
          {formatNumber(figures.denoisingSteps)}
        </Row>
      )}
      {figures.denoisingBlocks != null && (
        <Row label={t("generationStats.timing.blocksLabel")}>{formatNumber(figures.denoisingBlocks)}</Row>
      )}
      {cacheHits > 0 && (
        <Row label={t("generationStats.timing.cacheHits")}>{formatNumber(cacheHits)}</Row>
      )}
      {cacheWrites > 0 && (
        <Row label={t("generationStats.timing.cacheWrites")}>{formatNumber(cacheWrites)}</Row>
      )}
      {footer && <div className="my-0.5 border-t border-border/40" />}
      {figures.totalMs != null && (
        <Row label={t("generationStats.timing.total")}>{formatTimingMs(figures.totalMs)}</Row>
      )}
      {figures.chunks != null && (
        <Row label={t("generationStats.timing.chunks")}>{figures.chunks}</Row>
      )}
      {figures.stopReason != null && (
        <Row label={t("generationStats.timing.stopReason")} plain>{figures.stopReason}</Row>
      )}
    </>
  );
};
