"use client";

import { useMessageTiming, useMessage } from "@assistant-ui/react";
import { ReplyTiming, ReplyTimingRows, Row } from "@/components/assistant-ui/reply-timing";
import {
  formatNumber,
  formatRate,
  formatTimingMs,
  stopReasonLabel,
  tokens,
} from "@/components/assistant-ui/reply-timing-format";
import { studioAnswerTokens } from "@/features/chat";
import { useT } from "@/i18n";
import type { FC } from "react";

export const MessageTiming: FC<{
  className?: string;
  side?: "top" | "right" | "bottom" | "left";
}> = ({ className, side = "right" }) => {
  const timing = useMessageTiming();
  const message = useMessage();
  const t = useT();

  if (timing?.totalStreamTime === undefined) return null;

  const custom = (
    message.metadata as Record<string, unknown> | undefined
  )?.custom as
    | {
        serverTimings?: Record<string, number>;
        contextUsage?: {
          cachedTokens?: number;
          cacheWriteTokens?: number;
        };
        stopReason?: unknown;
        incomplete?: { reason?: unknown };
      }
    | undefined;
  const st = custom?.serverTimings;
  const stopReason = stopReasonLabel(t, custom?.stopReason, custom?.incomplete?.reason);
  // `??` not `||`: explicit cache_n=0 must not be replaced by stale contextUsage.cachedTokens.
  const cacheHits =
    st?.cache_n ?? custom?.contextUsage?.cachedTokens ?? 0;
  const cacheWrites = custom?.contextUsage?.cacheWriteTokens ?? 0;
  const isDiffusion = (st as { diffusion?: boolean } | undefined)?.diffusion === true;
  // Studio-measured provider timings: prompt time is time to first token, network included.
  const promptApprox =
    (st as { source?: unknown } | undefined)?.source === "studio";

  // llama.cpp emits predicted_ms=0 on no-op turns; guard against an Infinity rate.
  const hasPredicted =
    (st?.predicted_n ?? 0) >= 1 && (st?.predicted_ms ?? 0) > 0;
  const predictedRate =
    hasPredicted &&
    st?.predicted_per_second != null &&
    Number.isFinite(st.predicted_per_second)
      ? st.predicted_per_second
      : undefined;

  // Hidden or summarized reasoning: the speed covers the answer, Tokens the whole reply.
  const answerTokens = hasPredicted ? studioAnswerTokens(st, timing.tokenCount) : null;

  const badgeText = predictedRate != null
    ? `${predictedRate.toFixed(1)} tok/s`
    : formatTimingMs(timing.totalStreamTime);

  return (
    <ReplyTiming badge={badgeText} side={side} className={className}>
      {st ? (
        isDiffusion ? (
        <>
          {timing.firstTokenTime !== undefined && (
            <Row label={t("generationStats.timing.firstToken")}>
              {formatTimingMs(timing.firstTokenTime)}
            </Row>
          )}
          {st?.diffusion_parallel_tok_s != null && (
            <Row label={t("generationStats.timing.speedInStep")}>
              {formatRate(st.diffusion_parallel_tok_s)}
            </Row>
          )}
          {st?.diffusion_effective_tok_s != null && (
            <Row label={t("generationStats.timing.effective")}>
              {formatRate(st.diffusion_effective_tok_s)}
            </Row>
          )}
          {st?.diffusion_output_tok_s != null && (
            <Row label={t("generationStats.timing.output")}>{formatRate(st.diffusion_output_tok_s)}</Row>
          )}
          {st?.diffusion_steps != null && (
            <Row label={t("generationStats.timing.denoising")}>
              {t(
                st.diffusion_steps === 1
                  ? "generationStats.timing.stepsOne"
                  : "generationStats.timing.steps",
                { count: formatNumber(st.diffusion_steps) },
              )}
              {st?.diffusion_blocks != null
                ? `, ${t(
                    st.diffusion_blocks === 1
                      ? "generationStats.timing.blocksOne"
                      : "generationStats.timing.blocks",
                    { count: formatNumber(st.diffusion_blocks) },
                  )}`
                : ""}
            </Row>
          )}
          {st?.diffusion_canvas != null && (
            <Row label={t("generationStats.timing.canvas")}>{tokens(t, st.diffusion_canvas)}</Row>
          )}
          {(st?.diffusion_wall_ms ?? st?.predicted_ms) != null && (
            <Row label={t("generationStats.timing.generation")}>
              {formatTimingMs(st.diffusion_wall_ms ?? st.predicted_ms)}
            </Row>
          )}
          {timing.tokenCount !== undefined && (
            <Row label={t("generationStats.timing.answerTokens")}>{formatNumber(timing.tokenCount)}</Row>
          )}
          {(st?.diffusion_prompt_n ?? st?.prompt_n) != null && (
            <Row label={t("generationStats.timing.prompt")}>
              {tokens(t, st.diffusion_prompt_n ?? st.prompt_n)}
            </Row>
          )}
          <div className="my-0.5 border-t border-border/40" />
          <Row label={t("generationStats.timing.total")}>{formatTimingMs(timing.totalStreamTime)}</Row>
          <Row label={t("generationStats.timing.chunks")}>{timing.totalChunks}</Row>
        </>
        ) : (
        <ReplyTimingRows
          promptMs={st.prompt_ms}
          promptApprox={promptApprox}
          promptRate={(st.prompt_n ?? 0) > 1 ? st.prompt_per_second : undefined}
          generationMs={hasPredicted ? st.predicted_ms : undefined}
          rate={predictedRate}
          answerTokens={answerTokens}
          tokens={timing.tokenCount}
          draftN={st.draft_n}
          draftAccepted={st.draft_n_accepted}
          firstTokenMs={timing.firstTokenTime}
          denoisingSteps={st.diffusion_steps}
          denoisingBlocks={st.diffusion_blocks}
          cacheHits={cacheHits}
          cacheWrites={cacheWrites}
          totalMs={timing.totalStreamTime}
          chunks={timing.totalChunks}
          stopReason={stopReason}
        />
        )
      ) : (
        <>
          {timing.firstTokenTime !== undefined && (
            <Row label={t("generationStats.timing.firstToken")}>
              {formatTimingMs(timing.firstTokenTime)}
            </Row>
          )}
          {cacheHits > 0 && (
            <Row label={t("generationStats.timing.cacheHits")}>{formatNumber(cacheHits)}</Row>
          )}
          {cacheWrites > 0 && (
            <Row label={t("generationStats.timing.cacheWrites")}>{formatNumber(cacheWrites)}</Row>
          )}
          <Row label={t("generationStats.timing.total")}>{formatTimingMs(timing.totalStreamTime)}</Row>
          <Row label={t("generationStats.timing.chunks")}>{timing.totalChunks}</Row>
          {stopReason !== null && (
            <Row label={t("generationStats.timing.stopReason")} plain>{stopReason}</Row>
          )}
        </>
      )}
    </ReplyTiming>
  );
};
