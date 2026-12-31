// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ReplyTiming,
  ReplyTimingRows,
  Row,
} from "@/components/assistant-ui/reply-timing";
import {
  formatTimingMs,
  stopReasonLabel,
} from "@/components/assistant-ui/reply-timing-format";
import { StudioSpeechSynthesisAdapter } from "@/features/chat/adapters/studio-speech-synthesis-adapter";
import {
  observeStopReadingButton,
  trackedSpeechAdapter,
} from "@/features/chat/voice/active-speech";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { Check, Copy, Volume2, VolumeX } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import type { ReplyStats } from "./reply-stats";
import type { CodingRow, NativeState } from "./run-types";
import { IconButton } from "./ui";
import { toTurnTiming } from "./workspace-model";

export const messageActionButton =
  "size-8 hover:text-chat-icon-fg-hover [&>svg]:size-[var(--icon-size)]";

export function CopyText({
  text,
  kind,
}: { text: string; kind: "prompt" | "reply" }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) {
      return;
    }
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);
  const label = `${copied ? "Copied" : "Copy"} ${kind}`;
  return (
    <IconButton
      label={label}
      title={label}
      className={messageActionButton}
      onClick={async () => {
        const ok = await copyToClipboard(text);
        setCopied(ok);
        if (!ok) {
          toast.error("Couldn’t copy to the clipboard.");
        }
      }}
    >
      {copied ? <Check aria-hidden={true} /> : <Copy aria-hidden={true} />}
    </IconButton>
  );
}

const speech = trackedSpeechAdapter(new StudioSpeechSynthesisAdapter());
type Utterance = ReturnType<typeof speech.speak>;

export function ReadReply({ text }: { text: string }) {
  const t = useT();
  const enabled = useVoiceSettingsStore((s) => s.ttsEnabled);
  const [reading, setReading] = useState<Utterance | null>(null);
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!reading) {
      return;
    }
    const unobserve = ref.current && observeStopReadingButton(ref.current);
    const unsubscribe = reading.subscribe(() => {
      if (reading.status.type === "ended") {
        setReading(null);
      }
    });
    return () => {
      unobserve?.();
      unsubscribe();
      if (reading.status.type !== "ended") {
        reading.cancel();
      }
    };
  }, [reading]);
  if (!(reading || (enabled && StudioSpeechSynthesisAdapter.isSupported()))) {
    return null;
  }
  const label = t(
    reading ? "messageActions.stopReading" : "messageActions.readAloud",
  );
  return (
    <IconButton
      ref={ref}
      label={label}
      title={label}
      className={messageActionButton}
      data-speaking={reading ? true : undefined}
      onClick={() => {
        if (reading) {
          reading.cancel();
        } else {
          setReading(speech.speak(text));
        }
      }}
    >
      {reading ? (
        <VolumeX aria-hidden={true} className="text-destructive" />
      ) : (
        <Volume2 aria-hidden={true} />
      )}
    </IconButton>
  );
}

const speedBadge = "h-8 rounded-full px-2";

/** The model server's own figures for one finished turn. */
export function ReplySpeed({ stats }: { stats: ReplyStats }) {
  const t = useT();
  const { stopReason, ...figures } = stats;
  return (
    <ReplyTiming
      badge={`${stats.rate.toFixed(1)} tok/s`}
      side="top"
      className={speedBadge}
    >
      <ReplyTimingRows
        {...figures}
        stopReason={stopReasonLabel(t, stopReason, stopReason)}
      />
    </ReplyTiming>
  );
}

/** For the latest reply when its server sent no timings, as cloud providers don't.
 * The clock starts at the first bytes of the response, which can be before the first token. */
export function MeasuredResponseSpeed({
  native,
  row,
}: {
  native: NativeState;
  row: CodingRow;
}) {
  const t = useT();
  const { usage } = native;
  const last = native.requests.at(-1);
  const response = usage?.last_response;
  const { durationMs } = toTurnTiming(usage);
  if (
    native.active_request ||
    last?.status !== "completed" ||
    (row.request_id && row.request_id !== last.id) ||
    usage?.stale ||
    !response ||
    response.output_tokens !== row.response_output_tokens ||
    !Number.isSafeInteger(response.output_tokens) ||
    response.output_tokens <= 0 ||
    !Number.isFinite(response.duration_ms) ||
    response.duration_ms <= 0
  ) {
    return null;
  }
  // The time covers thinking, which `output_tokens` leaves out.
  const tokens = row.reply?.tokens ?? response.output_tokens;
  const speed = `~${((tokens * 1000) / response.duration_ms).toFixed(1)} tok/s`;
  return (
    <ReplyTiming badge={speed} side="top" className={speedBadge}>
      <strong>Latest model response</strong>
      <Row label={t("generationStats.timing.speed")}>{speed}</Row>
      <Row label={t("generationStats.timing.tokens")}>
        {tokens.toLocaleString()}
      </Row>
      <Row label="Response time">{formatTimingMs(response.duration_ms)}</Row>
      {durationMs != null && Number.isFinite(durationMs) && durationMs >= 0 && (
        <Row label="Whole turn">{formatTimingMs(durationMs)}</Row>
      )}
      <p className="max-w-56 text-muted-foreground">
        The model’s server sent no timings. This is measured from its first
        response, so it can include a wait before the first token.
      </p>
    </ReplyTiming>
  );
}
