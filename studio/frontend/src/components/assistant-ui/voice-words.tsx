// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shownWordsOf, spokenLineOf, subscribeHeardWords, useChatRuntimeStore, voiceAsidesOf } from "@/features/chat";
import { useT } from "@/i18n";
import { VolumeHighIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAuiState } from "@assistant-ui/react";
import { type FC, useSyncExternalStore } from "react";

/** The words a spoken turn was heard as, as they come, until they are saved into the message. */
export function useHeardWords(messageId: string): string | null {
  return useSyncExternalStore(subscribeHeardWords, () => shownWordsOf(messageId));
}

const WAVE = [0.4, 0.75, 1, 0.55, 0.85, 0.45, 0.95, 0.6, 0.35];

/** A spoken turn with no words yet: a sound wave, moving while they are written down, then the words. */
export const HeardTurnText: FC<{ heard: string | null }> = ({ heard }) => {
  const t = useT();
  const live = useChatRuntimeStore((s) => s.voiceMode !== "off");
  const newest = useAuiState(
    ({ thread, message }) => thread.messages.filter((m) => m.role === "user").at(-1)?.id === message.id,
  );
  const answering = useAuiState(({ thread }) => thread.isRunning || thread.messages.at(-1)?.role === "user");
  if (heard) return <p className="fade-in animate-in duration-300 motion-reduce:animate-none">{heard}</p>;
  const writing = live && newest && answering;
  return (
    <p className="flex h-[1.5em] items-center gap-[3px]" data-writing={writing || undefined}>
      <span className="sr-only">{t(writing ? "voice.writingDown" : "voice.message")}</span>
      {WAVE.map((height, i) => (
        <span
          // biome-ignore lint/suspicious/noArrayIndexKey: a fixed row of bars
          key={i}
          aria-hidden="true"
          className="aui-heard-wave-bar w-[3px] rounded-full bg-current opacity-60"
          style={{ height: `${height}em`, animationDelay: `${i * -110}ms` }}
        />
      ))}
    </p>
  );
};

const Aloud: FC<{ children: string }> = ({ children }) => {
  const t = useT();
  return (
    <>
      <HugeiconsIcon
        icon={VolumeHighIcon}
        strokeWidth={1.75}
        className="me-1.5 inline-block size-3.5 align-[-0.15em] text-muted-foreground"
        aria-hidden="true"
      />
      <span className="sr-only">{t("voice.saidAloud")} </span>
      {children}
    </>
  );
};

/** What was said while this reply was written, then what the voice said for it, above the full answer. */
export const SpokenLine: FC = () => {
  const id = useAuiState(({ message }) => message.id);
  const metadata = useAuiState(({ message }) => message.metadata);
  const said = useSyncExternalStore(subscribeHeardWords, () => spokenLineOf(id, metadata));
  const asides = useSyncExternalStore(subscribeHeardWords, () => voiceAsidesOf(id, metadata));
  // Said exactly as written: the answer below already shows it.
  const written = useAuiState(({ message }) =>
    message.content.map((part) => (part.type === "text" ? part.text : "")).join(" "),
  );
  const same = said?.replace(/\s+/g, " ").trim() === written.replace(/\s+/g, " ").trim();
  if (!asides.length && (!said || same)) return null;
  return (
    <>
      {asides.map((aside, i) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: only ever appended to
        <div key={i} dir="auto" className="aui-voice-aside mb-3 text-sm text-muted-foreground [overflow-wrap:anywhere]">
          {aside.heard ? <p>&ldquo;{aside.heard}&rdquo;</p> : null}
          <p>
            <Aloud>{aside.said}</Aloud>
          </p>
        </div>
      ))}
      {said && !same ? (
        <p dir="auto" className="aui-voice-spoken-line mb-3 text-pretty [overflow-wrap:anywhere]">
          <Aloud>{said}</Aloud>
        </p>
      ) : null}
    </>
  );
};
