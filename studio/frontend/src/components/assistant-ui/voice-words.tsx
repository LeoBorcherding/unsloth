// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { heardWordsOf, spokenLineOf, subscribeHeardWords } from "@/features/chat";
import { useT } from "@/i18n";
import { VolumeHighIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAuiState } from "@assistant-ui/react";
import { type FC, useSyncExternalStore } from "react";

/** The words a spoken turn was heard as, until they are saved into the message. */
export function useHeardWords(messageId: string): string | null {
  return useSyncExternalStore(subscribeHeardWords, () => heardWordsOf(messageId));
}

/** What the voice said for this reply, above the full answer. */
export const SpokenLine: FC = () => {
  const t = useT();
  const id = useAuiState(({ message }) => message.id);
  const metadata = useAuiState(({ message }) => message.metadata);
  const said = useSyncExternalStore(subscribeHeardWords, () => spokenLineOf(id, metadata));
  if (!said) return null;
  return (
    <p dir="auto" className="aui-voice-spoken-line mb-3 text-pretty [overflow-wrap:anywhere]">
      <HugeiconsIcon
        icon={VolumeHighIcon}
        strokeWidth={1.75}
        className="me-1.5 inline-block size-3.5 align-[-0.15em] text-muted-foreground"
        aria-hidden="true"
      />
      <span className="sr-only">{t("voice.saidAloud")} </span>
      {said}
    </p>
  );
};
