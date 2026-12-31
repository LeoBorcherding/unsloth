// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ComponentProps } from "react";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";

/** The red block under a reply that failed, in Chat and in Code. */
export function ReplyErrorBlock(props: ComponentProps<"div">) {
  return (
    <div
      role="alert"
      {...props}
      className="aui-message-error-root mt-2 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg bg-destructive/10 p-3 text-destructive text-sm dark:bg-destructive/5 dark:text-red-200"
    />
  );
}

export const replyErrorMessageClass =
  "aui-message-error-message min-w-0 flex-1 whitespace-pre-wrap break-words";

export function ReplyErrorRetry(props: ComponentProps<"button">) {
  const t = useT();
  return (
    <button
      type="button"
      {...props}
      className="btn-fill aui-message-error-retry inline-flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium transition-colors "
    >
      <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} className="size-3.5" />
      {t("messageActions.retry")}
    </button>
  );
}
