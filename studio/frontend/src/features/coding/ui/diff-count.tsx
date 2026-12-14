// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";

const shown = (count: number | null): count is number =>
  count !== null && count > 0;

/**
 * `+n −n` line counts. A side shows only when it is a known, non-zero count: an added file reads
 * `+41`, and an unknown count never reads as zero. Renders nothing when neither side shows.
 */
export function DiffCount({
  added,
  removed,
  className,
}: {
  added: number | null;
  removed: number | null;
  className?: string;
}) {
  if (!(shown(added) || shown(removed))) return null;
  return (
    <span
      className={cn(
        "inline-flex shrink-0 gap-1.25 font-mono text-ui-11p5 tabular-nums",
        className,
      )}
    >
      {shown(added) && (
        <span className="text-coding-green-text">{`+${added}`}</span>
      )}
      {shown(removed) && (
        <span className="text-coding-red-text">{`−${removed}`}</span>
      )}
    </span>
  );
}
