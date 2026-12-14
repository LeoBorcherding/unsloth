// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import {
  Check,
  CircleSlash,
  CornerDownRight,
  Pause,
  Pencil,
  Play,
  ShieldCheck,
  Target,
  TriangleAlert,
  X,
} from "lucide-react";
import type { ReactNode } from "react";
import { type GoalEventIcon, goalEventLine } from "./goal-events";
import type { TranscriptBlock } from "./transcript-model";
import { Chip } from "./ui";

const icons: Record<GoalEventIcon, ReactNode> = {
  started: <Target strokeWidth={2} />,
  edited: <Pencil strokeWidth={2} />,
  paused: <Pause className="size-3! fill-current" strokeWidth={0} />,
  resumed: <Play className="size-3! fill-current" strokeWidth={0} />,
  cleared: <X strokeWidth={2} />,
  blocked: <TriangleAlert className="text-coding-amber-icon" strokeWidth={2} />,
  met: <Check className="text-primary" strokeWidth={2.5} />,
  limit: <CircleSlash strokeWidth={2} />,
  verified: <ShieldCheck className="text-primary" strokeWidth={2.25} />,
  accepted: <CornerDownRight strokeWidth={2} />,
};

/** One quiet line for a goal change, its time on the right. */
export function GoalEventRow({
  block,
}: { block: Extract<TranscriptBlock, { kind: "goal" }> }) {
  const line = goalEventLine(block.event, block.before, block.row.at);
  return (
    <div
      className="flex h-7 min-w-0 items-center gap-2.25 font-heading text-ui-12p5 text-muted-foreground"
      data-reading-key={block.key}
      data-native-entry={block.row.id}
    >
      <span
        className={cn(
          "grid w-3.5 shrink-0 place-items-center [&>svg]:size-3.25",
          line.icon === "blocked" && "text-coding-amber-icon",
        )}
        aria-hidden={true}
      >
        {icons[line.icon]}
      </span>
      <span className="min-w-0 flex-1 truncate">
        <span className="font-medium text-nav-fg">{line.label}</span>
        {line.detail && ` · ${line.detail}`}
      </span>
      {line.time && (
        <time
          dateTime={block.row.at ?? undefined}
          className="shrink-0 text-ui-12 text-muted-foreground/80 tabular-nums"
        >
          {line.time}
        </time>
      )}
    </div>
  );
}

/** Marks the message that started a goal. */
export function GoalTag() {
  return (
    <span className="mr-1.5">
      <Chip variant="tag" icon={<Target strokeWidth={2} aria-hidden={true} />}>
        goal
      </Chip>
    </span>
  );
}
