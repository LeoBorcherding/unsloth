// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import type { RlSample } from "@/features/training";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import {
  type RankedSampleItem,
  type ScoreTone,
  formatSampleScore,
  rankSampleItems,
  rlRewardLabel,
  sampleScoreTone,
} from "./grpo-sample-items";

const CHIP_CLASS =
  "inline-flex h-5 items-center gap-1 rounded-md px-1.5 font-mono text-ui-11";
const LABEL_CLASS = "text-xs font-medium text-muted-foreground";
const TONE_CLASS: Record<ScoreTone, string> = {
  neutral: "bg-muted text-muted-foreground",
  positive:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300",
  negative: "bg-rose-100 text-rose-700 dark:bg-rose-950/50 dark:text-rose-300",
};
// About where the clamp starts cutting.
const CLAMP_CHARS = 280;
const CLAMP_LINES = 4;

function ClampedText({
  text,
  mono = false,
}: {
  text: string;
  mono?: boolean;
}): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const long =
    text.length > CLAMP_CHARS || text.split("\n").length > CLAMP_LINES;
  return (
    <div className="flex min-w-0 flex-col items-start gap-1">
      <p
        className={cn(
          "w-full whitespace-pre-wrap break-words text-ui-11p5 leading-ui-15 text-foreground",
          mono && "font-mono",
          long && !open && "line-clamp-4",
        )}
      >
        {text}
      </p>
      {long && (
        <Button
          type="button"
          size="xs"
          variant="ghost"
          className="-ml-2.5 text-muted-foreground"
          onClick={() => setOpen(!open)}
        >
          {open
            ? t("studio.charts.grpoSamplesShowLess")
            : t("studio.charts.grpoSamplesShowMore")}
        </Button>
      )}
    </div>
  );
}

function SampleItem({ item }: { item: RankedSampleItem }): ReactElement {
  const t = useT();
  return (
    <div
      className={cn(
        "flex min-w-0 flex-col gap-2 rounded-xl border p-3",
        item.best ? "border-emerald-500/50" : "border-border/70",
      )}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span
          className={cn(
            CHIP_CLASS,
            "font-medium",
            TONE_CLASS[sampleScoreTone(item.total)],
          )}
        >
          {t("studio.charts.grpoSamplesTotal")} {formatSampleScore(item.total)}
        </span>
        {Object.entries(item.rewards).map(([name, score]) => (
          <span
            key={name}
            className={cn(CHIP_CLASS, TONE_CLASS[sampleScoreTone(score)])}
          >
            {rlRewardLabel(name, t)} {formatSampleScore(score)}
          </span>
        ))}
      </div>
      <ClampedText
        text={item.completion || t("studio.charts.grpoSamplesEmpty")}
        mono={true}
      />
    </div>
  );
}

/** One prompt's GRPO completions with their reward scores, best first; collapsed until opened. */
export function GrpoSamplesCard({
  sample,
}: {
  sample: RlSample;
}): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const items = useMemo(() => rankSampleItems(sample.items), [sample.items]);

  return (
    <Card size="sm" data-testid="grpo-samples-card">
      <Collapsible open={open} onOpenChange={setOpen}>
        <CardHeader>
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center justify-between gap-2 text-left">
            <CardTitle className="flex items-center gap-1.5 text-sm">
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn(
                  "size-3.5 text-muted-foreground transition-transform",
                  open && "rotate-180",
                )}
              />
              {t("studio.charts.grpoSamplesTitle")}
            </CardTitle>
            {sample.step !== null && (
              <span className="text-xs text-muted-foreground">
                {t("studio.charts.step", { step: sample.step })}
              </span>
            )}
          </CollapsibleTrigger>
          <p className="text-ui-11p5 text-muted-foreground/85">
            {t("studio.charts.grpoSamplesDescription")}
          </p>
        </CardHeader>
        <CollapsibleContent>
          <CardContent className="flex flex-col gap-4 pt-3">
            <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,14rem)]">
              <div className="flex min-w-0 flex-col gap-1">
                <p className={LABEL_CLASS}>
                  {t("studio.charts.grpoSamplesPrompt")}
                </p>
                <ClampedText key={`p-${sample.seq}`} text={sample.prompt} />
              </div>
              {sample.answer !== null && (
                <div className="flex min-w-0 flex-col gap-1">
                  <p className={LABEL_CLASS}>
                    {t("studio.charts.grpoSamplesAnswer")}
                  </p>
                  <ClampedText
                    key={`a-${sample.seq}`}
                    text={sample.answer}
                    mono={true}
                  />
                </div>
              )}
            </div>
            <div className="grid gap-3 lg:grid-cols-2">
              {items.map((item) => (
                <SampleItem key={`${sample.seq}-${item.index}`} item={item} />
              ))}
            </div>
          </CardContent>
        </CollapsibleContent>
      </Collapsible>
    </Card>
  );
}
