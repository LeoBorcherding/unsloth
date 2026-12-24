// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import type { GrpoConfig } from "@/config/training";
import { grpoRewardRequests, testGrpoRewards } from "@/features/training";
import type { GrpoRewardTestResult } from "@/features/training/types/api";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";

function formatScore(score: number): string {
  return Number.isInteger(score) ? String(score) : score.toFixed(3);
}

/** Scores one typed completion with the current rewards, with a one-line reason per reward. */
export function GrpoRewardTest({ grpo }: { grpo: GrpoConfig }): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [completion, setCompletion] = useState("");
  const [answer, setAnswer] = useState("");
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<GrpoRewardTestResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setResults(
        await testGrpoRewards({
          rewards: grpoRewardRequests(grpo),
          prompt,
          completion,
          answer: answer.trim() ? answer : null,
          system_prompt: grpo.systemPrompt.trim() || null,
        }),
      );
    } catch (err) {
      setResults(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <Collapsible open={open} onOpenChange={setOpen} data-testid="grpo-reward-test">
      <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={`size-3.5 transition-transform ${open ? "rotate-180" : ""}`}
        />
        {t("studio.params.grpoTestRewards")}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 flex flex-col gap-2">
        <Input
          aria-label={t("translate.promptLabel")}
          placeholder={t("translate.promptLabel")}
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          maxLength={20000}
          className="w-full"
        />
        <Textarea
          aria-label={t("studio.params.grpoTestCompletion")}
          placeholder={t("studio.params.grpoTestCompletion")}
          value={completion}
          onChange={(event) => setCompletion(event.target.value)}
          maxLength={50000}
          rows={4}
          className="w-full font-mono text-xs"
        />
        <Input
          aria-label={t("studio.params.grpoTestAnswer")}
          placeholder={t("studio.params.grpoTestAnswer")}
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
          className="w-full font-mono"
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="self-start"
          disabled={running || !completion.trim() || grpo.rewards.length === 0}
          onClick={run}
        >
          {t("studio.params.grpoTestRun")}
        </Button>
        {error && <span className="text-xs text-destructive">{error}</span>}
        {results?.map((result) => (
          <span key={result.name} className="text-xs" data-testid="grpo-reward-test-result">
            <span className="font-mono">{result.name}</span>
            {": "}
            <span className="font-mono">
              {result.score == null
                ? t("studio.params.grpoTestNoScore")
                : formatScore(result.score)}
            </span>
            {result.detail && (
              <span className="text-muted-foreground">{` (${result.detail})`}</span>
            )}
          </span>
        ))}
      </CollapsibleContent>
    </Collapsible>
  );
}
