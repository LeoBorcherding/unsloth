// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup column while a sweep runs: the row being measured, what the run is, and Stop.

import { type ReactElement, useState } from "react";
import {
  type BenchRun,
  CUSTOM_PROMPT_ID,
  PROMPT_SETS,
  SWEEP_TITLE,
  familyOf,
  rowQuants,
  runProgress,
  scaledLoras,
  stepText,
} from "../lib/bench-math";
import { MetaRow, RunClock, RunningCard } from "./bench-parts";
import { useFamilyColors } from "./family-colors";
import { SettingsRows } from "./run-preview";

/** Names one or two; more show as a count, with the names for the tooltip and screen readers. */
function ListRow({ label, items }: { label: string; items: string[] }): ReactElement {
  const all = items.join(", ");
  return (
    <MetaRow
      label={label}
      value={
        items.length > 2 ? (
          <>
            <span aria-hidden={true}>{items.length}</span>
            <span className="sr-only">{all}</span>
          </>
        ) : (
          all
        )
      }
      title={all}
    />
  );
}

export function RunningPanel({
  run,
  progress,
  onStop,
}: {
  run: BenchRun;
  progress: string;
  onStop: () => void;
}): ReactElement {
  const colors = useFamilyColors();
  const { config } = run;
  const [stopping, setStopping] = useState(false);
  const { current, index, done, total, fraction } = runProgress(run);
  const quants = rowQuants(config.variants);
  const loras = scaledLoras(config.variants);
  const variant = config.variants.find((v) => v.label === current);
  const prompt =
    config.promptSet === CUSTOM_PROMPT_ID
      ? "Your own"
      : PROMPT_SETS.find((p) => p.id === config.promptSet)?.name;
  return (
    <RunningCard
      eyebrow={
        current ? `Row ${index + 1} of ${run.outcomes.length}` : "Running"
      }
      title={current ?? progress}
      color={variant ? colors[familyOf(variant.load)] : undefined}
      step={current ? stepText(progress, current) : undefined}
      fraction={fraction}
      clock={<RunClock since={run.createdAt} fraction={fraction} />}
      stopNote="Rows already measured are kept."
      stopping={stopping}
      onStop={() => {
        setStopping(true);
        onStop();
      }}
    >
      {config.sweep !== "none" && (
        <MetaRow label="Sweep" value={SWEEP_TITLE[config.sweep]} />
      )}
      {quants.length > 1 && <ListRow label="Quants" items={quants} />}
      {loras.length > 0 && <ListRow label="LoRA Adapters" items={loras} />}
      <MetaRow label="Generations" value={`${done} of ${total}`} />
      {prompt && <MetaRow label="Prompt" value={prompt} />}
      <MetaRow
        label="Each row"
        value={`${config.repetitions} run${config.repetitions === 1 ? "" : "s"}${config.warmup ? ` + ${config.warmup} warm-up` : ""}`}
      />
      <MetaRow label="Max tokens" value={config.maxTokens.toLocaleString()} />
      <SettingsRows />
    </RunningCard>
  );
}
