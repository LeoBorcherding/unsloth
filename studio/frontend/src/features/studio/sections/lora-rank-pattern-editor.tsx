// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import {
  type LoraPatternRow,
  loraPatternRowError,
} from "@/features/training/lib/lora-pattern";
import { useT } from "@/i18n";
import { Cancel01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement } from "react";
import { ParamsRow } from "./params-section-controls";

function optionalNumber(raw: string): number | null {
  return raw.trim() === "" ? null : Number(raw);
}

/** Per-module rank and alpha overrides (PEFT rank_pattern / alpha_pattern). */
export function LoraRankPatternEditor({
  rows,
  onChange,
}: {
  rows: LoraPatternRow[];
  onChange: (rows: LoraPatternRow[]) => void;
}): ReactElement {
  const t = useT();
  const update = (index: number, patch: Partial<LoraPatternRow>) =>
    onChange(rows.map((row, i) => (i === index ? { ...row, ...patch } : row)));

  return (
    <div className="flex flex-col gap-1.5 pt-1">
      <ParamsRow
        label={t("studio.params.rankPattern")}
        tooltip={t("studio.params.rankPatternTooltip")}
      >
        <button
          type="button"
          onClick={() =>
            onChange([...rows, { pattern: "", rank: null, alpha: null }])
          }
          className="flex cursor-pointer items-center gap-1 text-ui-11 text-muted-foreground hover:text-foreground"
        >
          <HugeiconsIcon icon={PlusSignIcon} className="size-3" />
          {t("studio.params.rankPatternAdd")}
        </button>
      </ParamsRow>
      {rows.map((row, index) => {
        const error = loraPatternRowError(row, rows);
        return (
          // biome-ignore lint/suspicious/noArrayIndexKey: rows have no identity besides position while a pattern is typed.
          <div key={index} className="flex flex-col gap-0.5">
            <div className="flex items-center gap-1.5">
              <Input
                aria-label={t("studio.params.rankPatternModule")}
                placeholder="down_proj"
                value={row.pattern}
                onChange={(event) =>
                  update(index, { pattern: event.target.value })
                }
                className="h-7 min-w-0 flex-1 font-mono text-ui-11"
              />
              <Input
                aria-label={t("studio.params.rank")}
                type="number"
                min="1"
                step="1"
                placeholder="r"
                value={row.rank ?? ""}
                onChange={(event) =>
                  update(index, { rank: optionalNumber(event.target.value) })
                }
                className="h-7 w-16 font-mono text-ui-11"
              />
              <Input
                aria-label={t("studio.params.alpha")}
                type="number"
                min="1"
                step="1"
                placeholder="alpha"
                value={row.alpha ?? ""}
                onChange={(event) =>
                  update(index, { alpha: optionalNumber(event.target.value) })
                }
                className="h-7 w-16 font-mono text-ui-11"
              />
              <button
                type="button"
                aria-label={t("studio.params.rankPatternRemove")}
                onClick={() => onChange(rows.filter((_, i) => i !== index))}
                className="cursor-pointer text-muted-foreground hover:text-foreground"
              >
                <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
              </button>
            </div>
            {error && (
              <p className="text-ui-10 text-destructive">
                {t(`studio.params.rankPatternError.${error}`)}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
}
