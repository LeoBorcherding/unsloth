// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The LoRA sweep's adapters, from the same lists and at the same scales as Run settings' LoRA manager.

import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useChatRuntimeStore } from "@/features/chat";
import { useCachedLoraAdapters } from "@/features/hub";
import {
  LoraScaleInput,
  downloadedLoraRows,
  loraAdapterChoices,
  loraAdapterLabel,
  modelLoras,
  normalizeModelIdentity,
  splitLoraChoicesByBase,
  useModelLorasStore,
} from "@/features/model-picker";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import { MAX_LORAS } from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { Field } from "./setup-panel";

export function LoraField({ model }: { model: string | null }): ReactElement {
  const loras = useBenchmarksStore((s) => s.config.loras) ?? [];
  const setLoras = useBenchmarksStore((s) => s.setLoras);
  const trained = useChatRuntimeStore((s) => s.loras);
  const downloaded = useCachedLoraAdapters();
  const remembered = useModelLorasStore((s) =>
    model ? s.byModel[normalizeModelIdentity(model)] : undefined,
  );
  const [pickEpoch, setPickEpoch] = useState(0);
  const rows = useMemo(
    () => [...trained, ...downloadedLoraRows(downloaded)],
    [trained, downloaded],
  );
  const choices = loraAdapterChoices(rows);
  const picked = new Set(loras.map((l) => l.path));
  const listed = new Set(choices.map((c) => c.path));
  // An adapter typed into Run settings is in no scan, only in the model's own list there.
  const typed = modelLoras(remembered ?? [], null).filter((l) => !listed.has(l.path));
  const { matching, other } = splitLoraChoicesByBase(
    choices.filter((c) => !picked.has(c.path)),
    model,
  );
  const groups = [
    {
      label: "For this model",
      rows: [
        ...matching,
        ...typed
          .filter((l) => !picked.has(l.path))
          .map(({ path }) => ({ path, label: loraAdapterLabel(path) })),
      ],
    },
    { label: "Other adapters", rows: other },
  ].filter((g) => g.rows.length > 0);
  const full = loras.length >= MAX_LORAS;

  return (
    <Field
      label="Adapters"
      hint={`Up to ${MAX_LORAS} LoRA adapters. Each one runs alone and stacked with the others, at the scale set here. Scale 1 applies it as trained. Chat gets its own adapters back after the run.`}
    >
      {loras.length > 0 && (
        <ul className="flex flex-col gap-1" aria-label="LoRA adapters to compare">
          {loras.map((lora) => (
            <li
              key={lora.path}
              title={lora.path}
              data-bench-lora=""
              className="flex min-w-0 items-center gap-2 rounded-lg bg-primary/5 py-1 pl-2.5 pr-1"
            >
              <span className="line-clamp-2 min-w-0 flex-1 break-all text-ui-12 leading-tight text-foreground">
                {lora.name}
              </span>
              <LoraScaleInput
                value={lora.scale}
                title="How strongly the adapter applies. 1 is as trained."
                label={`Scale of ${lora.name}`}
                onCommit={(scale) =>
                  setLoras(loras.map((l) => (l === lora ? { ...l, scale } : l)))
                }
              />
              <button
                type="button"
                aria-label={`Remove ${lora.name}`}
                className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-primary/15"
                onClick={() => setLoras(loras.filter((l) => l !== lora))}
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
              </button>
            </li>
          ))}
        </ul>
      )}
      {groups.length > 0 ? (
        <Select
          key={pickEpoch}
          disabled={full}
          onValueChange={(path) => {
            const kept = remembered?.find((l) => l.path === path);
            // The run or repo: every export of one base has the same file name.
            const name = rows.find((r) => r.ggufAdapter === path)?.name ?? loraAdapterLabel(path);
            setLoras([...loras, { path, name, scale: kept?.scale ?? 1 }]);
            setPickEpoch((epoch) => epoch + 1);
          }}
        >
          <SelectTrigger className="w-full" aria-label="Add a LoRA adapter">
            <SelectValue placeholder={full ? `${MAX_LORAS} adapters at most` : "Add adapter"} />
          </SelectTrigger>
          <SelectContent>
            {groups.map((g) => (
              <SelectGroup key={g.label}>
                <SelectLabel>{g.label}</SelectLabel>
                {g.rows.map((c) => (
                  <SelectItem key={c.path} value={c.path} title={c.path}>
                    {c.label}
                  </SelectItem>
                ))}
              </SelectGroup>
            ))}
          </SelectContent>
        </Select>
      ) : (
        <p className="text-ui-11p5 leading-relaxed text-muted-foreground">
          {loras.length > 0
            ? "No other adapters found."
            : "No LoRA adapter GGUFs found. Download one, export one, or add its path under LoRA Adapter in Run settings."}
        </p>
      )}
    </Field>
  );
}
