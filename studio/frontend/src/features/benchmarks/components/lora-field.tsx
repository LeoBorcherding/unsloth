// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The LoRA sweep's adapters: Run settings' own adapter list and scale slider.

import { Button } from "@/components/ui/button";
import { useChatRuntimeStore } from "@/features/chat";
import { useCachedLoraAdapters } from "@/features/hub";
import {
  LoraAdapterPicker,
  LoraScaleSlider,
  attachedLoraAdapters,
  loraAdapterLabel,
  loraBaseLabel,
  loraOptions,
} from "@/features/model-picker";
import { Cancel01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import { type BenchLora, MAX_LORAS } from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { Field } from "./setup-panel";

/** The adapters chat has loaded, at their scales. */
export function chatLoras(): BenchLora[] {
  const seen = new Map<string, BenchLora>();
  for (const { path, scale } of attachedLoraAdapters(
    useChatRuntimeStore.getState().loadedLlamaExtraArgs,
  ))
    seen.set(path, { path, name: loraAdapterLabel(path), scale: scale ?? 1 });
  return [...seen.values()].slice(0, MAX_LORAS);
}

export function LoraField({ model }: { model: string | null }): ReactElement {
  const loras = useBenchmarksStore((s) => s.config.loras) ?? [];
  const setLoras = useBenchmarksStore((s) => s.setLoras);
  const trained = useChatRuntimeStore((s) => s.loras);
  const downloaded = useCachedLoraAdapters();
  const options = useMemo(
    () => loraOptions(trained, downloaded, model),
    [trained, downloaded, model],
  );
  const [open, setOpen] = useState(false);
  const full = loras.length >= MAX_LORAS;
  const picking = open && !full;

  return (
    <Field
      label="Adapters"
      hint={`Up to ${MAX_LORAS} LoRA adapters. Each one runs alone and stacked with the others, at the scale set here. Scale 1 applies it as trained. Chat gets its own adapters back after the run.`}
      aside={
        <Button
          type="button"
          variant="secondary"
          size="sm"
          disabled={full}
          aria-expanded={picking}
          aria-label="Add a LoRA adapter"
          onClick={() => setOpen((o) => !o)}
          className="h-7 shrink-0 gap-1 rounded-full px-2.5 text-ui-12"
        >
          <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
          Add
        </Button>
      }
    >
      {picking && (
        <LoraAdapterPicker
          options={options}
          attached={new Set(loras.map((l) => l.path))}
          onPick={(path) => {
            const known = options.find((o) => o.path === path);
            if (!loras.some((l) => l.path === path))
              setLoras([...loras, { path, name: known?.name ?? loraAdapterLabel(path), scale: 1 }]);
            setOpen(false);
          }}
          onClose={() => setOpen(false)}
        />
      )}
      {loras.length === 0 && !picking && (
        <p className="text-ui-11p5 leading-relaxed text-muted-foreground">
          Add an adapter to build the rows.
        </p>
      )}
      {loras.length > 0 && (
        <ul className="flex flex-col gap-1" aria-label="LoRA adapters to compare">
          {loras.map((lora) => {
            const known = options.find((o) => o.path === lora.path);
            return (
              <li
                key={lora.path}
                data-bench-lora=""
                className="flex flex-col gap-1 rounded-xl bg-primary/5 py-1.5 pl-2.5 pr-1"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    title={lora.path}
                    className="min-w-0 flex-1 truncate text-ui-12p5 text-foreground"
                  >
                    {lora.name}
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove ${lora.name}`}
                    className="grid size-6 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-primary/15 hover:text-foreground"
                    onClick={() => setLoras(loras.filter((l) => l !== lora))}
                  >
                    <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
                  </button>
                </div>
                <div className="pr-2">
                  <LoraScaleSlider
                    value={lora.scale}
                    dimmed={false}
                    label={`Scale of ${lora.name}`}
                    title="How strongly the adapter applies. 1 is as trained."
                    onCommit={(scale) =>
                      setLoras(loras.map((l) => (l === lora ? { ...l, scale } : l)))
                    }
                  />
                </div>
                {known?.fit === "other" && known.baseModel && (
                  <p className="text-ui-11 text-status-warning">
                    Trained on {loraBaseLabel(known.baseModel)}, so its rows may fail to load
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </Field>
  );
}
