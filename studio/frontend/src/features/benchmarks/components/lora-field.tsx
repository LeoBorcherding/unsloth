// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Which LoRA adapters to run, from the same lists and at the same scales as Run settings' LoRA manager.

import {
  DropdownMenuCheckboxItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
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
import { type ReactElement, useMemo } from "react";
import { type BenchLora, MAX_LORAS, NO_ADAPTER_LABEL, canPickLora, lorasFromArgs, modelShort } from "../lib/bench-math";
import { otherBase } from "../lib/lora-fit";
import { CHAT_LORAS, useBenchmarksStore } from "../stores/benchmarks-store";
import { Field } from "./bench-parts";
import { PickerMenu } from "./picker-menu";

const keepOpen = (e: Event) => e.preventDefault();

export function LoraField({
  model,
  ownModel,
}: {
  model: string | null;
  /** Whether MODEL is the one chat has loaded: chat's adapters don't follow to another. */
  ownModel: boolean;
}): ReactElement {
  const loras = useBenchmarksStore((s) => s.loras);
  const noAdapter = useBenchmarksStore((s) => s.noAdapter);
  const stackLoras = useBenchmarksStore((s) => s.stackLoras);
  const pick = useBenchmarksStore((s) => s.pickLoras);
  const trained = useChatRuntimeStore((s) => s.loras);
  const chatArgs = useChatRuntimeStore((s) => s.loadedLlamaExtraArgs);
  const downloaded = useCachedLoraAdapters();
  const remembered = useModelLorasStore((s) =>
    model ? s.byModel[normalizeModelIdentity(model)] : undefined,
  );
  const rows = useMemo(
    () => [...trained, ...downloadedLoraRows(downloaded)],
    [trained, downloaded],
  );
  // The run or repo: every export of one base has the same file name.
  const nameOf = (path: string) => rows.find((r) => r.ggufAdapter === path)?.name ?? loraAdapterLabel(path);
  const chat = (ownModel ? lorasFromArgs(chatArgs) : []).map((l) => ({ ...l, name: nameOf(l.path) }));
  const asChat = loras.length === 0 && !noAdapter;
  const choices = loraAdapterChoices(rows);
  const listed = new Set(choices.map((c) => c.path));
  // An adapter typed into Run settings is in no scan, only in the model's own list there, or in chat's arguments.
  const typed = new Set(
    [...modelLoras(remembered ?? [], null), ...chat, ...loras].map((l) => l.path).filter((p) => !listed.has(p)),
  );
  const { matching, other } = splitLoraChoicesByBase(choices, model);
  const groups = [
    {
      label: "For this model",
      rows: [
        ...matching,
        ...[...typed].map((path) => ({ path, label: loraAdapterLabel(path), baseModel: null })),
      ],
    },
    { label: "Other adapters", rows: other },
  ].filter((g) => g.rows.length > 0);

  const toggle = (path: string, baseModel: string | null) => {
    if (loras.some((l) => l.path === path)) {
      pick({ loras: loras.filter((l) => l.path !== path) });
      return;
    }
    const inChat = chat.find((l) => l.path === path);
    const added: BenchLora = inChat ?? {
      path,
      name: nameOf(path),
      scale: remembered?.find((l) => l.path === path)?.scale ?? 1,
      baseModel,
    };
    // The first change starts from what chat runs, against no adapter.
    if (asChat) pick({ loras: inChat ? chat : [...chat, added], noAdapter: true });
    else pick({ loras: [...loras, added] });
  };

  const chatText = chat.length ? chat.map((l) => modelShort(l.name)).join(" + ") : "no adapter";
  const full = asChat
    ? ownModel
      ? `Same as chat (${chatText})`
      : NO_ADAPTER_LABEL
    : [...(noAdapter ? [NO_ADAPTER_LABEL] : []), ...loras.map((l) => modelShort(l.name))].join(", ");
  const count = asChat ? chat.length : loras.length;
  const text =
    count > 2 ? (asChat ? `Same as chat (${count} adapters)` : `${count} adapters`) : full;

  return (
    <Field
      label="LoRA Adapters"
      hint={`Up to ${MAX_LORAS} LoRA adapters to compare, each at the scale set here, where 1 applies it as trained. This measures speed, not the quality of the answers. Chat gets its own adapters back after the run.`}
    >
      <PickerMenu name="LoRA Adapters" text={text} full={full}>
        <DropdownMenuCheckboxItem
          checked={asChat}
          disabled={asChat}
          onCheckedChange={() => pick(CHAT_LORAS)}
          onSelect={keepOpen}
        >
          <span className="flex min-w-0 flex-1 flex-col">
            <span>{ownModel ? "Same as chat" : "None picked"}</span>
            <span className="break-words text-ui-11 text-muted-foreground">{chatText}</span>
          </span>
        </DropdownMenuCheckboxItem>
        <DropdownMenuCheckboxItem
          checked={noAdapter}
          onCheckedChange={(on) => pick(asChat ? { loras: chat, noAdapter: true } : { noAdapter: on === true })}
          onSelect={keepOpen}
        >
          {NO_ADAPTER_LABEL}
        </DropdownMenuCheckboxItem>
        {groups.map((g) => (
          <div key={g.label}>
            <DropdownMenuLabel>{g.label}</DropdownMenuLabel>
            {g.rows.map((c) => {
              const checked = loras.some((l) => l.path === c.path);
              const base = checked || chat.some((l) => l.path === c.path) ? null : otherBase(c.baseModel, model);
              return (
                <DropdownMenuCheckboxItem
                  key={c.path}
                  title={c.path}
                  checked={checked}
                  disabled={!checked && (base !== null || !canPickLora(asChat ? chat : loras, c.path))}
                  onCheckedChange={() => toggle(c.path, c.baseModel)}
                  onSelect={keepOpen}
                >
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="break-words">{c.label}</span>
                    {base && <span className="text-ui-11 text-muted-foreground">Made for {base}</span>}
                  </span>
                </DropdownMenuCheckboxItem>
              );
            })}
          </div>
        ))}
        {loras.length > 1 && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuCheckboxItem
              checked={stackLoras}
              onCheckedChange={(on) => pick({ stackLoras: on === true })}
              onSelect={keepOpen}
            >
              Stacked together too
            </DropdownMenuCheckboxItem>
          </>
        )}
        {groups.length === 0 && (
          <p className="px-3 py-2 text-ui-11p5 leading-relaxed text-muted-foreground">
            No LoRA adapter GGUFs found. Download one, export one, or add its path under LoRA Adapter in
            Run settings.
          </p>
        )}
      </PickerMenu>
      {loras.length > 0 && (
        <ul className="flex flex-col gap-1" aria-label="LoRA adapters to compare">
          {loras.map((lora) => (
            <li
              key={lora.path}
              title={lora.path}
              data-bench-lora=""
              className="flex min-w-0 items-center gap-2 rounded-lg bg-wash-5 py-1 pl-2.5 pr-1"
            >
              <span className="line-clamp-3 min-w-0 flex-1 break-words text-ui-12 leading-tight text-foreground">
                {modelShort(lora.name)}
              </span>
              <LoraScaleInput
                value={lora.scale}
                title="How strongly the adapter applies. 1 is as trained."
                label={`Scale of ${lora.name}`}
                onCommit={(scale) =>
                  pick({ loras: loras.map((l) => (l === lora ? { ...l, scale } : l)) })
                }
              />
              <button
                type="button"
                aria-label={`Remove ${lora.name}`}
                className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground"
                onClick={() => pick({ loras: loras.filter((l) => l !== lora) })}
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </Field>
  );
}
