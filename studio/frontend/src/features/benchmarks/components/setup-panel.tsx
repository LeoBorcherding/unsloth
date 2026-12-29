// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup side panel and the model strip, built from the pieces Train and the Hub use:
// Train's field labels and Selects, the Hub's stat pills, the shared Checkbox and Input.

import { SegmentedTabsList } from "@/components/segmented-tabs";
import { Checkbox } from "@/components/ui/checkbox";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import {
  type InferenceStatusResponse,
  useChatRuntimeStore,
} from "@/features/chat";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import {
  ArrowDown01Icon,
  Cancel01Icon,
  PlusSignIcon,
  StarIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ReactElement,
  type ReactNode,
  useMemo,
  useState,
} from "react";
import {
  CUSTOM_PROMPT_ID,
  FAMILY_LABEL,
  type Family,
  type ModelShape,
  PROMPT_SETS,
  SWEEP_BLURB,
  SWEEP_KINDS,
  SWEEP_TITLE,
  type SweepKind,
  type Variant,
  combinedText,
  familyOf,
  fileSizes,
  fmtSize,
  sameQuant,
} from "../lib/bench-math";
import { isSingleFile } from "../api/quants";
import { type BenchKind, quantRows, useBenchmarksStore } from "../stores/benchmarks-store";
import { BenchModelPicker } from "./bench-model-picker";
import { SETUP_SELECT } from "./bench-ui";
import { useFamilyColors } from "./family-colors";
import { useFitToViewport } from "./use-fit-to-viewport";

export function StatPill({
  icon,
  value,
  label,
  title,
}: {
  icon?: IconSvgElement;
  value: ReactNode;
  label?: string;
  title?: string;
}): ReactElement {
  return (
    <span
      title={title}
      className="inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-[color-mix(in_srgb,var(--foreground)_calc(8%*var(--contrast-edge-gain,1)),transparent)] bg-[color-mix(in_srgb,var(--foreground)_calc(2.5%*var(--contrast-wash-gain,1)),transparent)] px-3 text-ui-12 leading-none text-muted-foreground dark:bg-[color-mix(in_srgb,var(--foreground)_calc(6.5%*var(--contrast-wash-gain,1)),transparent)]"
    >
      {icon && (
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-3.5" />
      )}
      <span className="font-semibold tabular-nums text-foreground">
        {value}
      </span>
      {label && <span>{label}</span>}
    </span>
  );
}

export function Field({
  label,
  hint,
  aside,
  className,
  children,
}: {
  label: string;
  hint?: string;
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-ui-11 font-medium uppercase tracking-[0.05em] text-muted-foreground/70">
          {label}
          {hint && <InfoHint>{hint}</InfoHint>}
        </span>
        {aside}
      </div>
      {children}
    </div>
  );
}

/** Clamps on blur, not per keystroke, so clearing it to type doesn't snap to the minimum. */
export function CountInput({
  value,
  min,
  max,
  step,
  onCommit,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onCommit: (n: number) => void;
}): ReactElement {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const n = Number(draft);
    if (draft.trim() !== "" && Number.isFinite(n))
      onCommit(Math.min(max, Math.max(min, Math.round(n))));
    setDraft(null);
  };
  return (
    <Input
      type="number"
      value={draft ?? value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
      }}
      className="text-center font-mono tabular-nums"
    />
  );
}

/** Filled for on, a ring for off. The colour is the family's, so it doubles as the legend. */
function Dot({
  color,
  filled,
}: {
  color: string;
  filled: boolean;
}): ReactElement {
  return (
    <span
      className="size-2.5 shrink-0 rounded-full border-[1.5px] transition-colors"
      style={
        filled
          ? { background: color, borderColor: color }
          : { background: "transparent", borderColor: color, opacity: 0.6 }
      }
      aria-hidden={true}
    />
  );
}

function shortLabel(label: string, group: string): string {
  const prefix = `${group} \u00b7 `;
  return label.startsWith(prefix) ? label.slice(prefix.length) : label;
}

function VariantRow({
  label,
  title,
  note,
  color,
  active,
  isBase,
  onToggle,
  onBaseline,
}: {
  label: string;
  title: string;
  note?: string;
  color: string;
  active: boolean;
  isBase: boolean;
  onToggle: () => void;
  onBaseline: () => void;
}): ReactElement {
  return (
    <li className="group flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-muted/60">
      <button
        type="button"
        onClick={onToggle}
        aria-pressed={active}
        aria-label={`Include ${title}`}
        className="grid size-5 shrink-0 place-items-center rounded-full"
      >
        <Dot color={color} filled={active} />
      </button>
      <button
        type="button"
        onClick={onToggle}
        className={cn(
          "min-w-0 flex-1 truncate text-left text-ui-12p5",
          active ? "text-foreground" : "text-muted-foreground",
        )}
        title={title}
      >
        {label}
      </button>
      {note && (
        <span className="shrink-0 text-ui-11 tabular-nums text-muted-foreground">{note}</span>
      )}
      <button
        type="button"
        disabled={!active}
        onClick={onBaseline}
        title={isBase ? "Baseline" : "Make this the baseline"}
        className={cn(
          "grid size-6 shrink-0 place-items-center rounded-full transition-colors",
          "text-transparent group-hover:text-muted-foreground/60 hover:!text-foreground focus-visible:text-foreground",
        )}
      >
        <HugeiconsIcon
          icon={StarIcon}
          strokeWidth={1.75}
          className={cn("size-3.5", isBase && "fill-current")}
        />
      </button>
    </li>
  );
}

const KIND_OPTIONS = [
  { value: "sweep", label: "Config sweep" },
  { value: "tune", label: "Auto-tune" },
] as const;

const PROMPT_SEP = "\n---\n";

/** Your own prompts, one field each. Stored as the --- separated text the runner reads. */
function PromptListEditor({
  value,
  onChange,
}: {
  value: string;
  onChange: (v: string) => void;
}): ReactElement {
  // [ \t] not \s: a newline typed at the end of a prompt must stay part of it.
  const list = value.split(/\r?\n[ \t]*---[ \t]*\r?\n/);
  const items = list.length ? list : [""];
  const write = (next: string[]) => onChange(next.join(PROMPT_SEP));
  return (
    <div className="flex flex-col gap-2">
      {items.map((text, i) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: prompts have no identity beyond their slot
        <div key={i} className="group relative">
          <Textarea
            value={text}
            rows={2}
            placeholder={
              i === 0 ? "Explain how a hash map works." : "Another prompt"
            }
            onChange={(e) =>
              write(items.map((t, j) => (j === i ? e.target.value : t)))
            }
            className="min-h-0 resize-y pr-8 text-ui-12p5"
          />
          {items.length > 1 && (
            <button
              type="button"
              onClick={() => write(items.filter((_, j) => j !== i))}
              aria-label={`Remove prompt ${i + 1}`}
              className="absolute right-1.5 top-1.5 grid size-6 place-items-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground group-hover:opacity-100 focus-visible:opacity-100"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-3.5"
              />
            </button>
          )}
        </div>
      ))}
      <button
        type="button"
        onClick={() => write([...items, ""])}
        disabled={items.length >= 12}
        className="inline-flex h-8 items-center justify-center gap-1.5 rounded-full border border-dashed border-border text-ui-12 text-muted-foreground transition-colors hover:border-[color-mix(in_oklab,var(--foreground)_calc(30%*var(--contrast-edge-gain,1)),transparent)] hover:text-foreground disabled:opacity-50"
      >
        <HugeiconsIcon
          icon={PlusSignIcon}
          strokeWidth={1.75}
          className="size-3.5"
        />
        Add prompt
      </button>
      <p className="text-ui-11p5 text-muted-foreground">
        {items.filter((t) => t.trim()).length} prompt
        {items.filter((t) => t.trim()).length === 1 ? "" : "s"}, rotated across
        runs.
      </p>
    </div>
  );
}

/** Picking a model other than the loaded one makes the run load it first, with chat's Run Settings. */
export function SweepsModelPicker({
  status,
  locked,
}: {
  status: InferenceStatusResponse | null;
  locked: boolean;
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const setConfig = useBenchmarksStore((s) => s.setConfig);
  const models = useChatRuntimeStore((s) => s.models);
  // Benchmarks load through llama-server, so only GGUFs are offered.
  const pickable = useMemo(
    () =>
      models
        .filter((m) => m.isGguf)
        .map((m) => ({
          id: m.id,
          name: m.name,
          description: m.description,
          isGguf: m.isGguf,
        })),
    [models],
  );
  return (
    <BenchModelPicker
      models={pickable}
      value={config.tuneModel ?? status?.active_model ?? undefined}
      ggufVariant={
        config.tuneModel
          ? (config.tuneVariant ?? null)
          : (status?.gguf_variant ?? null)
      }
      loaded={!config.tuneModel && Boolean(status?.active_model)}
      locked={locked}
      variant="ghost"
      className="!h-[calc(34px*var(--ui-space-scale,1))] max-w-full"
      placeholder="Pick a GGUF to benchmark"
      onPick={(value, meta) => {
        const same =
          value === status?.active_model &&
          (meta.ggufVariant ?? null) === (status?.gguf_variant ?? null);
        setConfig(
          same
            ? { tuneModel: null, tuneVariant: null }
            : { tuneModel: value, tuneVariant: meta.ggufVariant ?? null },
        );
      }}
    />
  );
}

/** Which downloaded quants to run. The menu stays open, so several can be ticked in one go. */
function QuantPicker({
  model,
  listing,
}: {
  model: string | null;
  listing: { pending: boolean; error: string | null; retry: () => void };
}): ReactElement {
  const all = useBenchmarksStore((s) => s.quants);
  const quantsOf = useBenchmarksStore((s) => s.quantsOf);
  const current = useBenchmarksStore((s) => s.currentQuant);
  const picked = useBenchmarksStore((s) => s.tickedQuants);
  const toggle = useBenchmarksStore((s) => s.toggleQuant);
  // A list read for the last model says nothing about this one.
  const quants = quantsOf === model ? [...all].sort((a, b) => a.sizeBytes - b.sizeBytes) : [];
  const ticked = quants.filter((q) =>
    picked.length ? picked.some((p) => sameQuant(p, q.quant)) : sameQuant(q.quant, current),
  );
  const text = !model
    ? "No model loaded"
    : ticked.length > 0
      ? ticked.map((q) => q.label).join(", ")
      : (current ?? "The loaded file");
  const note = !model
    ? "Load a GGUF model to see its downloaded quants."
    : listing.pending
      ? "Looking for downloaded quants…"
      : isSingleFile(model)
        ? "This model was opened as a single file, so its other quants can't be found. Pick it from the model list to compare them."
        : quants.length < 2
          ? "Download another quant of this model to compare it here."
          : null;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          title={text}
          aria-label={`Quants: ${text}`}
          className="flex h-9 w-full min-w-0 cursor-pointer items-center justify-between gap-1.5 rounded-full border border-border bg-background px-3 text-left text-ui-12p5 outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring disabled:cursor-not-allowed disabled:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
        >
          <span className="min-w-0 truncate">{text}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className="size-4 shrink-0 text-muted-foreground"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[min(50vh,var(--radix-dropdown-menu-content-available-height))] w-[max(var(--radix-dropdown-menu-trigger-width),14rem)] overflow-y-auto"
      >
        {quants.map((q) => (
          <DropdownMenuCheckboxItem
            key={q.quant}
            checked={ticked.includes(q)}
            // One always stays on: a run needs something to load.
            disabled={ticked.length === 1 && ticked[0] === q}
            onCheckedChange={() => toggle(q.quant)}
            onSelect={(e) => e.preventDefault()}
          >
            <span className="min-w-0 flex-1 truncate">{q.label}</span>
            <span className="shrink-0 text-ui-11 tabular-nums text-muted-foreground">
              {fmtSize(q.sizeBytes)}
            </span>
          </DropdownMenuCheckboxItem>
        ))}
        {listing.error ? (
          <p className="px-3 py-2 text-ui-11p5 leading-relaxed text-destructive">
            The downloaded quants could not be read: {listing.error}{" "}
            <button
              type="button"
              onClick={listing.retry}
              className="font-medium underline underline-offset-2 hover:no-underline"
            >
              Try again
            </button>
          </p>
        ) : (
          note && (
            <p className="px-3 py-2 text-ui-11p5 leading-relaxed text-muted-foreground">{note}</p>
          )
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function SetupPanel({
  maxContext,
  shape,
  model,
  listing,
  locked,
}: {
  maxContext: number | null;
  shape: ModelShape | null;
  /** The model the rows will run. */
  model: string | null;
  /** The read of its downloaded quants. */
  listing: { pending: boolean; error: string | null; retry: () => void };
  locked: boolean;
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const setConfig = useBenchmarksStore((s) => s.setConfig);
  const chooseKind = useBenchmarksStore((s) => s.chooseKind);
  const choosePreset = useBenchmarksStore((s) => s.choosePreset);
  const toggleVariant = useBenchmarksStore((s) => s.toggleVariant);
  const colors = useFamilyColors();
  const kind: BenchKind = config.sweep === "tune" ? "tune" : "sweep";
  const on = config.variants.filter((v) => !disabled.includes(v.label)).length;
  const perRow = config.warmup + config.repetitions;
  const allOn = on === config.variants.length;
  const groups = useMemo(() => {
    // Rows of several quants list under their quant, the others under their family.
    const out: { key: string; name: string; family: Family; rows: Variant[] }[] = [];
    for (const v of config.variants) {
      const family = v.group ? "other" : familyOf(v.load);
      const key = v.group ?? family;
      const group = out.find((g) => g.key === key);
      if (group) group.rows.push(v);
      else out.push({ key, name: v.group ?? FAMILY_LABEL[family], family, rows: [v] });
    }
    return out;
  }, [config.variants]);
  const sizes = useMemo(() => fileSizes(config.variants), [config.variants]);
  const quantCount = useBenchmarksStore((s) => quantRows(s).length);
  const settingCount = useBenchmarksStore((s) => s.sweepRows.length);
  const combined =
    kind === "sweep"
      ? combinedText([
          { count: quantCount, noun: "quants" },
          { count: settingCount, noun: "settings" },
        ])
      : null;
  // The groups the user flipped: families start closed, quants open.
  const [flipped, setFlipped] = useState<string[]>([]);
  const [fitRef, fitHeight] = useFitToViewport();
  const prompts = [
    ...PROMPT_SETS.map((p) => ({ id: p.id, name: p.name, hint: p.hint })),
    {
      id: CUSTOM_PROMPT_ID,
      name: "Your own",
      hint: "Put a --- line between prompts so runs can rotate.",
    },
  ];

  return (
    <fieldset
      ref={fitRef}
      disabled={locked}
      style={{ maxHeight: fitHeight ?? undefined }}
      className="corner-squircle flex min-w-0 flex-col gap-6 overflow-y-auto rounded-3xl bg-card px-5 pb-5 pt-4 ring-1 ease-out [&>*]:shrink-0 motion-safe:transition-[max-height] motion-safe:duration-300 ring-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-edge-gain,1)),transparent)] disabled:opacity-60"
    >
        <Tabs
          value={kind}
          onValueChange={(v) => chooseKind(v as BenchKind)}
          className="contents"
        >
          <SegmentedTabsList
            value={kind}
            options={KIND_OPTIONS}
            ariaLabel="Benchmark type"
            size="compact"
            className="w-full"
          />
        </Tabs>

        {kind === "sweep" && (
          <Field
            label="Quants"
            hint="The downloaded quants to run. Tick a second one to compare them. This measures speed, not the quality of the answers."
          >
            <QuantPicker model={model} listing={listing} />
          </Field>
        )}

        {kind === "sweep" ? (
          <Field
            label="Sweep"
            hint={`Which load setting changes from row to row. Everything else comes from chat's Run Settings. ${SWEEP_BLURB[config.sweep]}`}
          >
            <Select
              value={config.sweep}
              onValueChange={(v) =>
                choosePreset(v as SweepKind, maxContext, shape)
              }
            >
              <SelectTrigger className={SETUP_SELECT}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {SWEEP_KINDS.map((k) => (
                  <SelectItem key={k} value={k}>
                    {SWEEP_TITLE[k]}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
        ) : (
          <p className="-mt-3 text-ui-11p5 leading-relaxed text-muted-foreground">
            {SWEEP_BLURB.tune} A simpler setting within 3% of the fastest wins.
          </p>
        )}

        <Field
          label="Compare"
          className="!shrink min-h-[calc(140px*var(--ui-space-scale,1))]"
          hint="Each row is one model load. The star marks the baseline the others are measured against."
          aside={
            <button
              type="button"
              className="text-ui-11 tabular-nums text-muted-foreground hover:text-foreground"
              onClick={() => {
                for (const v of config.variants)
                  if (allOn || disabled.includes(v.label))
                    toggleVariant(v.label);
              }}
            >
              {on} of {config.variants.length} · {allOn ? "clear" : "all"}
            </button>
          }
        >
          {combined && (
            <p className="text-ui-11p5 tabular-nums text-muted-foreground">{combined}</p>
          )}
          <ul className="-mx-2 flex min-h-0 flex-col overflow-y-auto overscroll-contain">
            {groups.map((g) => {
              const rows = g.rows.map((v) => (
                <VariantRow
                  key={v.label}
                  label={
                    g.rows.length === 1 || groups.length === 1
                      ? v.label
                      : shortLabel(v.label, g.name)
                  }
                  title={v.label}
                  note={v.group ? undefined : fmtSize(sizes?.get(v.label))}
                  color={colors[familyOf(v.load)]}
                  active={!disabled.includes(v.label)}
                  isBase={config.baseline === v.label}
                  onToggle={() => toggleVariant(v.label)}
                  onBaseline={() =>
                    setConfig({
                      baseline: config.baseline === v.label ? null : v.label,
                    })
                  }
                />
              ));
              // One family (an offload or KV sweep) is just a list; a lone row keeps its full name.
              if (g.rows.length === 1 || groups.length === 1) return rows;
              const activeHere = g.rows.filter(
                (v) => !disabled.includes(v.label),
              ).length;
              const expanded = flipped.includes(g.key) !== Boolean(g.rows[0].group);
              return (
                <li key={g.key} className="flex flex-col">
                  <div className="flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-muted/60">
                    <button
                      type="button"
                      onClick={() =>
                        setFlipped((o) =>
                          o.includes(g.key)
                            ? o.filter((k) => k !== g.key)
                            : [...o, g.key],
                        )
                      }
                      aria-expanded={expanded}
                      aria-label={`${expanded ? "Collapse" : "Expand"} ${g.name}`}
                      className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:text-foreground"
                    >
                      <HugeiconsIcon
                        icon={ArrowDown01Icon}
                        strokeWidth={1.75}
                        className={cn(
                          "size-3.5 transition-transform",
                          !expanded && "-rotate-90",
                        )}
                      />
                    </button>
                    <Dot color={colors[g.family]} filled={activeHere > 0} />
                    <button
                      type="button"
                      onClick={() => {
                        const allHere = activeHere === g.rows.length;
                        for (const v of g.rows)
                          if (allHere || disabled.includes(v.label))
                            toggleVariant(v.label);
                      }}
                      className={cn(
                        "min-w-0 flex-1 truncate text-left text-ui-12p5",
                        activeHere > 0
                          ? "text-foreground"
                          : "text-muted-foreground",
                      )}
                      title={`Turn ${activeHere === g.rows.length ? "off" : "on"} every ${g.name} row`}
                    >
                      {g.name}
                    </button>
                    <span className="shrink-0 text-ui-11 tabular-nums text-muted-foreground">
                      {activeHere} of {g.rows.length}
                    </span>
                  </div>
                  {expanded && <ul className="flex flex-col pl-5">{rows}</ul>}
                </li>
              );
            })}
          </ul>
        </Field>

        <Field
          label="Prompt"
          hint={`Each measured run sends one of these. Rotating them keeps ngram drafting honest. ${prompts.find((p) => p.id === config.promptSet)?.hint ?? ""}`}
        >
          <Select
            value={config.promptSet}
            onValueChange={(promptSet) => setConfig({ promptSet })}
          >
            <SelectTrigger className={SETUP_SELECT}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {prompts.map((p) => (
                <SelectItem key={p.id} value={p.id}>
                  {p.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {config.promptSet === CUSTOM_PROMPT_ID ? (
            <PromptListEditor
              value={config.customPrompt}
              onChange={(customPrompt) => setConfig({ customPrompt })}
            />
          ) : null}
        </Field>

        <Field
          label="Runs"
          hint="Generations per row. Warm-ups run first and are left out of the numbers."
          aside={
            <span className="text-ui-11 tabular-nums text-muted-foreground">
              {on * perRow} total
            </span>
          }
        >
          {/* Two per row: number fields reserve room for the stepper, too much for three in this column. */}
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ["Measured", "repetitions", 1, 50, 1],
                ["Warm-up", "warmup", 0, 10, 1],
                ["Max tokens", "maxTokens", 16, 8192, 16],
              ] as const
            ).map(([label, key, min, max, step]) => (
              <label
                key={key}
                className={cn(
                  "flex flex-col gap-1",
                  key === "maxTokens" && "col-span-2",
                )}
              >
                <span className="text-ui-11 text-muted-foreground">
                  {label}
                </span>
                <CountInput
                  value={config[key]}
                  min={min}
                  max={max}
                  step={step}
                  onCommit={(n) => setConfig({ [key]: n })}
                />
              </label>
            ))}
          </div>
          <label className="flex items-center gap-2.5 text-ui-12p5 text-foreground">
            <Checkbox
              checked={config.rotatePrompts}
              onCheckedChange={(v) => setConfig({ rotatePrompts: v === true })}
            />
            Rotate prompts
          </label>
          <label className="flex items-center gap-2.5 text-ui-12p5 text-foreground">
            <Checkbox
              checked={config.restoreAfter}
              onCheckedChange={(v) => setConfig({ restoreAfter: v === true })}
            />
            Restore chat's settings after
          </label>
        </Field>
    </fieldset>
  );
}
