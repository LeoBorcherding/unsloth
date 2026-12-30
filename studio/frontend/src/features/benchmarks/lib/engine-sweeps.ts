// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Sweeps on engines other than llama.cpp. The server says which load settings the engine takes
// (GET /api/benchmarks/sweeps); this file only knows how to name them.

import {
  type BenchConfig,
  FIELD_TITLE,
  type ServedStatus,
  SWEEP_BLURB,
  SWEEP_KINDS,
  SWEEP_TITLE,
  type SweepKind,
  type Variant,
  type VariantLoad,
  contextSteps,
  fmtTokens,
  servedMismatch,
  sweepVariants,
} from "./bench-math.ts";

type Value = string | number | boolean | null;

export interface EngineOffer {
  /** Null on llama.cpp. */
  engine: string | null;
  name: string | null;
  sweeps: { field: string; values: Value[] | null }[];
  /** False when the engine can't read this model's weights. Only sent for a model it hasn't loaded. */
  readable?: boolean;
  /** The context window in the model's own config, when that is on disk. */
  context?: number | null;
}

interface FieldInfo {
  kind: SweepKind;
  blurb: string;
  label: (v: Value) => string;
}

const PRECISION: Record<string, string> = {
  auto: "As stored",
  bf16: "BF16",
  fp16: "FP16",
  fp8: "FP8",
  int8: "INT8",
  int4: "4-bit",
};
const MODE: Record<string, string> = {
  auto: "Auto (default)",
  ngram: "Ngram",
  mtp: "MTP",
  dflash: "DFlash",
  dspark: "DSpark",
};
const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const plural = (v: Value, noun: string) => `${v} ${noun}${v === 1 ? "" : "s"}`;

const FIELDS: Record<string, FieldInfo> = {
  engine_precision: {
    kind: "precision",
    blurb:
      "The weights as stored against each precision this engine can convert them to at load. Lower precision saves memory and can change answers.",
    label: (v) => `Weights · ${PRECISION[String(v)] ?? v}`,
  },
  load_in_4bit: {
    kind: "precision",
    blurb: "4-bit weights against full precision. 4-bit saves memory and can change answers.",
    label: (v) => `Weights · ${v ? "4-bit" : "Full precision"}`,
  },
  engine_kv_cache_dtype: {
    kind: "kv",
    blurb: "The KV cache at the model's own precision against FP8, which holds twice the context.",
    label: (v) => `KV cache · ${v === "auto" ? "Model default" : String(v).toUpperCase()}`,
  },
  mlx_kv_quant: {
    kind: "kv",
    blurb: "An unquantized KV cache against smaller ones. Smaller caches fit more context but can cost speed.",
    label: (v) =>
      `KV cache · ${v === "auto" ? "Unquantized" : String(v).startsWith("tq-") ? `TurboQuant ${String(v).slice(3)}-bit` : `${v}-bit`}`,
  },
  engine_gpu_memory_utilization: {
    kind: "memory",
    blurb:
      "How much of the GPU the engine may claim. Shows how low it can go before speed or the load suffers. Unsloth's own fit is the ceiling, so a larger share changes nothing.",
    label: (v) => `GPU memory limit · ${v === null ? "Auto" : `${Math.round(Number(v) * 100)}%`}`,
  },
  engine_mtp: {
    kind: "drafter",
    blurb: "The engine's draft layer off against on.",
    label: (v) => `Draft layer ${v}`,
  },
  engine_parallel_requests: {
    kind: "parallel",
    blurb:
      "1, 2 and 4 requests at once: total throughput across all of them, plus each one's own speed.",
    label: (v) => plural(v, "parallel request"),
  },
  n_parallel: {
    kind: "parallel",
    blurb: SWEEP_BLURB.parallel,
    label: (v) => plural(v, "parallel slot"),
  },
  npu_power_mode: {
    kind: "power",
    blurb: "Every NPU power mode, from the one that saves most power to the fastest.",
    label: (v) => `Power · ${v === "powersaver" ? "Power saver" : capital(String(v))}`,
  },
  speculative_type: {
    kind: "spec",
    blurb:
      "Speculation off against each drafter. Modes this model can't run are skipped with the reason.",
    label: (v) => (v === "off" ? "Speculation off" : (MODE[String(v)] ?? String(v))),
  },
  max_seq_length: {
    kind: "context",
    blurb: SWEEP_BLURB.context,
    label: (v) => `Context ${fmtTokens(Number(v))}`,
  },
};

/** The value alone, for a list whose heading already names the setting. */
export function shortValue(label: string): string {
  const at = label.indexOf(" · ");
  return at < 0 ? label : label.slice(at + 3);
}

/** A setting's value as Run Settings would word it, not as the server reports it. */
export function settingText(field: string, value: string | number | boolean): string {
  if (field === "speculative_type") return value === "auto" ? "Auto" : (MODE[String(value)] ?? capital(String(value)));
  const label = FIELDS[field]?.label(value) ?? "";
  return label.includes(" · ") ? shortValue(label) : capital(String(value));
}

/** Settings no llama.cpp row uses. */
const ENGINE_ONLY = [
  "engine_precision",
  "load_in_4bit",
  "engine_kv_cache_dtype",
  "mlx_kv_quant",
  "engine_gpu_memory_utilization",
  "engine_mtp",
  "engine_parallel_requests",
  "npu_power_mode",
] as const;

/** A setting this page has no name for yet is left out; the plain run still works. */
function known(offer: EngineOffer) {
  return offer.sweeps.flatMap((s) => (FIELDS[s.field] ? [{ ...s, info: FIELDS[s.field] }] : []));
}

export function offeredKinds(offer: EngineOffer | null): SweepKind[] {
  return ["loaded", ...(offer ? known(offer).map((s) => s.info.kind) : [])];
}

export function engineBlurb(kind: SweepKind, offer: EngineOffer | null): string {
  const found = offer && known(offer).find((s) => s.info.kind === kind);
  return found ? found.info.blurb : SWEEP_BLURB[kind];
}

export function engineTitle(kind: SweepKind, offer: EngineOffer | null): string {
  const found = offer && known(offer).find((s) => s.info.kind === kind);
  return (found && FIELD_TITLE[found.field as keyof VariantLoad]) || SWEEP_TITLE[kind];
}

export function engineVariants(
  kind: SweepKind,
  offer: EngineOffer,
  maxContext?: number | null,
): Variant[] {
  const found = known(offer).find((s) => s.info.kind === kind);
  if (!found) return sweepVariants("loaded");
  const values = found.values ?? contextSteps(maxContext);
  return values.map((v) => ({
    label: found.info.label(v),
    load: { [found.field]: v } as VariantLoad,
  }));
}

/** Whether the chosen rows are ones the loaded model's engine takes. Null offer: llama.cpp. */
export function sweepFits(
  config: Pick<BenchConfig, "sweep" | "variants">,
  offer: EngineOffer | null,
): boolean {
  if (config.sweep === "loaded") return true;
  if (!offer) {
    if (config.sweep !== "tune" && !SWEEP_KINDS.includes(config.sweep)) return false;
    return !config.variants.some((v) => ENGINE_ONLY.some((f) => v.load[f] !== undefined));
  }
  const field = known(offer).find((s) => s.info.kind === config.sweep);
  if (!field) return false;
  const values = field.values;
  return config.variants.every((v) => {
    const own = Object.entries(v.load);
    return (
      own.length === 1 &&
      own[0][0] === field.field &&
      (values === null || values.includes(own[0][1] as Value))
    );
  });
}

/** What a status echoes back for a setting, so a row the server ran differently is not charted. */
const ECHOED: Record<string, string> = {
  engine_precision: "weights",
  engine_kv_cache_dtype: "a KV cache of",
  engine_mtp: "the draft layer",
  engine_parallel_requests: "parallel requests",
  engine_gpu_memory_utilization: "a GPU memory limit of",
  npu_power_mode: "power mode",
};

/** Why an engine's load can't stand under this row's label, or be compared with the first row. */
export function engineMismatch(
  variant: Variant,
  st: ServedStatus & Record<string, unknown>,
  first: Record<string, unknown> | null,
): string | null {
  const load = variant.load as Record<string, unknown>;
  for (const [field, what] of Object.entries(ECHOED)) {
    if (load[field] === undefined || st[field] === undefined) continue;
    // FastFlowLM's default mode is reported as null.
    const want = field === "npu_power_mode" && load[field] === "default" ? null : load[field];
    if (st[field] !== want)
      return `The server ran ${what} ${st[field] ?? "default"} instead of ${load[field] ?? "auto"}`;
  }
  const kv = load.mlx_kv_quant;
  const ranKv = st.mlx_kv_quant ?? "auto";
  if (kv !== undefined && ranKv !== kv) {
    if (typeof st.mlx_kv_quant_reason === "string" && st.mlx_kv_quant_reason)
      return st.mlx_kv_quant_reason;
    return ranKv === "auto"
      ? "MLX kept this model's KV cache unquantized"
      : `The server ran a KV cache of ${ranKv} instead of ${kv}`;
  }
  const spec = load.speculative_type;
  if (typeof spec === "string" && !["off", "auto", "ngram"].includes(spec) && !st.spec_drafter_kind)
    return servedMismatch(variant, st) ?? "No drafter for this mode was attached";
  const own = servedMismatch(variant, st);
  if (own || !first) return own;
  const held = (field: string, what: string) =>
    load[field] === undefined && st[field] != null && first[field] != null && st[field] !== first[field]
      ? `The server ran ${what} ${st[field]} instead of the ${first[field]} the other rows ran`
      : null;
  return (
    (load.max_seq_length === undefined ? held("context_length", "context") : null) ??
    (load.speculative_type === undefined ? held("spec_drafter_kind", "drafter") : null)
  );
}

/** Requests a row sends at once. */
export function rowStreams(sweep: SweepKind, load: VariantLoad): number {
  return sweep === "parallel"
    ? Math.max(1, load.n_parallel ?? load.engine_parallel_requests ?? 1)
    : 1;
}

/** Whether the rows on the page are another engine's, because this one's list isn't in yet. */
export function rowsUnread(
  engine: string | null,
  config: Pick<BenchConfig, "sweep" | "variants">,
  offer: EngineOffer | null,
): boolean {
  return engine !== null && (!offer || !sweepFits(config, offer));
}

/** What holds Run until another engine (null on llama.cpp) has said what it takes for this model. */
export function offerHold(
  engine: string | null,
  offer: EngineOffer | null,
  failed: boolean,
): { pending: boolean; error: string | null } {
  if (!engine || offer) return { pending: false, error: null };
  return failed
    ? { pending: false, error: `Couldn't check this model on ${engine}. Try again, or pick another model.` }
    : { pending: true, error: null };
}
