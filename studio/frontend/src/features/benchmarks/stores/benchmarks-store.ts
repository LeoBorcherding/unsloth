// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The runner lives here, not in the page, so a sweep keeps going while the user is in chat.

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { AUTH_SESSION_ENDING_EVENT } from "@/features/auth";
import { toast } from "@/lib/toast";
import { applyVariantToChat } from "../api/apply-to-chat";
import { BenchSetupError, runBenchmark } from "../api/bench-runner";
import {
  type BenchRunSummary,
  BenchLeaseHeldError,
  deleteBenchRun,
  getBenchRun,
  listBenchRuns,
  releaseBenchLease,
  saveBenchRun,
  takeBenchLease,
} from "../api/bench-runs-api";
import {
  type BenchConfig,
  type BenchLora,
  type BenchRun,
  type DownloadedQuant,
  type SweepKind,
  type Variant,
  aggregate,
  type ModelShape,
  SWEEP_KINDS,
  combineRows,
  defaultBaseline,
  loraRowKey,
  loraVariants,
  quantVariants,
  sameQuant,
  sweepVariants,
  tooManyRows,
  simplestTied,
} from "../lib/bench-math";

export type BenchKind = "sweep" | "tune";

export function presetConfig(
  sweep: SweepKind,
  maxContext?: number | null,
  shape?: ModelShape | null,
): Pick<BenchConfig, "sweep" | "variants" | "baseline"> {
  const variants = sweepVariants(sweep, maxContext, shape);
  return { sweep, variants, baseline: defaultBaseline(variants) };
}

/** A sweep just picked: its rows all on, its own baseline. */
function chosen(state: RowState, sweep: SweepKind, sweepRows: Variant[]): Partial<RowState> {
  return rebuilt(
    // No row has this name, so the star goes to the default.
    { ...state, disabled: [], config: { ...state.config, sweep, baseline: "" } },
    { sweepRows, disabled: [] },
  );
}

export const DEFAULT_CONFIG: BenchConfig = {
  ...presetConfig("spec"),
  promptSet: "session",
  customPrompt: "",
  rotatePrompts: true,
  maxTokens: 256,
  warmup: 1,
  repetitions: 3,
  temperature: 0.7,
  seed: 3407,
  restoreAfter: true,
};

interface LiveRun {
  run: BenchRun;
  progress: string;
}

/** What the rows are combined from. Another list of rows joins in `rowLists`. */
interface RowSources {
  /** The sweep's own rows, before they are combined with the ticked quants. */
  sweepRows: Variant[];
  /** The downloaded quants, and the model they were listed for. */
  quants: DownloadedQuant[];
  quantsOf: string | null;
  /** The quants to compare; empty runs the one in use. */
  tickedQuants: string[];
  /** The quant chat has loaded, or the one picked in the header. */
  currentQuant: string | null;
  /** The adapters to compare. With none, and no row without any, every row runs what chat has loaded. */
  loras: BenchLora[];
  /** Whether a row runs without any adapter. */
  noAdapter: boolean;
  /** Whether the adapters also run together. */
  stackLoras: boolean;
}

type LoraPicks = Pick<RowSources, "loras" | "noAdapter" | "stackLoras">;
export const CHAT_LORAS: LoraPicks = { loras: [], noAdapter: false, stackLoras: true };

/** The ticked quants as rows. None when only the one in use is ticked, so its rows name no quant. */
export function quantRows(s: RowSources): Variant[] {
  const rows = quantVariants(s.quants).filter((v) =>
    s.tickedQuants.some((q) => sameQuant(q, v.load.gguf_variant)),
  );
  return rows.length === 1 && sameQuant(rows[0].load.gguf_variant, s.currentQuant) ? [] : rows;
}

/** The choices of adapters as rows. None while every row runs the ones chat has loaded. */
export function loraRows(s: LoraPicks): Variant[] {
  return loraVariants(s.loras, { none: s.noAdapter, stacks: s.stackLoras });
}

/** The lists whose combinations are the run's rows, slowest to change first. */
function rowLists(s: RowSources, sweep: SweepKind): Variant[][] {
  // Auto-tune looks for the best setting of one model.
  return sweep === "tune" ? [s.sweepRows] : [quantRows(s), loraRows(s), s.sweepRows];
}

type RowState = RowSources & { config: BenchConfig; disabled: string[] };

/** Rebuilds the rows after a change, keeping the ticks and the star of rows that are still there. */
function rebuilt(state: RowState, change: Partial<RowState>): Partial<RowState> {
  const next = { ...state, ...change };
  const variants = combineRows(rowLists(next, next.config.sweep));
  const labels = new Set(variants.map((v) => v.label));
  const { baseline } = next.config;
  const inUse = variants.filter((v) => sameQuant(v.load.gguf_variant, next.currentQuant));
  return {
    ...change,
    config: {
      ...next.config,
      variants,
      baseline:
        baseline === null || labels.has(baseline)
          ? baseline
          : defaultBaseline(inUse.length ? inUse : variants),
    },
    disabled: next.disabled.filter((label) => labels.has(label)),
  };
}

/** `rebuilt` for new adapters or scales: a scale is in the row's name, so rows are matched by what they run. */
function withLoras(state: RowState, picks: LoraPicks): Partial<RowState> {
  const before = new Map(state.config.variants.map((v) => [v.label, loraRowKey(v)]));
  const next = rebuilt(state, picks);
  const { config = state.config } = next;
  const off = new Set(state.disabled.map((label) => before.get(label)));
  const starred = state.config.baseline === null ? undefined : before.get(state.config.baseline);
  const kept = config.variants.find((v) => loraRowKey(v) === starred);
  return {
    ...next,
    config: { ...config, baseline: kept?.label ?? config.baseline },
    disabled: config.variants.filter((v) => off.has(loraRowKey(v))).map((v) => v.label),
  };
}

interface BenchmarksState extends RowSources {
  config: BenchConfig;
  disabled: string[];
  runs: BenchRunSummary[];
  runsLoaded: boolean;
  loaded: Record<string, BenchRun>;
  selectedRunId: string | null;
  live: LiveRun | null;
  error: string | null;
  /** The run whose winner is being handed to chat, while the reload is in flight. */
  applying: string | null;
  setConfig: (patch: Partial<BenchConfig>) => void;
  chooseKind: (kind: BenchKind) => void;
  choosePreset: (
    sweep: SweepKind,
    maxContext?: number | null,
    shape?: ModelShape | null,
  ) => void;
  setQuants: (model: string, quants: DownloadedQuant[], current: string | null) => void;
  /** Tells the rows which model they are for. Another one drops the last one's picks before its quants are read. */
  followModel: (model: string, current: string | null) => void;
  /** Adds or removes a quant. The second one switches the sweep to None, so only the quants differ. */
  toggleQuant: (quant: string) => void;
  /** Changes the adapters. Going from one choice to several switches the sweep to None, as with quants. */
  pickLoras: (picks: Partial<LoraPicks>) => void;
  applyToChat: (run: BenchRun) => Promise<void>;
  toggleVariant: (label: string) => void;
  refreshRuns: () => Promise<void>;
  selectRun: (id: string | null) => Promise<void>;
  deleteRun: (id: string) => Promise<void>;
  start: () => Promise<void>;
  cancel: () => void;
}

let controller: AbortController | null = null;
// Set before the lease round trip, so a second Run click in it doesn't race for its own lease.
let starting = false;

/** Saves collapse to one in flight plus one pending, so a fast sweep never queues a save per token. */
function makeSaver(): {
  save: (run: BenchRun) => void;
  drain: () => Promise<void>;
} {
  let inFlight: Promise<void> | null = null;
  let pending: BenchRun | null = null;
  const flush = async (): Promise<void> => {
    while (pending) {
      const next = pending;
      pending = null;
      try {
        await saveBenchRun(next);
      } catch {
        // The final save reports; a missed mid-run save is caught by the next one.
      }
    }
  };
  const save = (run: BenchRun): void => {
    pending = run;
    if (!inFlight) inFlight = flush().finally(() => (inFlight = null));
  };
  return { save, drain: () => inFlight ?? Promise.resolve() };
}

export const useBenchmarksStore = create<BenchmarksState>()(
  persist(
    (set, get) => ({
      config: DEFAULT_CONFIG,
      disabled: [],
      sweepRows: DEFAULT_CONFIG.variants,
      quants: [],
      quantsOf: null,
      tickedQuants: [],
      currentQuant: null,
      ...CHAT_LORAS,
      runs: [],
      runsLoaded: false,
      loaded: {},
      selectedRunId: null,
      live: null,
      error: null,
      applying: null,
      setConfig: (patch) => set((s) => ({ config: { ...s.config, ...patch } })),
      chooseKind: (kind) => {
        const { config, choosePreset } = get();
        if (kind === "tune" && config.sweep !== "tune") choosePreset("tune");
        if (kind === "sweep" && config.sweep === "tune") choosePreset("spec");
      },
      choosePreset: (sweep, maxContext, shape) =>
        set((s) => chosen(s, sweep, sweepVariants(sweep, maxContext, shape))),
      setQuants: (model, quants, current) =>
        set((s) =>
          rebuilt(s, {
            quants,
            quantsOf: model,
            currentQuant: current,
            // Another model has its own adapters.
            ...(s.quantsOf !== null && s.quantsOf !== model ? CHAT_LORAS : {}),
            tickedQuants:
              s.quantsOf === model
                ? s.tickedQuants.filter((q) => quants.some((x) => sameQuant(x.quant, q)))
                : [],
          }),
        ),
      followModel: (model, current) => {
        const { quantsOf, quants, setQuants } = get();
        setQuants(model, quantsOf === model ? quants : [], current);
      },
      toggleQuant: (quant) =>
        set((s) => {
          const listed = (q: string) => s.quants.some((x) => sameQuant(x.quant, q));
          const before = (
            s.tickedQuants.length ? s.tickedQuants : s.currentQuant ? [s.currentQuant] : []
          ).filter(listed);
          const after = before.some((q) => sameQuant(q, quant))
            ? before.filter((q) => !sameQuant(q, quant))
            : [...before, quant];
          if (after.length === 0) return s;
          // Back to the one in use: follow it again when chat loads another.
          if (after.length === 1 && sameQuant(after[0], s.currentQuant)) return rebuilt(s, { tickedQuants: [] });
          const ticked = { ...s, tickedQuants: after };
          return after.length > 1 && before.length < 2
            ? { tickedQuants: after, ...chosen(ticked, "none", sweepVariants("none")) }
            : rebuilt(s, { tickedQuants: after });
        }),
      pickLoras: (change) =>
        set((s) => {
          const picks: LoraPicks = {
            loras: change.loras ?? s.loras,
            noAdapter: change.noAdapter ?? s.noAdapter,
            stackLoras: change.stackLoras ?? s.stackLoras,
          };
          return loraRows(picks).length > 1 && loraRows(s).length < 2
            ? { ...picks, ...chosen({ ...s, ...picks }, "none", sweepVariants("none")) }
            : withLoras(s, picks);
        }),
      applyToChat: async (run) => {
        // A row that errored mid-run keeps a partial sample in aggregate, so only "done" rows count.
        const done = new Set(
          run.outcomes.filter((o) => o.state === "done").map((o) => o.label),
        );
        const verdict = simplestTied(
          aggregate(run.results, run.config.variants, null).filter((r) =>
            done.has(r.label),
          ),
          run.config.variants,
        );
        const variant =
          verdict &&
          run.config.variants.find((v) => v.label === verdict.pick.label);
        if (!variant) return;
        set({ applying: run.id, error: null });
        try {
          await applyVariantToChat(variant, run.model, run.ggufVariant);
        } catch (err) {
          set({
            error: `Could not apply to chat: ${err instanceof Error ? err.message : String(err)}`,
          });
        } finally {
          set({ applying: null });
        }
      },
      toggleVariant: (label) =>
        set((s) => ({
          disabled: s.disabled.includes(label)
            ? s.disabled.filter((x) => x !== label)
            : [...s.disabled, label],
        })),
      refreshRuns: async () => {
        try {
          const runs = await listBenchRuns();
          set({ runs, runsLoaded: true });
        } catch (err) {
          set({
            runsLoaded: true,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      },
      selectRun: async (id) => {
        set({ selectedRunId: id });
        if (!id || get().loaded[id]) return;
        try {
          const run = await getBenchRun(id);
          set((s) => ({ loaded: { ...s.loaded, [id]: run } }));
        } catch (err) {
          set({ error: err instanceof Error ? err.message : String(err) });
        }
      },
      deleteRun: async (id) => {
        set((s) => {
          const loaded = { ...s.loaded };
          delete loaded[id];
          return {
            runs: s.runs.filter((r) => r.id !== id),
            loaded,
            selectedRunId: s.selectedRunId === id ? null : s.selectedRunId,
          };
        });
        try {
          await deleteBenchRun(id);
        } catch (err) {
          set({ error: err instanceof Error ? err.message : String(err) });
        }
      },
      start: async () => {
        if (get().live || starting) return;
        const { config, disabled } = get();
        const variants: Variant[] = config.variants.filter(
          (v) => !disabled.includes(v.label),
        );
        if (variants.length === 0) {
          set({ error: "Switch on at least one setting to run." });
          return;
        }
        const tooMany = tooManyRows(variants.length);
        if (tooMany) {
          set({ error: tooMany });
          return;
        }
        const holder = `sweep-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
        starting = true;
        try {
          await takeBenchLease(holder);
        } catch (err) {
          set({ error: err instanceof Error ? err.message : String(err) });
          return;
        } finally {
          starting = false;
        }
        // Another runner's lease stops this run, checked so a late renewal can't stop the next one.
        let leaseLost: string | null = null;
        const runController = new AbortController();
        const renewals = new Set<Promise<unknown>>();
        const renew = window.setInterval(() => {
          const renewal: Promise<unknown> = takeBenchLease(holder, true)
            .catch((err) => {
              if (!(err instanceof BenchLeaseHeldError) || leaseLost) return;
              if (controller !== runController) return;
              leaseLost = `This run stopped: ${err.message}`;
              runController.abort();
            })
            .finally(() => renewals.delete(renewal));
          renewals.add(renewal);
        }, 15_000);
        // Or a reloaded page could not load a model or run again until the lease expired.
        const onPageHide = () => void releaseBenchLease(holder);
        window.addEventListener("pagehide", onPageHide);
        // Signed out, the restore would be refused and chat left on a row's settings.
        const onSignOut = (event: Event) => {
          event.preventDefault();
          get().cancel();
          toast.info("Stopping the benchmark and restoring your settings. Log out again once it finishes.");
        };
        window.addEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);
        const effective: BenchConfig = {
          ...config,
          variants,
          baseline:
            config.baseline && variants.some((v) => v.label === config.baseline)
              ? config.baseline
              : null,
        };
        controller = runController;
        const placeholder: BenchRun = {
          id: "pending",
          createdAt: Date.now(),
          finishedAt: null,
          model: "",
          ggufVariant: null,
          kv: null,
          context: null,
          config: effective,
          meta: {},
          outcomes: variants.map((v) => ({ label: v.label, state: "queued" })),
          results: [],
        };
        set({
          live: { run: placeholder, progress: "Reading the loaded model" },
          error: null,
        });
        const save = makeSaver();
        const patchLive = (
          fn: (run: BenchRun) => BenchRun,
          progress?: string,
        ) =>
          set((s) => {
            if (!s.live) return s;
            const run = fn(s.live.run);
            if (run.id !== "pending" && run.results.length) save.save(run);
            return { live: { run, progress: progress ?? s.live.progress } };
          });
        try {
          const measured = await runBenchmark(
            effective,
            {
              // Copied: the runner keeps pushing into its own array and also emits onResult.
              onCloseHandled: () => {
                // Moved after the runner's own listener, so a closing tab sends the restore first.
                window.removeEventListener("pagehide", onPageHide);
                window.addEventListener("pagehide", onPageHide);
              },
              onStart: (run) => patchLive(() => ({ ...run, results: [...run.results] })),
              onOutcome: (o) =>
                patchLive((r) => ({
                  ...r,
                  outcomes: r.outcomes.map((x) =>
                    x.label === o.label ? o : x,
                  ),
                })),
              onResult: (res) =>
                patchLive((r) => ({ ...r, results: [...r.results, res] })),
              onProgress: (text) => patchLive((r) => r, text),
              onRestoreError: (message) =>
                set({
                  error: `The run finished but your chat model could not be restored: ${message}`,
                }),
              ownsServer: () => leaseLost === null,
              leaseHolder: holder,
            },
            runController.signal,
          );
          const outside = leaseLost
            ? 0
            : await takeBenchLease(holder, true).catch(() => 0);
          const run: BenchRun = outside
            ? { ...measured, meta: { ...measured.meta, outsideRequests: outside } }
            : measured;
          // Failure and skip reasons are worth keeping in History; a bare cancel is not.
          const worthSaving =
            run.results.length > 0 ||
            run.outcomes.some(
              (o) => o.state === "error" || o.state === "skipped",
            );
          if (worthSaving) {
            let saved = run;
            try {
              // Queued saves first: every PUT replaces all rows, so a late partial must not land after this.
              await save.drain();
              saved = await saveBenchRun(run);
            } catch (err) {
              set({
                error: `The run finished but could not be saved: ${err instanceof Error ? err.message : String(err)}`,
              });
            }
            set((s) => ({
              live: null,
              loaded: { ...s.loaded, [saved.id]: saved },
              selectedRunId: saved.id,
            }));
            await get().refreshRuns();
          } else {
            set({ live: null });
          }
        } catch (err) {
          set({
            live: null,
            error:
              err instanceof BenchSetupError || err instanceof Error
                ? err.message
                : String(err),
          });
        } finally {
          controller = null;
          window.clearInterval(renew);
          window.removeEventListener("pagehide", onPageHide);
          window.removeEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);
          if (leaseLost) set({ error: leaseLost });
          // A renewal still on its way would take the lease again after the release.
          void Promise.all(renewals).then(() => releaseBenchLease(holder));
        }
      },
      cancel: () => {
        controller?.abort();
        set((s) =>
          s.live
            ? {
                live: {
                  ...s.live,
                  progress: "Stopping after the current step",
                },
              }
            : s,
        );
      },
    }),
    {
      name: "unsloth_benchmarks",
      version: 2,
      partialize: (s) => ({
        config: s.config,
        disabled: s.disabled,
        sweepRows: s.sweepRows,
        quants: s.quants,
        quantsOf: s.quantsOf,
        tickedQuants: s.tickedQuants,
        currentQuant: s.currentQuant,
        loras: s.loras,
        noAdapter: s.noAdapter,
        stackLoras: s.stackLoras,
      }),
      merge: (persisted, current) => {
        const saved = (persisted ?? {}) as Partial<BenchmarksState>;
        const config = { ...DEFAULT_CONFIG, ...(saved.config ?? {}) };
        // A sweep this build doesn't have has no rows to show.
        if (config.sweep !== "tune" && !SWEEP_KINDS.includes(config.sweep))
          return { ...current, config: { ...config, ...presetConfig("spec") } };
        return {
          ...current,
          config,
          disabled: Array.isArray(saved.disabled) ? saved.disabled : [],
          // Saved before rows were combined, the config's rows are the sweep's own.
          sweepRows: saved.sweepRows ?? config.variants,
          quants: saved.quants ?? [],
          quantsOf: saved.quantsOf ?? null,
          tickedQuants: saved.tickedQuants ?? [],
          currentQuant: saved.currentQuant ?? null,
          loras: saved.loras ?? [],
          noAdapter: saved.noAdapter ?? false,
          stackLoras: saved.stackLoras ?? true,
        };
      },
    },
  ),
);
