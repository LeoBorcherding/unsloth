// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Benchmarks: a tab per engine this machine can run, each with its own sweeps and results; saved runs on History.

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  type InferenceStatusResponse,
  fetchGgufStagedMetadata,
} from "@/features/chat";
import { authFetch } from "@/features/auth";
import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import { gpuMemoryTotalsGb } from "@/hooks/gpu-vram";
import { useSystemInfo } from "@/hooks/use-system";
import { cn } from "@/lib/utils";
import { GpuIcon, RamMemoryIcon } from "@hugeicons/core-free-icons";
import {
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { adoptLoadedModel, getChatModelStatus, loadedModelKey } from "./api/chat-base";
import { HistoryGrid } from "./components/history-grid";
import { RunResults } from "./components/results-panel";
import { RunPreviewCard } from "./components/run-preview";
import {
  SetupPanel,
  StatPill,
  SweepsModelPicker,
} from "./components/setup-panel";
import { TuneVerdictCard } from "./components/tune-section";
import { useLocale } from "@/i18n";
import {
  type BenchEngine,
  LLAMA_CPP,
  engineIdOf,
  engineTabs,
  ranOn,
  sameFiles,
  takesGguf,
} from "./lib/bench-engine";
import { ago } from "./lib/ago";
import {
  type BenchRun,
  type ModelShape,
  sweepTitle,
  modelShort,
  residentContextTop,
} from "./lib/bench-math";
import { type EngineOffer, offerHold, sweepFits } from "./lib/engine-sweeps";
import { useBenchmarksStore } from "./stores/benchmarks-store";

function useLoadedModel(paused: boolean): InferenceStatusResponse | null {
  const [status, setStatus] = useState<InferenceStatusResponse | null>(null);
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController();
    const read = () =>
      getChatModelStatus(controller.signal)
        .then(async (next) => {
          await adoptLoadedModel(next);
          if (!controller.signal.aborted) setStatus(next);
        })
        .catch(() => undefined);
    void read();
    const timer = window.setInterval(read, 5000);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [paused]);
  return status;
}

/** Null until the server answers. */
function useBenchEngines(): BenchEngine[] | null {
  const [engines, setEngines] = useState<BenchEngine[] | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    let asked = 0;
    const read = () => {
      window.clearTimeout(timer);
      void authFetch("/api/benchmarks/engines", { signal: controller.signal })
        .then((res) => (res.ok ? res.json() : null))
        .then((found: { engines?: BenchEngine[]; checking?: boolean } | null) => {
          if (found?.engines) setEngines(found.engines);
          // A GPU probe is still deciding on an engine.
          if (found?.checking && ++asked < 24) timer = window.setTimeout(read, 5000);
        })
        .catch(() => undefined);
    };
    read();
    window.addEventListener("studio-engines-changed", read);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      window.removeEventListener("studio-engines-changed", read);
    };
  }, []);
  return engines;
}

/** The sweeps a tab's engine takes for a model; null while unknown and on llama.cpp. */
function useEngineOffer(key: string | null): {
  offer: EngineOffer | null;
  failed: boolean;
  retry: () => void;
} {
  const [found, setFound] = useState<{ key: string; offer: EngineOffer | null } | null>(null);
  const [asked, setAsked] = useState(0);
  const retry = useCallback(() => {
    setFound(null);
    setAsked((n) => n + 1);
  }, []);
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    const [engine, model] = JSON.parse(key) as [string, string | null];
    const query = new URLSearchParams({ engine, ...(model ? { model } : {}) });
    void authFetch(`/api/benchmarks/sweeps?${query}`, {
      signal: controller.signal,
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((offer: EngineOffer | null) => {
        setFound({ key, offer: offer?.sweeps ? offer : null });
      })
      .catch(() => {
        if (!controller.signal.aborted) setFound({ key, offer: null });
      });
    return () => controller.abort();
  }, [key, asked]);
  const answered = key && found?.key === key ? found : null;
  return { offer: answered?.offer ?? null, failed: answered?.offer === null, retry };
}

interface Backend {
  name: string | null;
  tag: string | null;
}

const BACKEND_NAME: Record<string, string> = {
  cuda: "CUDA",
  rocm: "ROCm",
  vulkan: "Vulkan",
  metal: "Metal",
  cpu: "CPU",
  sycl: "SYCL",
};

function useLlamaBackend(): Backend {
  const [b, setB] = useState<Backend>({ name: null, tag: null });
  useEffect(() => {
    void authFetch("/api/llama/backend")
      .then((res) => (res.ok ? res.json() : null))
      .then((llama: Record<string, unknown> | null) => {
        const name = typeof llama?.backend === "string" ? llama.backend : null;
        setB({
          name: name ? (BACKEND_NAME[name.toLowerCase()] ?? name) : null,
          tag:
            typeof llama?.installed_tag === "string"
              ? llama.installed_tag
              : null,
        });
      })
      .catch(() => undefined);
  }, []);
  return b;
}

const gb = (n: number) => (n >= 10 ? Math.round(n) : Math.round(n * 10) / 10);

/** GPUs, VRAM, RAM, CPU and llama.cpp backend. Polls while idle; a run holds the last
 * reading so the probe doesn't compete with what's being measured. */
function MachinePills({ polling }: { polling: boolean }): ReactElement {
  const sys = useSystemInfo({ pollMs: polling ? 5000 : 0 });
  const backend = useLlamaBackend();
  // llama.cpp's device list, which differs from torch's when it runs on Vulkan.
  const gpu = sys.inference_gpu?.available ? sys.inference_gpu : sys.gpu;
  const display = gpuMemoryDisplay(gpu);
  const devices = display.sharedOnly
    ? display.sharedDevices
    : display.usageDevices;
  const names = devices.map((d) => d.name ?? "GPU");
  const vramTotal = gpuMemoryTotalsGb(devices).total;
  const ramTotal = sys.memory.total_gb;
  const ramUsed = Math.max(0, ramTotal - sys.memory.available_gb);
  const threads = sys.cpu.logical_count;

  const gpuLabel =
    names.length === 0
      ? null
      : new Set(names).size === 1
        ? names.length > 1
          ? `${names.length}× ${names[0]}`
          : names[0]
        : `${names[0]} +${names.length - 1}`;
  const perDevice = devices
    .map(
      (d, i) =>
        `GPU ${d.index ?? i}: ${d.name ?? "GPU"}${
          d.memory_total_gb
            ? ` · ${d.vram_used_gb != null ? `${gb(d.vram_used_gb)} / ` : ""}${gb(d.memory_total_gb)} GB`
            : ""
        }`,
    )
    .join("\n");

  const machine = [
    perDevice,
    ramTotal > 0 ? `RAM: ${gb(ramUsed)} / ${gb(ramTotal)} GB` : "",
    threads > 0 ? `CPU: ${threads} threads` : "",
    backend.name
      ? `llama.cpp: ${backend.name}${backend.tag ? ` ${backend.tag}` : ""}`
      : "",
  ]
    .filter(Boolean)
    .join("\n");

  return (
    <div className="flex min-w-0 flex-wrap items-center justify-end gap-1.5 sm:flex-1">
      {gpuLabel ? (
        <StatPill
          icon={GpuIcon}
          value={gpuLabel}
          label={
            vramTotal > 0
              ? `${gb(vramTotal)} GB${display.sharedOnly ? " shared" : ""}`
              : undefined
          }
          title={machine}
        />
      ) : (
        ramTotal > 0 && (
          <StatPill
            icon={RamMemoryIcon}
            value={`${gb(ramTotal)} GB`}
            label="RAM"
            title={machine}
          />
        )
      )}
    </div>
  );
}

function ShownRunNote({
  run,
  latest,
  changed,
  onLatest,
}: {
  run: BenchRun;
  latest: boolean;
  changed: string | null;
  onLatest: (() => void) | null;
}): ReactElement {
  const locale = useLocale();
  return (
    <div className="flex min-h-7 flex-wrap items-center gap-x-2 gap-y-1 px-1 text-ui-12 text-muted-foreground duration-300 animate-in fade-in-0">
      <span
        className="size-1.5 shrink-0 rounded-full bg-muted-foreground/50"
        aria-hidden={true}
      />
      <span>
        {latest ? "Your last run" : "A saved run"},{" "}
        <span title={new Date(run.createdAt).toLocaleString()}>
          {ago(run.createdAt, locale)}
        </span>{" "}
        ·
      </span>
      <span className="min-w-0 truncate text-foreground/80" title={run.model}>
        {[
          `${modelShort(run.model)}${run.ggufVariant ? ` ${run.ggufVariant}` : ""}`,
          run.meta.gpu,
        ]
          .filter(Boolean)
          .join(" · ")}
      </span>
      {changed && (
        <span className="min-w-0 truncate text-muted-foreground/80">
          · Run to measure {changed}
        </span>
      )}
      {onLatest && (
        <button
          type="button"
          onClick={onLatest}
          className="ml-auto rounded-full px-2.5 py-0.5 transition-colors hover:bg-muted/60 hover:text-foreground"
        >
          Back to the latest
        </button>
      )}
    </div>
  );
}

const HISTORY = "history";

function BenchSubNav({
  value,
  engines,
  running,
  runCount,
}: {
  value: string;
  engines: readonly BenchEngine[];
  /** The engine a run is on: the others wait for it. */
  running: string | null;
  runCount: number;
}): ReactElement {
  const items: ReadonlyArray<{
    value: string;
    label: ReactNode;
    disabled: boolean;
  }> = [
    ...engines.map((e) => ({
      value: e.engine,
      label: e.name,
      disabled: running !== null && running !== e.engine,
    })),
    {
      value: HISTORY,
      label: (
        <>
          History
          {runCount > 0 && (
            <span className="ml-1.5 font-normal tabular-nums text-muted-foreground">
              {runCount}
            </span>
          )}
        </>
      ),
      disabled: false,
    },
  ];
  return (
    <TabsList
      unstyled={true}
      className="flex min-w-0 flex-wrap items-center justify-start gap-3 pb-px text-ui-13 tracking-nav sm:gap-6"
    >
      {items.map((item) => {
        const active = value === item.value;
        return (
          <TabsTrigger
            key={item.value}
            value={item.value}
            disabled={item.disabled}
            indicatorClassName="hidden"
            className={cn(
              "relative h-9 flex-none select-none rounded-none border-0 px-0 py-0 text-ui-13 transition-colors disabled:cursor-not-allowed disabled:opacity-40",
              "after:pointer-events-none after:absolute after:inset-x-0 after:bottom-0 after:h-[2px] after:rounded-full after:bg-foreground after:transition-opacity",
              active
                ? "font-semibold text-foreground after:opacity-100"
                : "text-muted-foreground hover:text-foreground after:opacity-0",
            )}
          >
            {item.label}
          </TabsTrigger>
        );
      })}
    </TabsList>
  );
}

/** Layer counts (offload sweep) and context window (context sweep): the loaded model's from
 * status, a picked one's from its GGUF header. */
function useModelShape(
  status: InferenceStatusResponse | null,
  model: string | null,
  variant: string | null,
): {
  shape: ModelShape | null;
  contextLength: number | null;
  pending: boolean;
  error: string | null;
  retry: () => void;
} {
  const [picked, setPicked] = useState<{
    key: string;
    shape: ModelShape;
    contextLength: number | null;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  const key = model ? `${model}\u0000${variant ?? ""}` : null;
  useEffect(() => {
    if (!model || !key) return;
    let cancelled = false;
    setError(null);
    void fetchGgufStagedMetadata({ model_path: model, gguf_variant: variant })
      .then((m) => {
        if (!cancelled)
          setPicked({
            key,
            shape: { layers: m.layerCount, moeLayers: m.moeLayerCount },
            contextLength: m.contextLength,
          });
      })
      // Recorded, or the rows stay pending and Run stays disabled with no reason shown.
      .catch((err) =>
        cancelled
          ? undefined
          : setError(err instanceof Error ? err.message : String(err)),
      );
    return () => {
      cancelled = true;
    };
  }, [model, variant, key, attempt]);
  if (key) {
    const p = picked?.key === key ? picked : null;
    return {
      shape: p?.shape ?? null,
      contextLength: p?.contextLength ?? null,
      // Run stays blocked while the header is missing; an error ends the wait and offers a retry.
      pending: !p && !error,
      error: p ? null : error,
      retry,
    };
  }
  if (!status?.active_model)
    return {
      shape: null,
      contextLength: null,
      pending: false,
      error: null,
      retry,
    };
  return {
    shape: {
      layers: status.n_layers ?? null,
      moeLayers: status.n_moe_layers ?? null,
    },
    contextLength: null,
    pending: false,
    error: null,
    retry,
  };
}

export function BenchmarksPage(): ReactElement {
  const live = useBenchmarksStore((s) => s.live);
  const runs = useBenchmarksStore((s) => s.runs);
  const runsLoaded = useBenchmarksStore((s) => s.runsLoaded);
  const loaded = useBenchmarksStore((s) => s.loaded);
  const selectedRunId = useBenchmarksStore((s) => s.selectedRunId);
  const refreshRuns = useBenchmarksStore((s) => s.refreshRuns);
  const selectRun = useBenchmarksStore((s) => s.selectRun);
  const start = useBenchmarksStore((s) => s.start);
  const cancel = useBenchmarksStore((s) => s.cancel);
  const error = useBenchmarksStore((s) => s.error);
  const status = useLoadedModel(Boolean(live));
  const config = useBenchmarksStore((s) => s.config);
  const choosePreset = useBenchmarksStore((s) => s.choosePreset);
  const setConfig = useBenchmarksStore((s) => s.setConfig);
  const chooseEngine = useBenchmarksStore((s) => s.chooseEngine);
  const followContext = useBenchmarksStore((s) => s.followContext);
  const available = useBenchEngines();
  const resident = status?.active_model ? engineIdOf(status) : null;
  const wanted = config.engine ?? (config.tuneModel ? LLAMA_CPP : resident);
  const engines = engineTabs(available, status, wanted);
  const engine = engines.find((e) => e.engine === wanted) ?? engines[0];
  // An engine removed since: the runner would still ask for it.
  const gone =
    available !== null && status !== null && Boolean(config.engine) && engine.engine !== config.engine;
  useEffect(() => {
    if (gone && !live) chooseEngine(engine.engine, false);
  }, [gone, live, chooseEngine, engine.engine]);
  const onEngine = resident === engine.engine;
  // It may have been removed since, so Run waits for the list.
  const unconfirmed = available === null && !onEngine && engine.engine !== LLAMA_CPP;
  const loadsFirst = Boolean(config.tuneModel) || !onEngine;
  const pickedGguf = takesGguf(engine.engine) ? (config.tuneModel ?? null) : null;
  const usable = resident !== null && sameFiles(resident, engine.engine);
  const {
    shape,
    contextLength: pickedContext,
    pending: pickedPending,
    error: shapeError,
    retry: retryShape,
  } = useModelShape(
    status,
    pickedGguf,
    config.tuneVariant ?? null,
  );
  // A picked model sweeps its own context window; while its header loads, fall back to chat's.
  const residentContext = usable ? residentContextTop(status) : null;
  const maxContext = config.tuneModel
    ? (pickedContext ?? (pickedGguf ? residentContext : null))
    : residentContext;
  // The offload rows are scaled to the model, so a new model or a late shape rebuilds them.
  const shapeKey = shape ? `${shape.layers}/${shape.moeLayers}` : "";
  const offloadSweep = config.sweep === "offload";
  useEffect(() => {
    if (offloadSweep && !live && shapeKey)
      choosePreset("offload", maxContext, shape);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the shape's value
  }, [offloadSweep, shapeKey]);
  const otherEngine = engine.engine === LLAMA_CPP ? null : engine.name;
  const offerModel = config.tuneModel
    ? loadedModelKey(config.tuneModel, config.tuneVariant)
    : usable && status?.active_model
      ? loadedModelKey(status.active_model, status.gguf_variant)
      : null;
  const { offer, failed: offerFailed, retry: retryOffer } = useEngineOffer(
    otherEngine ? JSON.stringify([engine.engine, offerModel, resident]) : null,
  );
  const unreadable = offer?.readable === false;
  const noModel =
    !unreadable && (config.tuneModel || usable)
      ? null
      : engine.engine === "npu"
        ? "Load an NPU model in chat to benchmark it here."
        : config.tuneModel
          ? `${engine.name} can't read this model's weights. Pick another above.`
          : resident
            ? `The model in chat doesn't run on ${engine.name}. Pick one above.`
            : "Pick one above.";
  const contextSweep = config.sweep === "context";
  // Undefined until it is known; a pick that isn't a GGUF never says its own.
  const contextWindow = maxContext || (config.tuneModel && !pickedGguf ? null : undefined);
  const running = Boolean(live);
  useEffect(() => {
    followContext(engine.engine, contextWindow, offer);
  }, [followContext, contextSweep, running, engine.engine, contextWindow, offer]);
  // Until the engine answers, its rows can't be judged; the runner checks them again anyway.
  const sweepOffered = otherEngine && !offer ? true : sweepFits(config, offer);
  useEffect(() => {
    if (!sweepOffered && !live) choosePreset("loaded");
  }, [sweepOffered, live, choosePreset]);
  const [history, setHistory] = useState(false);
  const resultsRef = useRef<HTMLDivElement | null>(null);
  // Switching tabs keeps the scroll, and below 72rem the chart sits above the preview, so bring it up.
  const showResults = useCallback(() => {
    setHistory(false);
    window.requestAnimationFrame(() =>
      resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
    );
  }, []);

  useEffect(() => {
    if (!runsLoaded) void refreshRuns();
  }, [runsLoaded, refreshRuns]);

  // Each engine's tab shows its own last run; one opened from History shows wherever it was opened.
  const latestId = runs.find((r) => ranOn(r, engine))?.id ?? null;
  const shownId = selectedRunId ?? latestId;
  useEffect(() => {
    if (shownId && !loaded[shownId]) void selectRun(shownId);
  }, [shownId, loaded, selectRun]);
  const shown = live ? live.run : shownId ? (loaded[shownId] ?? null) : null;
  const nextModel = modelShort(config.tuneModel ?? (usable ? status?.active_model : null) ?? "");
  const changed =
    !shown || live
      ? null
      : config.sweep !== shown.config.sweep
        ? `${sweepTitle(config)}${nextModel ? ` on ${nextModel}` : ""}`
        : nextModel && nextModel !== modelShort(shown.model)
          ? nextModel
          : null;

  // Offload and context rows follow the picked model's header, so Run waits for it.
  const rowsPending = pickedPending && (offloadSweep || contextSweep);
  // Without its context window the rows would be built on the resident model's (maxContext above).
  const pickedContextMissing =
    Boolean(pickedGguf) &&
    contextSweep &&
    !pickedPending &&
    !shapeError &&
    pickedContext === null;
  const rowsError =
    shapeError && (offloadSweep || contextSweep)
      ? shapeError
      : pickedContextMissing
        ? "Couldn't read this model's context window. Retry, or pick another model."
        : null;
  const hold = offerHold(loadsFirst ? otherEngine : null, offer, offerFailed);
  const preview = (
    <RunPreviewCard
      status={status}
      engineName={otherEngine}
      loadsFirst={loadsFirst}
      noModel={noModel}
      metadataPending={rowsPending || unconfirmed || hold.pending}
      metadataError={
        hold.error ??
        (rowsError && `The model's details could not be read, so the rows can't be built: ${rowsError}`)
      }
      onRetryMetadata={hold.error ? retryOffer : retryShape}
      onRun={() => {
        // Named, so the tab stays put if the page is reopened mid-run.
        setConfig({ engine: engine.engine });
        void start();
      }}
      onViewRun={showResults}
    />
  );

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <Tabs
        value={history ? HISTORY : engine.engine}
        onValueChange={(v) => {
          setHistory(v === HISTORY);
          const next = engines.find((e) => e.engine === v);
          if (next && next.engine !== engine.engine)
            chooseEngine(next.engine, sameFiles(engine.engine, next.engine));
        }}
        className="contents"
      >
        <div className="mx-auto flex w-full max-w-[calc(1180px*var(--ui-space-scale,1))] 3xl:max-w-[calc(1440px*var(--ui-space-scale,1))] 4xl:max-w-[calc(1760px*var(--ui-space-scale,1))] flex-col gap-7 page-top px-5 pb-20 max-sm:px-4 sm:px-9">
          <header className="font-heading flex flex-col gap-5">
            <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
              <div className="flex flex-col gap-0.5">
                <h1 className="page-title">
                  Benchmarks
                </h1>
                <p className="text-sm text-muted-foreground">
                  Find the fastest engine and settings for your model on this
                  machine
                </p>
              </div>
              <MachinePills polling={!live} />
            </div>
            <div className="flex min-w-0 flex-wrap items-center gap-3 border-b border-border/60">
              <BenchSubNav
                value={history ? HISTORY : engine.engine}
                engines={engines}
                running={live ? engine.engine : null}
                runCount={runs.length}
              />
              <div className="ml-auto min-w-0 max-w-full pb-1.5 sm:max-w-[60%]">
                <SweepsModelPicker
                  status={status}
                  engine={engine}
                  onEngine={onEngine}
                  locked={Boolean(live)}
                />
              </div>
            </div>
          </header>

          {error && (
            <p
              role="alert"
              className="rounded-xl bg-destructive/10 px-4 py-2.5 text-ui-12p5 text-destructive"
            >
              {error}
            </p>
          )}

          <TabsContent value={engine.engine} className="mt-0">
            {/* Setup, chart and run preview stay side by side; the side columns give up width
                before the preview would drop. Only a phone-width container stacks them. */}
            <div className="@container/bench">
              <div className="grid grid-cols-1 items-start gap-6 @3xl/bench:grid-cols-[clamp(calc(200px*var(--ui-space-scale,1)),20cqw,calc(264px*var(--ui-space-scale,1)))_minmax(0,1fr)_clamp(calc(200px*var(--ui-space-scale,1)),20cqw,calc(264px*var(--ui-space-scale,1)))]">
                <div className="flex min-w-0 flex-col gap-6 @3xl/bench:col-start-1 @3xl/bench:row-start-1 @3xl/bench:sticky @3xl/bench:top-6">
                  <SetupPanel
                    maxContext={maxContext}
                    shape={shape}
                    otherEngine={otherEngine}
                    offer={offer}
                    loadsFirst={loadsFirst}
                    locked={Boolean(live)}
                  />
                  <div className="@3xl/bench:hidden">{preview}</div>
                </div>
                <div className="hidden @3xl/bench:sticky @3xl/bench:top-6 @3xl/bench:col-start-3 @3xl/bench:row-start-1 @3xl/bench:block">
                  {preview}
                </div>
                <div
                  ref={resultsRef}
                  className="flex min-w-0 scroll-mt-6 flex-col gap-4 @3xl/bench:col-start-2 @3xl/bench:row-start-1"
                >
                  {shown ? (
                    <div
                      key={shown.id}
                      className="flex flex-col gap-4 duration-300 animate-in fade-in-0"
                    >
                      {!live && (
                        <ShownRunNote
                          run={shown}
                          latest={shown.id === latestId}
                          changed={changed}
                          onLatest={
                            latestId && shown.id !== latestId
                              ? () => void selectRun(latestId)
                              : null
                          }
                        />
                      )}
                      {shown.config.sweep === "tune" && (
                        <TuneVerdictCard run={shown} />
                      )}
                      <RunResults
                        key={shown.id}
                        run={shown}
                        live={Boolean(live)}
                        progress={live?.progress}
                        onStop={cancel}
                      />
                    </div>
                  ) : shownId ? (
                    <div className="corner-squircle flex items-center justify-center rounded-3xl bg-card px-6 py-16 text-ui-13 text-muted-foreground ring-1 ring-border/60">
                      Loading the run…
                    </div>
                  ) : (
                    <div className="corner-squircle flex flex-col items-center justify-center gap-1 rounded-3xl bg-card px-6 py-16 text-center ring-1 ring-border/60">
                      <span className="text-ui-13p5 font-medium text-foreground">
                        No {engine.name} runs yet
                      </span>
                      <span className="text-ui-12 text-muted-foreground">
                        Pick a sweep and press Run. The chart fills in here as
                        each setting finishes.
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </TabsContent>

          <TabsContent value={HISTORY} className="mt-0">
            <HistoryGrid
              onOpen={(id) => {
                const run = runs.find((r) => r.id === id);
                const own = run && engines.find((e) => ranOn(run, e));
                if (own && own.engine !== engine.engine && !live)
                  chooseEngine(own.engine, sameFiles(engine.engine, own.engine));
                void selectRun(id);
                showResults();
              }}
            />
          </TabsContent>
        </div>
      </Tabs>
    </div>
  );
}
