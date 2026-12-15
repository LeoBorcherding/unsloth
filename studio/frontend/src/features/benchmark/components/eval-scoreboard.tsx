// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { BENCH_CARD } from "@/features/benchmarks/components/bench-ui";
import { useTheme } from "@/features/settings";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
  useMemo,
  useState,
} from "react";
import {
  type BenchmarkRunSummary,
  listBenchmarkRuns,
} from "../api/benchmark-api";
import { modelLabels } from "../lib/model-labels";
import { scoreboardData } from "../lib/scoreboard";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

// The Benchmarks page's validated categorical order, minus its neutral. Never cycled: the
// seven most recently evaluated models are shown, older ones are left to the history list.
const MODEL_COLORS = {
  light: [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
  ],
  dark: [
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
    "#008300",
    "#9085e9",
  ],
};

const pct = (n: number) => `${(n * 100).toFixed(1)}%`;

// The quant ("repo:Q8_0") never truncates, so two quants of one model stay told apart.
function ModelLabel({ model }: { model: string }): ReactElement {
  const cut = model.lastIndexOf(":");
  const name = cut > 0 ? model.slice(0, cut) : model;
  const quant = cut > 0 ? model.slice(cut + 1) : null;
  return (
    <span className="flex min-w-0 justify-end gap-1 text-ui-12 text-foreground/85">
      <span className="truncate">{name}</span>
      {quant && <span className="shrink-0 text-muted-foreground">{quant}</span>}
    </span>
  );
}

function Tile({
  label,
  value,
  detail,
}: {
  label: string;
  value: ReactNode;
  detail?: ReactNode;
}): ReactElement {
  return (
    <div className={cn(BENCH_CARD, "flex min-w-0 flex-col gap-1.5 px-5 py-4")}>
      <span className="text-ui-11 font-medium tracking-nav text-muted-foreground">
        {label}
      </span>
      <span className="truncate font-heading text-ui-22 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground">
        {value}
      </span>
      {detail && (
        <span className="truncate text-ui-11 text-muted-foreground">
          {detail}
        </span>
      )}
    </div>
  );
}

export function EvalScoreboard(): ReactElement | null {
  const t = useT();
  const { resolved } = useTheme();
  const palette = MODEL_COLORS[resolved === "dark" ? "dark" : "light"];
  const running = useBenchmarkRuntimeStore(
    (s) => s.phase === "running" || s.phase === "starting",
  );
  const historyRevision = useBenchmarkRuntimeStore((s) => s.historyRevision);
  const [runs, setRuns] = useState<BenchmarkRunSummary[]>([]);

  useEffect(() => {
    let cancelled = false;
    void listBenchmarkRuns()
      .then((d) => {
        if (!cancelled) setRuns(d.runs);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [running, historyRevision]);

  const { groups, models, best, labels } = useMemo(() => {
    const data = scoreboardData(runs, palette.length);
    return { ...data, labels: modelLabels(data.models) };
  }, [runs, palette.length]);

  if (groups.length === 0) return null;
  const color = (model: string) => palette[models.indexOf(model)] ?? palette[0];

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Tile
          label={t("benchmark.scoreboard.bestScore")}
          value={best ? pct(best.score) : "—"}
          detail={best ? `${best.run.task} · ${labels[best.model]}` : undefined}
        />
        <Tile
          label={t("benchmark.scoreboard.benchmarks")}
          value={groups.length}
          detail={groups.map((g) => g.task).join(", ")}
        />
        <Tile
          label={t("benchmark.scoreboard.models")}
          value={models.length}
          detail={t("benchmark.scoreboard.latestRunOfEach")}
        />
      </div>

      <section className={cn(BENCH_CARD, "flex flex-col gap-5 p-4 sm:p-5")}>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          <span className="text-ui-13 font-medium text-foreground">
            {t("benchmark.scoreboard.scores")}
          </span>
          <span className="flex min-w-0 flex-wrap gap-x-3 gap-y-1 text-ui-11 text-muted-foreground">
            {models.map((m) => (
              <span key={m} className="flex min-w-0 items-center gap-1.5">
                <span
                  className="size-2 shrink-0 rounded-full"
                  style={{ background: color(m) }}
                  aria-hidden={true}
                />
                <span className="truncate">{labels[m]}</span>
              </span>
            ))}
          </span>
        </div>

        {groups.map(({ task, bars }) => (
          <div key={task} className="flex flex-col gap-1.5">
            <span className="text-ui-11 font-medium uppercase tracking-[0.05em] text-muted-foreground/70">
              {task}
            </span>
            {bars.map((b) => (
              <div
                key={b.model}
                className="grid grid-cols-[minmax(0,calc(180px*var(--ui-space-scale,1)))_minmax(0,1fr)_calc(64px*var(--ui-space-scale,1))] items-center gap-3"
                title={`${b.run.model}\n${t("benchmark.history.samples", {
                  count: b.run.n_samples,
                })}${
                  b.run.num_fewshot
                    ? ` · ${t("benchmark.history.shotCount", { count: b.run.num_fewshot })}`
                    : ""
                } · ${new Date(b.run.created_at).toLocaleString()}`}
              >
                <ModelLabel model={labels[b.model] ?? b.model} />
                <span className="relative h-3 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)]">
                  {[25, 50, 75].map((x) => (
                    <span
                      key={x}
                      className="absolute inset-y-0 w-px bg-background/60"
                      style={{ left: `${x}%` }}
                      aria-hidden={true}
                    />
                  ))}
                  <span
                    className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-500 ease-out"
                    style={{
                      width: `${b.score * 100}%`,
                      background: color(b.model),
                    }}
                  />
                  {b.stderr != null && b.stderr > 0 && (
                    <span
                      className="absolute top-1/2 h-px -translate-y-1/2 opacity-70"
                      style={{
                        background: "var(--foreground)",
                        left: `${Math.max(0, b.score - b.stderr) * 100}%`,
                        width: `${(Math.min(1, b.score + b.stderr) - Math.max(0, b.score - b.stderr)) * 100}%`,
                      }}
                      aria-hidden={true}
                    />
                  )}
                </span>
                <span className="text-ui-12 font-semibold tabular-nums text-foreground">
                  {pct(b.score)}
                </span>
              </div>
            ))}
          </div>
        ))}
      </section>
    </div>
  );
}
