import { readFileSync } from "node:fs";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import { classifyGgufFit } from "../src/lib/gguf-fit.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
const GiB = 1024 ** 3;
const sys = JSON.parse(readFileSync("/tmp/sys13947.json", "utf8"));
let snapshot: unknown = { status: "ready", ...sys };
const hooks = loadWithStubs<typeof GpuHooks>(new URL("../src/hooks/use-gpu-info.ts", import.meta.url), {
  react: { useState: (i: unknown) => [typeof i === "function" ? (i as () => unknown)() : i, () => {}], useEffect: () => {}, useMemo: (r: () => unknown) => r() },
  "./use-system": { getCachedSystemInfo: () => snapshot },
  "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
  "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
}, { relativePassthrough: true });
test("replay", () => {
  const g = hooks.useInferenceGpuInfo() as any;
  const fit = (req: number) => classifyGgufFit(((req - 1) / 1.15) * GiB, { gpuGb: g.memoryTotalGb, systemRamGb: g.systemRamAvailableGb, gpuCount: g.deviceCount, unifiedLoadBudgetGb: g.unifiedLoadBudgetGb });
  let lastFits = 0; const at: Record<number, string> = {};
  for (let r = 10; r <= 130; r += 0.25) { if (fit(r) === "fits") lastFits = r; }
  for (const r of [60, 70, 80, 85, 90, 96, 100, 110]) at[r] = fit(r);
  console.log("RESULT", JSON.stringify({ budget: g.unifiedLoadBudgetGb ?? null, ceiling: g.unifiedLoadCeilingGb ?? null, memoryTotalGb: g.memoryTotalGb, largestFits: lastFits, at }));
});
