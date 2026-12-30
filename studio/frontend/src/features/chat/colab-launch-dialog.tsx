// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Copy01Icon, RefreshIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  type ColabCapability,
  type ColabGpu,
  cancelColabLaunch,
  fetchColabCapability,
  startColabLaunch,
} from "./api/colab-launch";
import { COLAB_STAGES, type ColabLaunchJob } from "./colab-vms";

const GPUS: { id: ColabGpu; hint: string }[] = [
  { id: "T4", hint: "16 GB VRAM" },
  { id: "L4", hint: "24 GB VRAM" },
  { id: "A100", hint: "40 GB VRAM" },
  { id: "H100", hint: "80 GB VRAM" },
];
const DEFAULT_MODEL = "unsloth/Qwen3.5-9B-GGUF";

function SetupCommands({
  commands,
  wsl,
  distro,
}: {
  commands: string[];
  wsl: boolean;
  distro: string | null;
}) {
  if (commands.length === 0) return null;
  // Setup that installs WSL is typed into a Windows terminal, even with a runner found.
  const inWsl = wsl && !commands[0].startsWith("wsl ");
  return (
    <div className="flex flex-col gap-2">
      <p className="text-ui-11 text-muted-foreground">
        {inWsl
          ? `Run these once in a WSL terminal (${distro ? `wsl -d ${distro}` : "wsl"}), then check again:`
          : "Run these once in a terminal, then check again:"}
      </p>
      <div className="relative rounded-md border border-border/60 bg-muted/30">
        <pre className="overflow-x-auto p-3 pr-10 font-mono text-ui-11 leading-relaxed text-foreground">
          {commands.join("\n")}
        </pre>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="absolute top-1.5 right-1.5 size-7 p-0 text-muted-foreground hover:text-foreground"
          aria-label="Copy commands"
          title="Copy commands"
          onClick={async () => {
            if (await copyToClipboard(commands.join("\n"))) {
              toast.success("Copied");
            }
          }}
        >
          <HugeiconsIcon icon={Copy01Icon} className="size-3.5" />
        </Button>
      </div>
      {commands.some((c) => c.includes("colab --auth")) ? (
        <p className="text-ui-11 leading-snug text-muted-foreground">
          The sign-in command prints a Google link. Approve it in your browser, then paste the code it shows back into the terminal.
        </p>
      ) : null}
    </div>
  );
}

function StageList({ job }: { job: ColabLaunchJob }) {
  const current = COLAB_STAGES.findIndex((s) => s.id === job.stage);
  return (
    <ol className="flex flex-col gap-2">
      {COLAB_STAGES.map((stage, index) => {
        const done =
          index < current || (job.state === "ready" && index === current);
        const active = index === current && job.state === "running";
        const failed =
          index === current &&
          (job.state === "failed" || job.state === "cancelled");
        return (
          <li
            key={stage.id}
            className={cn(
              "flex items-center gap-2.5 text-xs",
              done || active || failed
                ? "text-foreground"
                : "text-muted-foreground",
            )}
          >
            <span className="flex size-4 shrink-0 items-center justify-center">
              {active ? (
                <Spinner className="size-3.5" />
              ) : (
                <span
                  aria-hidden={true}
                  className={cn(
                    "size-2 rounded-full",
                    done
                      ? "bg-emerald-500"
                      : failed
                        ? "bg-red-500"
                        : "bg-muted-foreground/30",
                  )}
                />
              )}
            </span>
            {stage.label}
          </li>
        );
      })}
    </ol>
  );
}

export function ColabLaunchDialog({
  open,
  onOpenChange,
  job,
  onJobChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  job: ColabLaunchJob | null;
  onJobChange: (job: ColabLaunchJob | null) => void;
}) {
  const id = useId();
  const [capability, setCapability] = useState<ColabCapability | null>(null);
  const [checking, setChecking] = useState(false);
  const [gpu, setGpu] = useState<ColabGpu>("L4");
  const [name, setName] = useState("colab-l4");
  const [nameEdited, setNameEdited] = useState(false);
  const [model, setModel] = useState(DEFAULT_MODEL);
  const [showForm, setShowForm] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const logRef = useRef<HTMLPreElement | null>(null);
  // Reopening the dialog mounts a new log, which starts at the top.
  const mountLog = useCallback((el: HTMLPreElement | null) => {
    logRef.current = el;
    if (el) el.scrollTop = el.scrollHeight;
  }, []);

  const check = useCallback(async () => {
    setChecking(true);
    setError(null);
    try {
      setCapability(await fetchColabCapability());
    } catch (e) {
      setCapability(null);
      setError(e instanceof Error ? e.message : null);
    } finally {
      setChecking(false);
    }
  }, []);

  const running = job?.state === "running";
  const wasOpen = useRef(false);
  useEffect(() => {
    if (open && !wasOpen.current) {
      setError(null);
      setShowForm(!running);
      if (!running) void check();
    }
    wasOpen.current = open;
  }, [open, running, check]);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [job?.log.at(-1), job?.log.length]);

  const pickGpu = (next: ColabGpu) => {
    setGpu(next);
    if (!nameEdited) setName(`colab-${next.toLowerCase()}`);
  };

  const launch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!capability?.ready || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      onJobChange(
        await startColabLaunch({ gpu, name: name.trim(), model: model.trim() }),
      );
      setShowForm(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : null);
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    setCancelling(true);
    try {
      onJobChange(await cancelColabLaunch());
    } catch (err) {
      setError(err instanceof Error ? err.message : null);
    } finally {
      setCancelling(false);
    }
  };

  const wsl = capability?.runner === "wsl";

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>
            Launch a Colab GPU
          </DialogTitle>
          <DialogDescription>
            Rents a GPU on your Google Colab account, installs Unsloth on it and adds it as a Remote Unsloth connection.
          </DialogDescription>
        </DialogHeader>

        {showForm || !job ? (
          <form
            id={`${id}-form`}
            onSubmit={launch}
            className="flex min-w-0 flex-col gap-4"
          >
            {capability === null && (checking || !error) ? (
              <p className="flex items-center gap-2 text-xs text-muted-foreground">
                <Spinner className="size-3.5" />
                Checking the Colab CLI…
              </p>
            ) : !capability?.ready ? (
              <div className="flex flex-col gap-3 rounded-md border border-amber-500/40 bg-amber-500/5 p-3">
                <div className="flex items-start justify-between gap-3">
                  <p className="text-xs font-medium text-foreground">
                    {capability?.message ?? "Could not check the Colab CLI."}
                  </p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-7 shrink-0 gap-1.5 px-2 text-ui-11"
                    onClick={() => void check()}
                    disabled={checking}
                  >
                    <HugeiconsIcon
                      icon={RefreshIcon}
                      className={cn("size-3", checking && "animate-spin")}
                    />
                    Check again
                  </Button>
                </div>
                <SetupCommands
                  commands={capability?.setup ?? []}
                  wsl={wsl}
                  distro={capability?.distro ?? null}
                />
              </div>
            ) : null}

            <div className="flex flex-col gap-1.5">
              <span className="text-ui-11 font-medium text-muted-foreground">
                GPU
              </span>
              <div
                role="radiogroup"
                aria-label="GPU"
                className="grid grid-cols-2 gap-2 sm:grid-cols-4"
              >
                {GPUS.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    role="radio"
                    aria-checked={gpu === option.id}
                    onClick={() => pickGpu(option.id)}
                    className={cn(
                      "flex flex-col items-start gap-0.5 rounded-md border px-3 py-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                      gpu === option.id
                        ? "border-[color-mix(in_oklab,var(--foreground)_calc(60%*var(--contrast-edge-gain,1)),transparent)] bg-accent/40"
                        : "border-border/70 hover:border-border hover:bg-accent/20",
                    )}
                  >
                    <span className="font-mono text-sm font-medium text-foreground">
                      {option.id}
                    </span>
                    <span className="text-ui-11 text-muted-foreground">
                      {option.hint}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-1">
              <label
                htmlFor={`${id}-name`}
                className="text-ui-11 font-medium text-muted-foreground"
              >
                Name
              </label>
              <Input
                id={`${id}-name`}
                value={name}
                onChange={(e) => {
                  setName(e.target.value);
                  setNameEdited(true);
                }}
                autoComplete="off"
                spellCheck={false}
                className="h-8 font-mono text-xs"
              />
            </div>

            <div className="flex flex-col gap-1">
              <label
                htmlFor={`${id}-model`}
                className="text-ui-11 font-medium text-muted-foreground"
              >
                Model
              </label>
              <Input
                id={`${id}-model`}
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder={DEFAULT_MODEL}
                autoComplete="off"
                spellCheck={false}
                className="h-8 font-mono text-xs"
              />
              <p className="text-ui-11 leading-snug text-muted-foreground">
                A Hugging Face GGUF repo. You can add more models to the
                connection later.
              </p>
            </div>

            <p
              className={cn(
                "text-ui-11 leading-snug",
                error ? "text-destructive" : "text-muted-foreground",
              )}
              role={error ? "alert" : undefined}
            >
              {error ?? "The VM uses your Colab compute units until you stop it. Setup takes about 10 to 30 minutes."}
            </p>
          </form>
        ) : (
          <div className="flex min-w-0 flex-col gap-4">
            <div className="flex items-baseline justify-between gap-3">
              <span className="font-mono text-sm font-medium text-foreground">
                {job.name}
              </span>
              <span className="text-ui-11 text-muted-foreground">
                Colab {job.gpu}
              </span>
            </div>
            <StageList job={job} />
            {job.state === "failed" ? (
              <div className="flex flex-col gap-3 rounded-md border border-destructive/40 bg-destructive/5 p-3">
                <p className="text-xs text-destructive" role="alert">
                  {job.error ??
                    "The launch failed."}
                </p>
                <SetupCommands
                  commands={job.setup}
                  wsl={wsl}
                  distro={capability?.distro ?? null}
                />
              </div>
            ) : job.state === "cancelled" ? (
              <p className="text-xs text-muted-foreground">
                Launch cancelled. The VM was stopped.
              </p>
            ) : job.state === "ready" ? (
              <p className="text-xs text-foreground">
                Connected. The first reply can take a few minutes while the VM
                loads {job.model}. It bills until you stop it on this page.
              </p>
            ) : null}
            {job.log.length > 0 ? (
              <pre
                ref={mountLog}
                aria-label="Launch log"
                className="max-h-48 overflow-auto rounded-md border border-border/60 bg-muted/30 p-3 font-mono text-ui-11 leading-relaxed whitespace-pre-wrap break-all text-muted-foreground"
              >
                {job.log.join("\n")}
              </pre>
            ) : null}
            {error ? (
              <p className="text-ui-11 text-destructive" role="alert">
                {error}
              </p>
            ) : null}
          </div>
        )}

        <DialogFooter>
          {showForm || !job ? (
            <>
              <Button
                type="button"
                variant="outline"
                onClick={() => onOpenChange(false)}
              >
                Cancel
              </Button>
              <Button
                type="submit"
                form={`${id}-form`}
                disabled={
                  !capability?.ready ||
                  submitting ||
                  name.trim() === "" ||
                  model.trim() === ""
                }
              >
                {submitting
                  ? "Starting…"
                  : "Launch"}
              </Button>
            </>
          ) : running ? (
            <>
              <Button
                type="button"
                variant="outline"
                className="text-destructive hover:text-destructive"
                onClick={() => void cancel()}
                disabled={cancelling}
              >
                {cancelling
                  ? "Cancelling…"
                  : "Cancel launch"}
              </Button>
              <Button type="button" onClick={() => onOpenChange(false)}>
                Close
              </Button>
            </>
          ) : (
            <>
              {job.state !== "ready" ? (
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => {
                    setShowForm(true);
                    setError(null);
                    void check();
                  }}
                >
                  Try again
                </Button>
              ) : null}
              <Button type="button" onClick={() => onOpenChange(false)}>
                Close
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
