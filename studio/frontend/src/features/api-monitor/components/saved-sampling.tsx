// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { readAllSavedSampling } from "@/features/chat/api/model-sampling-defaults-api";
import type { SavedSampling } from "@/features/chat/lib/sampling-memory";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { SlidersHorizontalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactElement,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { describeSampling, saveModelSampling } from "../model-sampling";
import { MODEL_SAMPLING_SAVE_DEPS } from "../model-sampling-save";
import { useSingleLine } from "../use-single-line";

export function SavedSamplingPanel({
  version,
  onEdit,
}: {
  /** Bumped by a save elsewhere on the page, which refetches the list. */
  version: number;
  onEdit: (modelId: string) => void;
}): ReactElement {
  const t = useT();
  const [sampling, setSampling] = useState<Record<
    string,
    SavedSampling
  > | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [errorRef, errorSingle] = useSingleLine<HTMLDivElement>();
  const [emptyRef, emptySingle] = useSingleLine<HTMLParagraphElement>();
  const [forgetting, setForgetting] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  // Last issued wins, as in the load settings list above.
  const loadSeq = useRef(0);

  const load = useCallback(async () => {
    const seq = ++loadSeq.current;
    try {
      const next = await readAllSavedSampling();
      if (seq !== loadSeq.current) {
        return;
      }
      setSampling(next);
      setError(null);
    } catch (err: unknown) {
      if (seq !== loadSeq.current) {
        return;
      }
      setError(
        err instanceof Error ? err.message : t("apiSampling.loadFailed"),
      );
    }
  }, [t]);

  useEffect(() => {
    void load();
  }, [load, version]);

  const forget = useCallback(
    async (modelId: string, saved: SavedSampling) => {
      setForgetting((prev) => new Set(prev).add(modelId));
      try {
        await saveModelSampling(modelId, {}, saved, MODEL_SAMPLING_SAVE_DEPS);
      } catch (err: unknown) {
        toast.error(
          err instanceof Error
            ? err.message
            : t("apiSampling.forgetFailed"),
        );
      } finally {
        setForgetting((prev) => {
          const next = new Set(prev);
          next.delete(modelId);
          return next;
        });
      }
      await load();
    },
    [load, t],
  );

  const entries = Object.entries(sampling ?? {});

  return (
    <section className="flex flex-col gap-3 pt-2">
      <div className="flex flex-col gap-1">
        <h2 className="text-ui-16 font-semibold tracking-[-0.01em] text-foreground">
          {t("apiSampling.title")}
        </h2>
        <p className="text-sm text-muted-foreground">
          {t("apiSampling.description")}
        </p>
      </div>

      {error ? (
        <div
          ref={errorRef}
          className={cn(
            "border border-red-500/40 bg-red-500/5 px-4 py-3 text-sm text-red-600 dark:text-red-400",
            errorSingle ? "rounded-full" : "rounded-xl",
          )}
        >
          {error}
        </div>
      ) : sampling == null ? (
        <Skeleton className="h-14 w-full rounded-xl" />
      ) : entries.length === 0 ? (
        <p
          ref={emptyRef}
          className={cn(
            "border border-dashed border-border/80 px-4 text-center text-sm text-muted-foreground",
            emptySingle ? "rounded-full py-3" : "rounded-xl py-6",
          )}
        >
          {t("apiSampling.empty", {
            remember: t("chatExtras.samplingFooter.remember"),
          })}
        </p>
      ) : (
        <ul className="elevated-card flex flex-col divide-y divide-border/60 overflow-hidden bg-card dark:divide-background">
          {entries.map(([modelId, saved]) => (
            <li
              key={modelId}
              className="flex min-w-0 items-start gap-3 px-5 py-3.5"
            >
              <div className="flex min-w-0 flex-1 flex-col gap-1">
                <span className="min-w-0 break-all font-mono text-ui-12 font-medium text-foreground">
                  {modelId}
                </span>
                <span className="min-w-0 break-words text-ui-11 text-muted-foreground">
                  {describeSampling(saved, t).join(" · ")}
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={t("apiSampling.editFor", { model: modelId })}
                  title={t("apiSampling.edit")}
                  onClick={() => onEdit(modelId)}
                >
                  <HugeiconsIcon
                    icon={SlidersHorizontalIcon}
                    strokeWidth={1.75}
                  />
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  className="text-destructive hover:text-destructive"
                  aria-label={t("apiSampling.forgetFor", { model: modelId })}
                  title={t("apiSampling.forget")}
                  disabled={forgetting.has(modelId)}
                  onClick={() => void forget(modelId, saved)}
                >
                  {forgetting.has(modelId) ? (
                    <Spinner label={t("apiSampling.forgetting")} />
                  ) : (
                    <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} />
                  )}
                </Button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
