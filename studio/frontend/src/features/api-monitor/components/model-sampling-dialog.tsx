// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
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
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { authFetch } from "@/features/auth";
import { readSavedSampling } from "@/features/chat/api/model-sampling-defaults-api";
import {
  SAMPLING_FIELDS,
  SAMPLING_RANGES,
  type SavedSampling,
  fromApiSampling,
  sameSampling,
} from "@/features/chat/lib/sampling-memory";
import { useT } from "@/i18n";
import { type ReactElement, useEffect, useId, useState } from "react";
import { toast } from "sonner";
import {
  SAMPLING_LABEL_KEYS,
  type SamplingDraft,
  parseSamplingDraft,
  readSamplingField,
  samplingDraft,
  saveModelSampling,
} from "../model-sampling";
import { MODEL_SAMPLING_SAVE_DEPS } from "../model-sampling-save";

export function ModelSamplingDialog({
  open,
  onOpenChange,
  modelId,
  onSaved,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Without a quant: sampling is saved per model. */
  modelId: string;
  onSaved: () => void;
}): ReactElement {
  const t = useT();
  // undefined while the first read is out.
  const [saved, setSaved] = useState<SavedSampling | null | undefined>();
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState<SamplingDraft>(() => samplingDraft(null));
  // What a request gets for a field it leaves out, shown in the blank fields.
  const [effective, setEffective] = useState<SavedSampling>({});
  const [saving, setSaving] = useState(false);
  const idPrefix = useId();

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setSaved(undefined);
    setError(null);
    setEffective({});
    readSavedSampling(modelId, controller.signal)
      .then((value) => {
        setSaved(value);
        setDraft(samplingDraft(value));
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(
            err instanceof Error
              ? err.message
              : t("chatExtras.samplingFooter.readFailed"),
          );
        }
      });
    authFetch(
      `/api/inference/sampling-defaults?model=${encodeURIComponent(modelId)}`,
      { signal: controller.signal },
    )
      .then((res) => (res.ok ? res.json() : null))
      .then((body: Record<string, unknown> | null) => {
        setEffective(fromApiSampling(body) ?? {});
      })
      // Older backends lack the route: the fields just read Recommended.
      .catch(() => undefined);
    return () => controller.abort();
  }, [open, modelId]);

  const [descriptionBefore, descriptionAfter] = t(
    "apiSampling.dialogDescription",
  ).split("{model}");
  const next = parseSamplingDraft(draft);
  const unchanged =
    next !== null && saved !== undefined && sameSampling(next, saved ?? {});

  const save = async () => {
    if (next === null || saved === undefined) return;
    setSaving(true);
    try {
      await saveModelSampling(modelId, next, saved, MODEL_SAMPLING_SAVE_DEPS);
      onSaved();
      toast.success(
        Object.keys(next).length > 0
          ? t("chatExtras.samplingFooter.saved")
          : t("chatExtras.samplingFooter.forgotten"),
      );
      onOpenChange(false);
    } catch (err: unknown) {
      toast.error(
        err instanceof Error
          ? err.message
          : t("chatExtras.samplingFooter.saveFailed"),
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="corner-squircle dialog-soft-surface gap-5 sm:max-w-md">
        <DialogHeader>
          <DialogTitle>{t("apiSampling.dialogTitle")}</DialogTitle>
          <DialogDescription>
            {descriptionBefore}
            <span className="break-all font-mono">{modelId}</span>
            {descriptionAfter}
          </DialogDescription>
        </DialogHeader>

        {error ? (
          <div className="rounded-xl border border-red-500/40 bg-red-500/5 px-4 py-3 text-sm text-red-600 dark:text-red-400">
            {error}
          </div>
        ) : saved === undefined ? (
          <span className="font-mono text-ui-12 text-muted-foreground">
            {t("common.loading")}
          </span>
        ) : (
          <div className="flex flex-col gap-3">
            {SAMPLING_FIELDS.map((field) => {
              const id = `${idPrefix}-${field}`;
              const { min, max } = SAMPLING_RANGES[field];
              const shown =
                saved?.[field] === undefined ? effective[field] : undefined;
              return (
                <div
                  key={field}
                  className="flex items-center justify-between gap-4"
                >
                  <Label htmlFor={id}>
                    {t(SAMPLING_LABEL_KEYS[field])}
                    <span className="font-normal text-muted-foreground">
                      {t("apiSampling.range", { min, max })}
                    </span>
                  </Label>
                  <Input
                    id={id}
                    // A TEXT input: type="number" reports an unreadable entry as "", which would read as blank.
                    type="text"
                    inputMode="decimal"
                    autoComplete="off"
                    spellCheck={false}
                    value={draft[field]}
                    placeholder={
                      shown === undefined
                        ? t("apiSampling.recommended")
                        : String(shown)
                    }
                    aria-invalid={
                      readSamplingField(field, draft[field]) === undefined
                    }
                    disabled={saving}
                    onChange={(event) =>
                      setDraft((prev) => ({
                        ...prev,
                        [field]: event.target.value,
                      }))
                    }
                    onBlur={() => {
                      const value = readSamplingField(field, draft[field]);
                      if (value !== undefined) {
                        setDraft((prev) => ({
                          ...prev,
                          [field]: value === null ? "" : String(value),
                        }));
                      }
                    }}
                    className="w-28"
                  />
                </div>
              );
            })}
          </div>
        )}

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t("common.cancel")}
          </Button>
          <Button
            disabled={
              next === null || saved === undefined || unchanged || saving
            }
            onClick={() => void save()}
          >
            {saving ? (
              <Spinner label={t("apiSampling.saving")} />
            ) : (
              t("common.save")
            )}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
