// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  notifyModelLifecycle,
  subscribeModelLifecycle,
  type ModelLifecycle,
} from "@/lib/model-lifecycle-events";
import { ensureGpuDeviceCache } from "@/hooks/use-gpu-info";
import {
  loadedModelsFromStatus,
  toApiOverride,
  type LoadedModelSummary,
} from "@/features/model-picker";
import {
  getInferenceStatus,
  resolveInferenceCheckpointId,
  unloadModel,
  syncKeepModelsLoaded,
  type InferenceStatusResponse,
} from "@/features/chat";
import { dismissCarveoutAdviceForModel, showCarveoutAdvice } from "@/features/igpu-carveout";
import { listOpenAIModels } from "@/features/settings";
import { subscribeInventory } from "@/features/hub";
import { codingLocalModels, type CodingLocalModel } from "./api";
import { showLoadNotice } from "./load-notice";
import {
  createModelPreloader,
  type LocalModelLoadOptions,
} from "./local-model-preload";

// A Code operation can settle after the user has returned to the retained Chat page.
function notifyChatSlotChanged(ejected?: ModelLifecycle["ejected"]) {
  notifyModelLifecycle({ runtime: "chat", source: "code", loading: false, model: null, ejected });
}

/** Models seen unloaded, so their next load is still to be told. Shared, since
 * sending the first message replaces the picker. Chat tells about its own loads. */
const untold = new Set<string>();
subscribeModelLifecycle(({ runtime, source }) => {
  if (runtime === "chat" && !source) untold.clear();
});

export type LocalModelResidency = { state: "checking" | "unloaded" | "loading" | "loaded" };

/** One-off outcomes of a load or unload the user asked for. They are announced
 * once; an unload refusal never becomes the persistent `error` (model state). */
export type LocalModelFeedback = {
  loadFailed: (message: string, retry: () => void) => void;
  unloadFailed: (message: string) => void;
};

export function useLocalModel(
  selectedId: string | null,
  onLoaded: () => void,
  onFeedback: LocalModelFeedback,
) {
  const [loadedModels, setLoadedModels] = useState<LoadedModelSummary[]>([]);
  const residents = useRef<LoadedModelSummary[]>([]);
  const [unloading, setUnloading] = useState(false);
  const [models, setModels] = useState<CodingLocalModel[]>([]);
  const known = useRef(new Map<string, CodingLocalModel>());
  const [snapshot, setSnapshot] = useState<{
    id: string;
    status: InferenceStatusResponse | null;
    loading: boolean;
  } | null>(null);
  type ModelFailure = { id: string; message: string };
  const [actionFailure, setActionFailure] = useState<ModelFailure | null>(null);
  const [statusFailure, setStatusFailure] = useState<ModelFailure | null>(null);
  const [revision, setRevision] = useState(0);
  const selected = useRef(selectedId);
  selected.current = selectedId;
  const preloader = useRef<ReturnType<typeof createModelPreloader> | null>(
    null,
  );
  const mounted = useRef(true);
  const loaded = useEffectEvent(onLoaded);
  const feedback = useRef(onFeedback);
  feedback.current = onFeedback;

  useEffect(() => {
    mounted.current = true;
    preloader.current = createModelPreloader(
      (id, requestId, options) =>
        codingLocalModels.load(id, requestId, {
          forceReload: options.forceReload,
          ...(options.config == null
            ? {}
            : { config: toApiOverride(options.config) }),
        })
          .then((response) => {
            untold.delete(id);
            const model = known.current.get(id);
            showCarveoutAdvice(response.carveout_advice, response.model, model?.group, id);
            showLoadNotice(model?.name ?? response.model, response);
          })
          .finally(notifyChatSlotChanged),
      (id, error) => {
        setRevision((value) => value + 1);
        if (selected.current !== id) return;
        if (error && mounted.current) {
          const options = preloader.current?.active()?.options;
          feedback.current.loadFailed(
            error instanceof Error ? error.message : "Model loading failed.",
            () => {
              if (mounted.current && selected.current === id)
                preloader.current?.select(id, options);
            },
          );
        }
        setActionFailure(
          error
            ? {
                id,
                message:
                  error instanceof Error
                    ? error.message
                    : "Model loading failed.",
              }
            : null,
        );
      },
    );
    const controller = new AbortController();
    const read = () => {
      void refresh(controller.signal).catch(() => {});
    };
    read();
    void ensureGpuDeviceCache()
      .then(() => {
        if (!controller.signal.aborted) setRevision((value) => value + 1);
      })
      .catch(() => {});
    const unsubscribe = subscribeInventory(read);
    return () => {
      mounted.current = false;
      preloader.current?.close();
      controller.abort();
      unsubscribe();
    };
  }, []);

  useEffect(() => {
    const id = selectedId;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const [globalStatus, result] = await Promise.all([
          getInferenceStatus(controller.signal),
          id
            ? codingLocalModels.state(id, controller.signal).then(
                (value) => ({ value, error: null }),
                (reason: unknown) => ({
                  value: null,
                  error: reason instanceof Error ? reason.message : "Model status is unavailable.",
                }),
              )
            : null,
        ]);
        let next = loadedModelsFromStatus(globalStatus, residents.current);
        if (next.some((model) => model.quant === undefined)) {
          const details = await listOpenAIModels(controller.signal);
          const quants = new Map(
            details
              .filter((model) => model.loaded)
              .map((model) => [model.id, model.quant]),
          );
          next = next.map((model) =>
            model.quant === undefined
              ? { ...model, quant: quants.get(model.id) ?? null }
              : model,
          );
        }
        if (!controller.signal.aborted) {
          // A different tab or process can release a Chat model. Reuse this
          // status read so returning to Chat does not require opening its picker.
          const lostResident = residents.current.some((before) =>
            !next.some((now) =>
              (now.checkpoint ?? now.id) === (before.checkpoint ?? before.id) &&
              now.quant === before.quant),
          );
          if (lostResident) {
            notifyModelLifecycle({ runtime: "chat", source: "code-residency", loading: false, model: null });
          }
          residents.current = next;
          setLoadedModels(next);
          syncKeepModelsLoaded(globalStatus.multi_model_mode);
          setStatusFailure(result?.error ? { id: id ?? "", message: result.error } : null);
          if (id && result?.value) tellLoad(id, result.value);
          if (!result?.error) {
            setSnapshot(
              id && result?.value
                ? {
                    id,
                    status: result.value.loaded ? result.value.status : null,
                    loading: result.value.loading,
                  }
                : null,
            );
          }
        }
      } catch (reason) {
        if (!controller.signal.aborted)
          setStatusFailure({
            id: id ?? "",
            message:
              reason instanceof Error ? reason.message : "Model status is unavailable.",
          });
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [selectedId, revision]);

  /** Sending a message can load the model without this picker asking for it. */
  function tellLoad(
    id: string,
    { loaded, loading, status }: Awaited<ReturnType<typeof codingLocalModels.state>>,
  ) {
    if (preloader.current?.active()?.id === id) return;
    if (!loaded || loading) {
      untold.add(id);
    } else if (status && untold.delete(id)) {
      showLoadNotice(known.current.get(id)?.name ?? status.active_model ?? id, status);
    }
  }

  async function refresh(signal: AbortSignal) {
    const inventory = await codingLocalModels.inventory(signal);
    known.current = new Map(inventory.map((model) => [model.id, model]));
    if (mounted.current && !signal.aborted) setModels(inventory);
    return inventory;
  }

  function preload(id: string, options: LocalModelLoadOptions = {}) {
    preloader.current?.select(id, options);
  }

  // Only an intent owned by this picker has a scoped cancellation. In particular,
  // a loading status from another tab must never fall back to a general unload.
  const cancel = preloader.current?.cancelFor(selectedId, codingLocalModels.unload);
  const cancelLoad = cancel
    ? () => {
        if (!mounted.current || selected.current !== selectedId) return;
        void cancel().catch(() => {
          if (mounted.current && selected.current === selectedId)
            feedback.current.unloadFailed("Could not cancel the model load.");
        });
      }
    : null;

  async function unload(target?: string) {
    const id = selected.current;
    if (!target && !id) return;
    if (!target && id) preloader.current?.removePending(id);
    const active = preloader.current?.active();
    const requestId =
      !target && active?.id === id ? active?.requestId : undefined;
    const resident = residents.current.find((model) => (model.checkpoint ?? model.id) === target);
    const served = !target && snapshot?.id === id && !requestId ? snapshot.status : null;
    const checkpoint = served ? resolveInferenceCheckpointId(served) : target;
    setUnloading(true);
    try {
      if (target) await unloadModel({ model_path: target });
      else if (id) {
        await codingLocalModels.unload(id, requestId);
        dismissCarveoutAdviceForModel(id);
      }
      notifyChatSlotChanged(checkpoint ? {
        checkpoint,
        ggufVariant: served?.gguf_variant ?? resident?.quant ?? null,
      } : undefined);
      if (requestId) preloader.current?.dismissCompletion(requestId);
      if (mounted.current) {
        setRevision((value) => value + 1);
        setActionFailure(null);
      }
      return true;
    } catch (reason) {
      if (mounted.current)
        feedback.current.unloadFailed(
          reason instanceof Error ? reason.message : "Model unload failed.",
        );
      return false;
    } finally {
      if (mounted.current) setUnloading(false);
    }
  }

  async function unloadAll() {
    // Every target is guarded independently; active Chat/Code work is never cancelled.
    for (const model of residents.current) {
      if (!(await unload(model.checkpoint ?? model.id))) break;
    }
  }

  const current = snapshot?.id === selectedId ? snapshot : null;
  const status = current?.status ?? null;
  const modelError = (failure: ModelFailure | null) =>
    failure?.id === (selectedId ?? "") ? failure.message : null;
  const error = modelError(actionFailure) ?? modelError(statusFailure);
  const residency: LocalModelResidency = {
    state:
      preloader.current?.isLoading(selectedId) || current?.loading
        ? "loading"
        : status
          ? "loaded"
          : selectedId !== null && current === null
            ? "checking"
            : "unloaded",
  };
  const capabilities = JSON.stringify([
    selectedId,
    status?.active_model,
    status?.context_length,
    status?.is_vision,
    status?.supports_reasoning,
    status?.reasoning_style,
    status?.reasoning_effort_levels,
    status?.reasoning_always_on,
    status?.supports_preserve_thinking,
    status?.preserve_thinking_default,
  ]);
  useEffect(() => {
    if (snapshot?.id === selectedId) loaded();
  }, [capabilities, selectedId, snapshot?.id]);
  return {
    models,
    loadedModels,
    unloading,
    residency,
    status,
    error,
    refresh,
    preload,
    cancelLoad,
    unload,
    unloadAll,
  };
}
