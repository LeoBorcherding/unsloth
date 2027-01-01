// SPDX-License-Identifier: AGPL-3.0-only
import { createRequestId } from "../../lib/request-id.ts";
import type { ModelSelectorChangeMeta } from "@/features/model-picker";
import { loadedConfigSignature } from "../model-picker/model-config/config-signature.ts";

export type LocalModelLoadOptions = Pick<
  ModelSelectorChangeMeta,
  "config" | "forceReload"
>;

type LoadIntent = {
  id: string;
  options: LocalModelLoadOptions;
  signature: string;
};

export function createModelPreloader(
  load: (
    id: string,
    requestId: string,
    options: LocalModelLoadOptions,
  ) => Promise<void>,
  changed: (id: string, error: unknown | null, loading: boolean) => void,
  loaded: () => void = () => {},
) {
  let active: (LoadIntent & {
    requestId: string;
    dismissed: boolean;
    cancelling: boolean;
  }) | null = null;
  let pending: LoadIntent | null = null;
  let closed = false;
  async function drain() {
    if (active || closed) return;
    while (pending !== null && !closed) {
      const next = {
        ...pending,
        requestId: createRequestId(),
        dismissed: false,
        cancelling: false,
      };
      pending = null;
      active = next;
      changed(next.id, null, true);
      try {
        await load(next.id, next.requestId, next.options);
        loaded();
        if (!closed && !next.dismissed) changed(next.id, null, false);
      } catch (error) {
        // The load can reject before the scoped cancellation is acknowledged.
        if (!closed && !next.dismissed)
          changed(next.id, next.cancelling ? null : error, false);
      } finally {
        active = null;
      }
    }
  }
  return {
    select(id: string, options: LocalModelLoadOptions = {}) {
      if (closed) return;
      const signature = JSON.stringify([
        id,
        loadedConfigSignature(options.config),
        options.forceReload === true,
      ]);
      pending =
        active?.signature === signature && !active.dismissed && !active.cancelling
          ? null
          : { id, options, signature };
      changed(id, null, true);
      void drain();
    },
    cancelFor(
      id: string | null,
      cancel: (id: string, requestId: string) => Promise<void>,
    ) {
      if (closed || !id) return null;
      const attempt = active?.id === id && !active.dismissed ? active : null;
      const queued = pending?.id === id ? pending : null;
      if (attempt?.cancelling || (!attempt && !queued)) return null;
      return async () => {
        // A stale button must never target a replacement load, even for the same model.
        if (
          closed ||
          (pending?.id === id ? pending : null) !== queued ||
          (attempt && active !== attempt) ||
          attempt?.dismissed || attempt?.cancelling
        ) return;
        if (queued) pending = null;
        if (!attempt) {
          changed(id, null, false);
          return;
        }
        attempt.cancelling = true;
        changed(id, null, true);
        try {
          await cancel(id, attempt.requestId);
          attempt.dismissed = true;
        } finally {
          attempt.cancelling = false;
          if (!closed && active === attempt) changed(id, null, !attempt.dismissed);
        }
      };
    },
    dismissCompletion(requestId: string) {
      if (active?.requestId === requestId) active.dismissed = true;
    },
    removePending(id: string) {
      if (pending?.id === id) pending = null;
    },
    active: () => active,
    isLoading: (id: string | null) =>
      id !== null &&
      ((active?.id === id && !active.dismissed) || pending?.id === id),
    close() {
      closed = true;
      pending = null;
    },
  };
}
