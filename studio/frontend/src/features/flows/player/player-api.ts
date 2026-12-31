// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth/api";
import { formatFastApiDetail } from "@/lib/format-fastapi-error";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import { isStudioMediaUrl } from "../media-url";
import type {
  FlowDocument,
  FlowKind,
  MediaValue,
  ModelAsset,
  RunStatus,
  StoryManifest,
  WorldProp3d,
  WorldSpec,
} from "../types";

export const PLAYER_ENTRYPOINTS = new Set([
  "story.next_scene",
  "story.scene_art",
  "world.npc_reply",
  "world.npc_plan",
  "world.npc_chat",
  "world.describe_place",
  "chat.output",
]);

export function rerollTargets(doc: FlowDocument): string[] {
  return doc.nodes
    .filter(
      (n) =>
        /^(story|world)\./.test(n.type) &&
        !PLAYER_ENTRYPOINTS.has(n.type) &&
        !n.disabled,
    )
    .map((n) => n.id);
}

export function withWorldProps(
  doc: FlowDocument,
  props: WorldProp3d[],
  player?: string,
): FlowDocument | null {
  const target = doc.nodes.some(
    (n) => n.id === player && n.type === "world.play" && !n.disabled,
  )
    ? player
    : undefined;
  let found = false;
  const nodes = doc.nodes.map((n) => {
    if (n.type !== "world.play" || n.disabled) return n;
    if (target && n.id !== target) return n;
    found = true;
    return { ...n, params: { ...(n.params ?? {}), props3d: props } };
  });
  return found ? { ...doc, nodes } : null;
}

export interface SessionRecord {
  slot: string;
  state: unknown;
  label?: string | null;
  updatedAt?: number;
}

export interface InvokeResult {
  outputs: Record<string, unknown>;
  session_id?: string;
  rev?: number;
}

export type InvokeStreamEvent =
  | { type: "delta"; port?: string; text: string }
  | ({ type: "result" } & InvokeResult)
  | { type: "error"; status?: number; detail?: string };

export async function consumeInvokeStream(
  events: AsyncIterable<InvokeStreamEvent>,
  onDelta: (text: string, port?: string) => void,
): Promise<InvokeResult> {
  for await (const event of events) {
    if (event.type === "delta") {
      if (event.text) onDelta(event.text, event.port);
    } else if (event.type === "result") {
      return {
        outputs: event.outputs ?? {},
        session_id: event.session_id,
        rev: event.rev,
      };
    } else if (event.type === "error") {
      throw new PlayerApiError(
        event.detail || "The reply failed",
        event.status ?? 500,
      );
    }
  }
  throw new PlayerApiError("The reply stopped before it finished", 502);
}

export interface PlayerApi {
  flowInfo(
    flowId: string,
  ): Promise<{ id: string; name: string; kind: FlowKind; doc?: FlowDocument }>;
  story(flowId: string): Promise<StoryManifest>;
  world(flowId: string): Promise<WorldSpec>;
  invoke(
    flowId: string,
    entry: string,
    inputs: Record<string, unknown>,
    opts?: {
      sessionId?: string;
      rev?: number;
      signal?: AbortSignal;
      params?: Record<string, unknown>;
      onDelta?: (text: string, port?: string) => void;
    },
  ): Promise<InvokeResult>;
  warm?(flowId: string, entry: string): Promise<boolean>;
  listSessions(flowId: string): Promise<SessionRecord[]>;
  loadSession(flowId: string, slot: string): Promise<SessionRecord | null>;
  saveSession(
    flowId: string,
    slot: string,
    state: unknown,
    label?: string,
  ): Promise<void>;
  reroll(
    flowId: string,
    seed: number,
    onStatus?: (status: RunStatus) => void,
    signal?: AbortSignal,
  ): Promise<void>;
  mediaBlob(media: MediaValue): Promise<Blob>;
  saveWorldProps?(
    flowId: string,
    props: WorldProp3d[],
    player?: string,
  ): Promise<void>;
  uploadModel?(file: Blob, name: string): Promise<ModelAsset>;
}

export class PlayerApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = formatFastApiDetail(body?.detail) || detail;
    } catch {
    }
    throw new PlayerApiError(detail || `HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export function mediaPath(media: MediaValue): string {
  if (isStudioMediaUrl(media.url)) return media.url;
  const ref = media.ref;
  const colon = ref.indexOf(":");
  const kind = ref.slice(0, colon);
  const id = ref.slice(colon + 1);
  if (kind === "image") return `/api/inference/images/gallery/${enc(id)}/file`;
  if (kind === "video") return `/api/inference/video/gallery/${enc(id)}/file`;
  if (kind === "audio") return `/api/inference/audio/gallery/${enc(id)}/file`;
  return `/api/flows/assets/${enc(ref)}`;
}

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("aborted", "AbortError"));
      return;
    }
    const onAbort = () => {
      clearTimeout(t);
      reject(new DOMException("aborted", "AbortError"));
    };
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });

/** Status reads in a row a reroll rides out (a restart, a dropped connection) before giving up. */
const STATUS_RETRIES = 4;

async function runStatus(
  runId: string,
  signal?: AbortSignal,
): Promise<{ status: RunStatus; error?: string | null }> {
  for (let failures = 0; ; failures++) {
    try {
      const snap = await json<{
        run: { status: RunStatus; error?: string | null };
      }>(await authFetch(`/api/flows/runs/${enc(runId)}`, { signal }));
      return snap.run;
    } catch (e) {
      if (signal?.aborted) throw e;
      const status = e instanceof PlayerApiError ? e.status : 0;
      // 4xx other than a timeout or rate limit will not change on a retry.
      const lasting = status >= 400 && status < 500 && status !== 408 && status !== 429;
      if (lasting || failures + 1 >= STATUS_RETRIES) throw e;
      await sleep(1500, signal);
    }
  }
}

export const playerApi: PlayerApi = {
  async flowInfo(flowId) {
    const rec = await json<{ id: string; name: string; doc: FlowDocument }>(
      await authFetch(`/api/flows/${enc(flowId)}`),
    );
    return { id: rec.id, name: rec.name, kind: rec.doc.kind, doc: rec.doc };
  },
  async story(flowId) {
    return json<StoryManifest>(
      await authFetch(`/api/flows/${enc(flowId)}/story`),
    );
  },
  async world(flowId) {
    return json<WorldSpec>(await authFetch(`/api/flows/${enc(flowId)}/world`));
  },
  async invoke(flowId, entry, inputs, opts) {
    const res = await authFetch(
      `/api/flows/${enc(flowId)}/invoke`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entry,
          inputs,
          ...(opts?.params ? { params: opts.params } : {}),
          session_id: opts?.sessionId,
          rev: opts?.rev,
          ...(opts?.onDelta ? { stream: true } : {}),
        }),
        signal: opts?.signal,
      },
      { retryNetworkErrors: false },
    );
    if (!opts?.onDelta) return json<InvokeResult>(res);
    if (!res.ok || !res.body) return json<InvokeResult>(res);
    return consumeInvokeStream(
      readSseJsonEvents<InvokeStreamEvent>(res.body),
      opts.onDelta,
    );
  },
  async warm(flowId, entry) {
    const res = await authFetch(
      `/api/flows/${enc(flowId)}/invoke`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entry, warm: true }),
      },
      { retryNetworkErrors: false },
    );
    return (await json<{ warm: boolean }>(res)).warm;
  },
  async listSessions(flowId) {
    const body = await json<{ sessions: SessionRecord[] }>(
      await authFetch(`/api/flows/${enc(flowId)}/sessions`),
    );
    return body.sessions ?? [];
  },
  async loadSession(flowId, slot) {
    const res = await authFetch(
      `/api/flows/${enc(flowId)}/sessions/${enc(slot)}`,
    );
    if (res.status === 404) return null;
    return json<SessionRecord>(res);
  },
  async saveSession(flowId, slot, state, label) {
    await json<unknown>(
      await authFetch(`/api/flows/${enc(flowId)}/sessions/${enc(slot)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state, label }),
      }),
    );
  },
  async reroll(flowId, seed, onStatus, signal) {
    const rec = await json<{ doc: FlowDocument }>(
      await authFetch(`/api/flows/${enc(flowId)}`),
    );
    const doc = { ...rec.doc, seed };
    const targets = rerollTargets(doc);
    const { run_id } = await json<{ run_id: string }>(
      await authFetch(`/api/flows/${enc(flowId)}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doc,
          ignore_baked: true,
          ...(targets.length ? { target_nodes: targets } : {}),
        }),
        signal,
      }),
    );
    try {
      for (;;) {
        await sleep(1500, signal);
        const run = await runStatus(run_id, signal);
        onStatus?.(run.status);
        if (run.status === "completed") return;
        if (["failed", "cancelled", "interrupted"].includes(run.status)) {
          throw new PlayerApiError(
            run.error || `The run ${run.status}`,
            500,
          );
        }
      }
    } catch (e) {
      // Leaving or cancelling stops the server run too, not just the polling.
      if (signal?.aborted)
        void authFetch(`/api/flows/runs/${enc(run_id)}/cancel`, {
          method: "POST",
        }).catch(() => undefined);
      throw e;
    }
  },
  async mediaBlob(media) {
    const res = await authFetch(mediaPath(media));
    if (!res.ok)
      throw new PlayerApiError(
        `Could not load media (${res.status})`,
        res.status,
      );
    return res.blob();
  },
  async saveWorldProps(flowId, props, player) {
    const rec = await json<{ doc: FlowDocument; updatedAt: number }>(
      await authFetch(`/api/flows/${enc(flowId)}`),
    );
    const doc = withWorldProps(rec.doc, props, player);
    if (!doc)
      throw new PlayerApiError(
        "Add a World Player block to the flow to keep scenery",
        400,
      );
    await json<unknown>(
      await authFetch(`/api/flows/${enc(flowId)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc, baseUpdatedAt: rec.updatedAt }),
      }),
    );
  },
  async uploadModel(file, name) {
    const q = new URLSearchParams({ name, mime: "model/gltf-binary" });
    const body = await json<{ media: ModelAsset }>(
      await authFetch(`/api/flows/assets?${q.toString()}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      }),
    );
    return body.media;
  },
};

const MAX_URLS = 96;
const urlCache = new Map<string, Promise<string>>();
const readyUrls = new Map<string, string>();

export function mediaObjectUrl(
  api: PlayerApi,
  media: MediaValue,
): Promise<string> {
  const key = media.ref + (media.url ?? "");
  const hit = urlCache.get(key);
  if (hit) {
    urlCache.delete(key);
    urlCache.set(key, hit);
    return hit;
  }
  const p = api.mediaBlob(media).then((b) => {
    const url = URL.createObjectURL(b);
    if (urlCache.get(key) === p) readyUrls.set(key, url);
    return url;
  });
  p.catch(() => {
    if (urlCache.get(key) === p) urlCache.delete(key);
  });
  urlCache.set(key, p);
  // Only settled URLs are evicted; a still-loading one is awaited by a caller that would get a dead URL.
  for (const oldKey of [...urlCache.keys()]) {
    if (urlCache.size <= MAX_URLS) break;
    const ready = readyUrls.get(oldKey);
    if (ready === undefined) continue;
    urlCache.delete(oldKey);
    readyUrls.delete(oldKey);
    URL.revokeObjectURL(ready);
  }
  return p;
}

export function cachedMediaUrl(media: MediaValue): string | null {
  return readyUrls.get(media.ref + (media.url ?? "")) ?? null;
}

export function clearMediaUrls(): void {
  for (const p of urlCache.values())
    p.then((u) => URL.revokeObjectURL(u)).catch(() => undefined);
  urlCache.clear();
  readyUrls.clear();
}
