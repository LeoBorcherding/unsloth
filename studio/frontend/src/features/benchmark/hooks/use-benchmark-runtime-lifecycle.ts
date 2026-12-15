// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { hasAuthToken } from "@/features/auth";
import { useEffect } from "react";
import {
  getBenchmarkStatus,
  streamBenchmarkLogs,
} from "../api/benchmark-api";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

const STATUS_POLL_INTERVAL_MS = 5000;
// Idle: only catches a run started in another tab, so slow and skipped while hidden.
const IDLE_STATUS_POLL_INTERVAL_MS = 30_000;
const STREAM_RECONNECT_DELAY_MS = 600;
// The run's POST can settle before its last log lines reach the stream.
const STREAM_DRAIN_MS = 2000;

export function useBenchmarkRuntimeLifecycle(): void {
  useEffect(() => {
    let disposed = false;
    let openingStream = false;
    let streamController: AbortController | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let drainTimer: ReturnType<typeof setTimeout> | null = null;
    let statusPolling = false;
    let statusTimer: ReturnType<typeof setTimeout> | null = null;

    const store = useBenchmarkRuntimeStore;

    const isRunActive = () => store.getState().isRunning;

    const clearReconnect = () => {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
    };

    const clearDrain = () => {
      if (drainTimer) {
        clearTimeout(drainTimer);
        drainTimer = null;
      }
    };

    const stopStream = () => {
      clearReconnect();
      clearDrain();
      if (streamController) {
        streamController.abort();
        streamController = null;
      }
      store.getState().setConnected(false);
    };

    const ensureStream = async () => {
      clearDrain();
      if (disposed || openingStream || streamController || !isRunActive()) {
        return;
      }

      clearReconnect();
      openingStream = true;
      const controller = new AbortController();
      streamController = controller;

      try {
        await streamBenchmarkLogs({
          signal: controller.signal,
          since: store.getState().lastSeq,
          onOpen: () => store.getState().setConnected(true),
          onEvent: (event) => {
            if (event.event === "log" && event.entry) {
              store.getState().appendLog(event.entry, event.id ?? undefined);
            }
          },
        });
      } catch {
      } finally {
        openingStream = false;
        if (streamController === controller) {
          streamController = null;
        }

        if (!disposed && !controller.signal.aborted && isRunActive()) {
          reconnectTimer = setTimeout(() => {
            void ensureStream();
          }, STREAM_RECONNECT_DELAY_MS);
        }
      }
    };

    const scheduleStatusPoll = () => {
      if (disposed) return;
      if (statusTimer) clearTimeout(statusTimer);
      const { isRunning, backendActive } = store.getState();
      const active = isRunning || backendActive;
      statusTimer = setTimeout(
        () => {
          statusTimer = null;
          if (!active && document.hidden) return;
          void pollStatus();
        },
        active ? STATUS_POLL_INTERVAL_MS : IDLE_STATUS_POLL_INTERVAL_MS,
      );
    };

    const pollStatus = async () => {
      if (statusPolling) return;
      if (!hasAuthToken()) {
        scheduleStatusPoll();
        return;
      }
      statusPolling = true;
      try {
        const status = await getBenchmarkStatus();
        if (disposed) return;
        store.getState().applyBackendStatus(status);
        if (isRunActive()) {
          void ensureStream();
        }
      } catch {
      } finally {
        statusPolling = false;
        scheduleStatusPoll();
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden || statusPolling || disposed) return;
      if (statusTimer) clearTimeout(statusTimer);
      statusTimer = null;
      void pollStatus();
    };

    let prevActive = isRunActive();
    const unsubscribe = store.subscribe((state) => {
      if (state.isRunning === prevActive) return;
      prevActive = state.isRunning;
      if (!statusPolling) scheduleStatusPoll();
      if (state.isRunning) {
        void ensureStream();
      } else if (streamController || reconnectTimer) {
        clearReconnect();
        clearDrain();
        drainTimer = setTimeout(stopStream, STREAM_DRAIN_MS);
      }
    });

    void pollStatus();
    if (isRunActive()) {
      void ensureStream();
    }
    document.addEventListener("visibilitychange", onVisibilityChange);

    return () => {
      disposed = true;
      if (statusTimer) clearTimeout(statusTimer);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      unsubscribe();
      stopStream();
    };
  }, []);
}
