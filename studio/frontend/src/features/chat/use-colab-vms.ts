// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchColabLaunch,
  fetchColabSessions,
  stopColabSession,
} from "./api/colab-launch";
import type { ColabLaunchJob, ColabSession } from "./colab-vms";

const POLL_MS = 2000;

export type ColabVms = ReturnType<typeof useColabVms>;

export function useColabVms({
  enabled,
  onConnectionsChanged,
}: {
  enabled: boolean;
  /** The backend added or removed a connection. */
  onConnectionsChanged: () => void | Promise<void>;
}) {
  const [sessions, setSessions] = useState<ColabSession[]>([]);
  const [job, setJob] = useState<ColabLaunchJob | null>(null);
  const [stopTarget, setStopTarget] = useState<ColabSession | null>(null);
  const [stopping, setStopping] = useState(false);
  const changed = useRef(onConnectionsChanged);
  changed.current = onConnectionsChanged;

  const reload = useCallback(async () => {
    // On a failed refresh the last list stays: these VMs may still bill.
    await fetchColabSessions()
      .then(setSessions)
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!enabled) return;
    void reload();
    void fetchColabLaunch()
      .then(setJob)
      .catch(() => {});
  }, [enabled, reload]);

  const running = job?.state === "running";
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(async () => {
      const next = await fetchColabLaunch().catch(() => undefined);
      if (next !== undefined) setJob(next);
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [running]);

  const wasRunning = useRef(false);
  useEffect(() => {
    if (wasRunning.current && !running) {
      void reload();
      void changed.current();
    }
    wasRunning.current = running;
  }, [running, reload]);

  const stop = useCallback(async () => {
    if (!stopTarget) return;
    setStopping(true);
    try {
      await stopColabSession(stopTarget.session);
      toast.success("Colab VM stopped.");
      setStopTarget(null);
      await changed.current();
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Failed to stop the Colab VM",
      );
    } finally {
      setStopping(false);
      void reload();
    }
  }, [stopTarget, reload]);

  return { sessions, job, setJob, stopTarget, setStopTarget, stopping, stop };
}
