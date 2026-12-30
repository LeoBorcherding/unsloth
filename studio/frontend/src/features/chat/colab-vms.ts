// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ColabStage =
  "allocating" | "installing" | "starting" | "linking" | "ready";

export interface ColabLaunchJob {
  id: string;
  name: string;
  gpu: string;
  session: string;
  model: string;
  stage: ColabStage;
  state: "running" | "ready" | "failed" | "cancelled";
  error: string | null;
  setup: string[];
  provider_id: string | null;
  started_at: string;
  finished_at: string | null;
  log: string[];
}

/** A Colab VM this machine started; it bills until stopped. */
export interface ColabSession {
  session: string;
  name: string;
  gpu: string;
  provider_id: string | null;
  created_at: string;
}

export const COLAB_STAGES: { id: ColabStage; label: string }[] = [
  { id: "allocating", label: "Allocating the VM" },
  { id: "installing", label: "Installing Unsloth" },
  { id: "starting", label: "Starting the server and tunnel" },
  { id: "linking", label: "Adding the connection" },
  { id: "ready", label: "Ready" },
];

export function colabStageLabel(stage: ColabStage): string {
  return COLAB_STAGES.find((s) => s.id === stage)?.label ?? stage;
}

/** VMs that may still bill but have no row to stop them from. */
export function unlistedColabVms(
  sessions: readonly ColabSession[],
  providerIds: ReadonlySet<string>,
  job: ColabLaunchJob | null,
): ColabSession[] {
  return sessions.filter(
    (s) =>
      !(s.provider_id && providerIds.has(s.provider_id)) &&
      !(job?.state === "running" && job.session === s.session),
  );
}
