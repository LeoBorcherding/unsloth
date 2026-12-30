// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth/api";
import type { ColabLaunchJob, ColabSession } from "../colab-vms";

export type ColabGpu = "T4" | "L4" | "A100" | "H100";

export interface ColabCapability {
  state:
    "ready" | "unsupported" | "missing_cli" | "kernel_client" | "signed_out";
  ready: boolean;
  message: string;
  setup: string[];
  runner: "native" | "wsl" | null;
  distro: string | null;
}

async function request<T>(
  path: string,
  fallback: string,
  init?: RequestInit,
): Promise<T> {
  const res = await authFetch(`/api/colab/${path}`, init);
  if (res.ok) return res.json();
  const body = (await res.json().catch(() => null)) as {
    detail?: unknown;
  } | null;
  throw new Error(typeof body?.detail === "string" ? body.detail : fallback);
}

export function fetchColabCapability(): Promise<ColabCapability> {
  return request("capability", "Failed to check the Colab CLI");
}

export function fetchColabLaunch(): Promise<ColabLaunchJob | null> {
  return request("launch", "Failed to load the Colab launch");
}

export function startColabLaunch(input: {
  gpu: ColabGpu;
  name: string;
  model: string;
}): Promise<ColabLaunchJob> {
  return request("launch", "Failed to start the Colab launch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export function cancelColabLaunch(): Promise<ColabLaunchJob | null> {
  return request("launch/cancel", "Failed to cancel the Colab launch", {
    method: "POST",
  });
}

export function fetchColabSessions(): Promise<ColabSession[]> {
  return request("sessions", "Failed to load Colab sessions");
}

export async function stopColabSession(session: string): Promise<void> {
  await request(
    `sessions/${encodeURIComponent(session)}/stop`,
    "Failed to stop the Colab VM",
    { method: "POST" },
  );
}
