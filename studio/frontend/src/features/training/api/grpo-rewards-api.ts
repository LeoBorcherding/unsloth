// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { GrpoRewardTestRequest, GrpoRewardTestResult } from "../types/api";

/** Scores one sample with each reward; Python rewards run in the OS sandbox on the server. */
export async function testGrpoRewards(
  request: GrpoRewardTestRequest,
  signal?: AbortSignal,
): Promise<GrpoRewardTestResult[]> {
  const res = await authFetch("/api/train/grpo/test-rewards", {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res));
  }
  return ((await res.json()) as { results: GrpoRewardTestResult[] }).results;
}
