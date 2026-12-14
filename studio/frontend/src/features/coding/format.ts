// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** How long something ran: 38s, 1m 12s, 5m 03s, 12m, 1h 5m. */
export function duration(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes >= 60) return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
  return minutes < 10 && seconds % 60
    ? `${minutes}m ${String(seconds % 60).padStart(2, "0")}s`
    : `${minutes}m`;
}

/** `duration` without its seconds once it passes a minute, so a pill or row reads the card's time: 13s, 9m. */
export function shortDuration(ms: number): string {
  return duration(ms).replace(/ \d+s$/, "");
}

/** A compact age for a list row: now, 38s, 2m, 1h, 3d. */
export function shortAge(ms: number, { nowBelowMinute = false } = {}): string {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  if (seconds < 60) return nowBelowMinute ? "now" : `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h`;
  return `${Math.floor(hours / 24)}d`;
}

/** 900, 126k, 1.2M. */
export function tokenCount(tokens: number): string {
  if (tokens < 1000) return String(tokens);
  if (tokens < 1_000_000) return `${Math.round(tokens / 1000)}k`;
  return `${(tokens / 1_000_000).toFixed(1)}M`;
}
