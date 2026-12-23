// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/command-allowlist";

function parseCommands(body: unknown): string[] {
  const commands = (body as { commands?: unknown } | undefined)?.commands;
  return Array.isArray(commands)
    ? commands.filter((entry): entry is string => typeof entry === "string")
    : [];
}

/** The terminal commands that run without an approval prompt, exactly as the server stores them. */
export async function loadCommandAllowlist(fallbackMessage: string): Promise<string[]> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the section instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}

export async function addAllowedCommand(
  command: string,
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(ROUTE, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}

export async function removeAllowedCommand(
  command: string,
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(`${ROUTE}?command=${encodeURIComponent(command)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}


/** What a waiting terminal call's card may offer to always allow; null when nothing safe to show. */
export async function loadApprovalAllowSuggestion(
  sessionId: string,
  approvalId: string,
): Promise<string | null> {
  const params = new URLSearchParams({ session_id: sessionId, approval_id: approvalId });
  const res = await authFetch(`${ROUTE}/suggestion?${params}`);
  // Non-owners and older backends get no offer.
  if (!res.ok) return null;
  const command = ((await res.json()) as { command?: unknown } | undefined)?.command;
  return typeof command === "string" && command ? command : null;
}

/** Saves the entry the card showed; the server refuses anything but what the waiting call suggests. */
export async function allowCommandFromApproval(
  sessionId: string,
  approvalId: string,
  command: string,
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(`${ROUTE}/from-approval`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, approval_id: approvalId, command }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}
