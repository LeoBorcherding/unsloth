// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/settings/tool-hooks";

export type ToolHookAction = "allow" | "ask" | "deny";
export type ToolHookScope = "global" | "model" | "project";
/** "command" (allow rules only): the pattern is a shell command entry matched per segment, not a regex. */
export type ToolHookMatch = "regex" | "command";

export type ToolHookRule = {
  id?: string;
  name: string;
  enabled: boolean;
  event: "pre_tool_use";
  tool: string;
  field: string;
  match?: ToolHookMatch;
  pattern: string;
  action: ToolHookAction;
  // "skill" (scope_value = the skill name): only in a chat that loaded that skill.
  scope: ToolHookScope | "skill";
  scope_value: string;
};

export function newToolHookRule(): ToolHookRule {
  return {
    name: "",
    enabled: true,
    event: "pre_tool_use",
    tool: "terminal",
    field: "",
    pattern: "",
    action: "ask",
    scope: "global",
    scope_value: "",
  };
}

/** A row the user left blank is dropped on save rather than stored as an every-tool rule. */
export function isBlankToolHookRule(rule: ToolHookRule): boolean {
  return !rule.name.trim() && !rule.pattern.trim() && !rule.field.trim() && !rule.tool.trim();
}

export function sameToolHookRules(a: ToolHookRule[], b: ToolHookRule[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export async function loadToolHooks(fallbackMessage: string): Promise<ToolHookRule[]> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the section instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { rules: ToolHookRule[] }).rules;
}

export async function updateToolHooks(
  rules: ToolHookRule[],
  fallbackMessage: string,
): Promise<ToolHookRule[]> {
  const res = await authFetch(ROUTE, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rules: rules.filter((rule) => !isBlankToolHookRule(rule)) }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { rules: ToolHookRule[] }).rules;
}

/** What a waiting terminal call's card may offer to always allow; null when there's nothing safe to show. */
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

/** Saves the card's command as an allow rule; the server refuses anything but what the waiting call suggests. */
export async function allowCommandFromApproval(
  sessionId: string,
  approvalId: string,
  command: string,
  fallbackMessage: string,
): Promise<ToolHookRule[]> {
  const res = await authFetch(`${ROUTE}/from-approval`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, approval_id: approvalId, command }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { rules: ToolHookRule[] }).rules;
}
