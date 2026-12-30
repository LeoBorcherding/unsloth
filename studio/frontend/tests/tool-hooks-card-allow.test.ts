// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import * as routeAbsent from "../src/features/settings/api/settings-route-absent.ts";
import type * as ToolHooksApi from "../src/features/settings/api/tool-hooks.ts";
import { en } from "../src/i18n/locales/en.ts";

function client(response: () => Response) {
  const requests: { path: string; init?: RequestInit }[] = [];
  const api = loadWithStubs<typeof ToolHooksApi>(
    new URL("../src/features/settings/api/tool-hooks.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string, init?: RequestInit) => {
          requests.push({ path, init });
          return response();
        },
      },
      "@/lib/format-fastapi-error": formatFastApiError,
      "./settings-route-absent": routeAbsent,
    },
  );
  return { api, requests };
}

test("the card asks the server what to offer and sends back exactly that entry", async () => {
  const { api, requests } = client(() => Response.json({ command: "git status" }));
  assert.equal(await api.loadApprovalAllowSuggestion("s 1", "a/1"), "git status");
  assert.equal(requests[0].path, "/api/settings/tool-hooks/suggestion?session_id=s+1&approval_id=a%2F1");

  const none = client(() => Response.json({ command: null }));
  assert.equal(await none.api.loadApprovalAllowSuggestion("s", "a"), null);
  // Non-owners (403) and older backends (404) see no offer rather than an error.
  for (const status of [403, 404]) {
    const refused = client(() => new Response("{}", { status }));
    assert.equal(await refused.api.loadApprovalAllowSuggestion("s", "a"), null);
  }

  const rule = { id: "r1", tool: "terminal", pattern: "git status", action: "allow" };
  const saved = client(() => Response.json({ rules: [rule] }));
  assert.deepEqual(await saved.api.allowCommandFromApproval("s", "a", "git status", "fallback"), [rule]);
  assert.equal(saved.requests[0].path, "/api/settings/tool-hooks/from-approval");
  assert.equal(saved.requests[0].init?.method, "POST");
  assert.deepEqual(JSON.parse(String(saved.requests[0].init?.body)), {
    session_id: "s",
    approval_id: "a",
    command: "git status",
  });

  const conflict = client(() =>
    Response.json({ detail: "The command changed; review the request again." }, { status: 409 }),
  );
  await assert.rejects(conflict.api.allowCommandFromApproval("s", "a", "git", "fallback"), /command changed/);
});

test("the card offers only the server-built entry, keeps itself on a failed save, and not under an ask rule", () => {
  const card = readFileSync(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url),
    "utf8",
  );
  assert.match(card, /loadApprovalAllowSuggestion\(/);
  assert.match(card, /allowCommandFromApproval\(/);
  assert.match(card, /setFailure\("save"\);\s*return;/);
  assert.match(card, /const offerCommand = !!allowCommand && !disclosure && !quoted && !toolRule;/);
  assert.match(card, /toolName === "terminal" && !disclosure && !toolRule/);
});

test("the new strings exist in English with their placeholder", () => {
  const approval = en.toolApproval as Record<string, unknown>;
  assert.match(String(approval.alwaysAllowCommand), /\{command\}/);
  assert.equal(typeof approval.alwaysAllowCommandError, "string");
});
