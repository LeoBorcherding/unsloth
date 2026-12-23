// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import type * as AllowlistApi from "../src/features/settings/api/terminal-command-allowlist.ts";
import { en } from "../src/i18n/locales/en.ts";

import { loadWithStubs } from "./helpers/module-stubs.ts";

function client(response: () => Response) {
  const requests: { path: string; init?: RequestInit }[] = [];
  const api = loadWithStubs<typeof AllowlistApi>(
    new URL("../src/features/settings/api/terminal-command-allowlist.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string, init?: RequestInit) => {
          requests.push({ path, init });
          return response();
        },
      },
      "@/lib/format-fastapi-error": formatFastApiError,
      "./settings-route-absent": loadWithStubs(
        new URL("../src/features/settings/api/settings-route-absent.ts", import.meta.url),
        {},
      ),
    },
  );
  return { api, requests };
}

test("the allowlist reads, adds and removes through the API", async () => {
  let body: unknown = { commands: ["git status"] };
  const { api, requests } = client(() => Response.json(body));
  assert.deepEqual(await api.loadCommandAllowlist("load failed"), ["git status"]);
  body = { commands: ["git status", "npm test"] };
  assert.deepEqual(
    await api.addAllowedCommand(" npm   test ", "save failed"),
    ["git status", "npm test"],
  );
  const add = requests.find((r) => r.init?.method === "POST");
  assert.equal(add?.path, "/api/command-allowlist");
  assert.deepEqual(JSON.parse(String(add?.init?.body)), { command: " npm   test " });
  body = { commands: [] };
  assert.deepEqual(await api.removeAllowedCommand("git status", "save failed"), []);
  const remove = requests.find((r) => r.init?.method === "DELETE");
  assert.equal(remove?.path, "/api/command-allowlist?command=git%20status");
});

test("an older backend without the route reads as absent, not empty", async () => {
  const { api } = client(() => new Response(null, { status: 404 }));
  await assert.rejects(api.loadCommandAllowlist("load failed"), /not served by this backend/);
});

test("every new UI string exists in English with matching placeholders", () => {
  const sandbox = en.settings.sandbox as Record<string, unknown>;
  for (const key of [
    "commandListTitle",
    "commandListLabel",
    "commandListDescription",
    "commandListPlaceholder",
    "commandListAdd",
    "commandListRemove",
    "commandListRemoveButton",
    "commandListEmpty",
    "commandListLoadError",
    "commandListSaveError",
  ]) {
    assert.equal(typeof sandbox[key], "string", `settings.sandbox.${key}`);
  }
  assert.match(String(sandbox.commandListRemove), /\{command\}/);
  // The visible button text carries no placeholder; only the aria-label interpolates.
  assert.equal(sandbox.commandListRemoveButton, "Remove");
  const approval = en.toolApproval as Record<string, unknown>;
  assert.deepEqual(Object.keys(approval).sort(), [
    "alwaysAllowCommand",
    "alwaysAllowCommandError",
    "readOnly",
    "sandboxed",
    "sandboxedNoPaths",
    "writable",
  ]);
  assert.match(String(approval.alwaysAllowCommand), /\{command\}/);
});

test("the settings tab manages the list and the approval card stays out of it", () => {
  const tab = readFileSync(
    new URL("../src/features/settings/tabs/sandbox-tab.tsx", import.meta.url),
    "utf8",
  );
  assert.match(tab, /\{isOwner \? <CommandAllowlistSection \/> : null\}/);
  assert.match(tab, /addAllowedCommand\(/);
  assert.match(tab, /removeAllowedCommand\(/);
  // A Remove must not consume the draft; only a successful add clears it.
  assert.match(tab, /if \(clearDraftAfter\) setDraft\(""\)/);
  const card = readFileSync(
    new URL("../src/components/assistant-ui/tool-confirmation-controls.tsx", import.meta.url),
    "utf8",
  );
  // The card never writes a free-form entry: only the server-built one for the waiting call.
  assert.doesNotMatch(card, /addAllowedCommand/);
  assert.match(card, /allowCommandFromApproval\(/);
  assert.match(card, /loadApprovalAllowSuggestion\(/);
  // A failed save keeps the card instead of allowing a call the user wanted remembered.
  assert.match(card, /setFailure\("save"\);\s*return;/);
});

test("the card asks the server what to offer and sends back exactly that entry", async () => {
  const { api, requests } = client(() => Response.json({ command: "git status" }));
  assert.equal(await api.loadApprovalAllowSuggestion("s 1", "a/1"), "git status");
  assert.equal(requests[0].path, "/api/command-allowlist/suggestion?session_id=s+1&approval_id=a%2F1");

  const none = client(() => Response.json({ command: null }));
  assert.equal(await none.api.loadApprovalAllowSuggestion("s", "a"), null);
  // Non-owners (403) and older backends (404) see no offer rather than an error.
  for (const status of [403, 404]) {
    const refused = client(() => new Response("{}", { status }));
    assert.equal(await refused.api.loadApprovalAllowSuggestion("s", "a"), null);
  }

  const saved = client(() => Response.json({ commands: ["git status"] }));
  assert.deepEqual(
    await saved.api.allowCommandFromApproval("s", "a", "git status", "fallback"),
    ["git status"],
  );
  assert.equal(saved.requests[0].path, "/api/command-allowlist/from-approval");
  assert.equal(saved.requests[0].init?.method, "POST");
  assert.deepEqual(JSON.parse(String(saved.requests[0].init?.body)), {
    session_id: "s",
    approval_id: "a",
    command: "git status",
  });

  const conflict = client(() =>
    Response.json({ detail: "The command changed; review the request again." }, { status: 409 }),
  );
  await assert.rejects(
    conflict.api.allowCommandFromApproval("s", "a", "git", "fallback"),
    /command changed/,
  );
});
