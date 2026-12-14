// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import type * as BrowserPageModule from "../src/features/coding/browser-page.tsx";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const store = await import("../src/features/browser/store.ts");
const { currentEntry, useBrowserStore } = store;

const { followNewWindows } = loadWithStubs<typeof BrowserPageModule>(
  new URL("../src/features/coding/browser-page.tsx", import.meta.url),
  {
    react: {},
    "react/jsx-runtime": stubJsxRuntime(),
    "lucide-react": {},
    "@/features/browser/address": { isLoopbackUrl: () => false },
    "@/features/browser/browser-panel": {},
    "@/features/browser/native-support": {},
    "@/features/browser/native-view": {
      useNativeBrowser: { getState: () => ({ enabled: true }) },
    },
    "@/features/browser/prefs-store": {},
    "@/features/browser/store": store,
    "@/features/browser/tab-view": {},
    "@/lib/open-link": {},
    "./panel-empty": {},
    "./ui": {},
  },
);

const codingPages = () =>
  useBrowserStore
    .getState()
    .tabs.filter((tab) => tab.chat === "coding")
    .map((tab) => {
      const entry = currentEntry(tab);
      return { id: tab.id, url: entry.kind === "web" ? entry.url : entry.kind };
    });

test("a new window the shown page opens loads in that page instead of a page the panel never shows", () => {
  const pageId = useBrowserStore
    .getState()
    .openTabIn("coding", "http://localhost:5173/", { background: true });
  assert.ok(pageId);
  const stop = followNewWindows(pageId, () => assert.fail("the page exists"));
  // As the desktop browser opens a popup from a page whose chat is not on screen.
  useBrowserStore.getState().openTabIn("coding", "https://docs.example/guide", {
    from: "http://localhost:5173/",
    background: true,
  });
  assert.deepEqual(codingPages(), [
    { id: pageId, url: "https://docs.example/guide" },
  ]);
  stop();
  useBrowserStore.getState().forgetChat("coding");
});
