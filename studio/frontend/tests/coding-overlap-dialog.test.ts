// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import type * as DialogModule from "../src/features/coding/project-overlap-dialog.tsx";
import { chatName } from "../src/features/coding/session.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const passThrough = ({ children }: { children?: React.ReactNode }) =>
  React.createElement(React.Fragment, null, children);
const session = {
  conversations: [
    { id: "chat-a", cwd: "/p", title: "Fix the failing test", meta: {} },
    { id: "chat-b", cwd: "/p", title: null, meta: {} },
  ],
  provisionalTitles: {},
};
const { ProjectOverlapDialog } = loadWithStubs<typeof DialogModule>(
  new URL("../src/features/coding/project-overlap-dialog.tsx", import.meta.url),
  {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/components/context-summary": { DisclosureSummary: "summary" },
    "@/components/ui/alert-dialog": new Proxy({}, { get: () => passThrough }),
    "@/components/ui/button": { Button: "button" },
    "./session": { chatName },
    "./ui/buttons": { mainButton: "" },
    "./shared-session": {
      codingSession: { subscribe: () => () => {}, getSnapshot: () => session },
    },
  },
);

const draw = (...ids: string[]) =>
  renderToStaticMarkup(
    React.createElement(ProjectOverlapDialog, {
      overlap: { cwd: "/p", conversations: ids.map((id) => ({ id })) },
      disabled: false,
      onContinue: () => {},
      onCancel: () => {},
      onLeave: () => {},
      onCloseFocus: () => {},
    }),
  );

test("the other active chats are listed by name, never by id", () => {
  const markup = draw("chat-a", "chat-b", "chat-c");
  assert.match(markup, /<button[^>]*>Fix the failing test<\/button>/);
  assert.equal(markup.match(/>Untitled chat<\/button>/g)?.length, 2);
  assert.doesNotMatch(markup, /chat-[abc]/);
});

test("the count reads as one chat or several chats", () => {
  assert.match(draw("chat-a"), />1 other active chat</);
  assert.match(draw("chat-a", "chat-b"), />2 other active chats</);
});
