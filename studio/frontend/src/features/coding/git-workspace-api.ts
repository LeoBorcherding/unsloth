// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { codingRequest, createCodingRunApi } from "./api";
import {
  createGitWorkspaceClient,
  type GitComparison,
  type GitWorkspaceClient,
} from "./git-workspace-client";
import { codingSession } from "./shared-session";
import type { CodingConversation } from "./types";

export type {
  CommitMessage,
  GitCapabilities,
  GitChanges,
  GitComparison,
  GitFile,
  GitPatch,
  GitResult,
  GitWorkspace,
  GitWorkspaceClient,
} from "./git-workspace-client";

const clients = new WeakMap<CodingConversation, GitWorkspaceClient>();

export function gitWorkspace(conversation: CodingConversation) {
  let client = clients.get(conversation);
  if (!client) {
    const generation = conversation.runtime_generation;
    if (!generation || !conversation.cwd)
      throw new Error("Open a project conversation to review changes.");
    client = createGitWorkspaceClient(
      conversation.id,
      createCodingRunApi(generation),
    );
    clients.set(conversation, client);
  }
  return client;
}

function currentSession(source: CodingConversation) {
  const state = codingSession.getSnapshot();
  if (state.active !== source || state.pending) {
    throw new Error(
      "The conversation changed. Reopen the review in its original conversation.",
    );
  }
  return state;
}

export async function openGitWorkspace(
  source: CodingConversation,
  id: string,
): Promise<void> {
  currentSession(source);
  const { checkout } = await gitWorkspace(source).create(id);
  currentSession(source);
  if (!(await codingSession.startConversation(checkout))) {
    throw new Error(
      codingSession.getSnapshot().openingError ??
        "The worktree conversation could not be opened.",
    );
  }
}

/** Appends to the composer draft. Appending focuses the composer; "Add to chat" hands focus back. */
export function addToChat(
  source: CodingConversation,
  text: string,
  focusComposer: boolean,
) {
  const back = document.activeElement;
  currentSession(source).draft.appendText(text);
  if (!focusComposer && back instanceof HTMLElement)
    back.focus({ preventScroll: true });
}

/** A commit message the conversation's local model drafted from the diff. */
export type WrittenMessage =
  | { status: "ok"; title: string; body: string }
  | { status: "unavailable" | "busy" | "failed"; message: string }
  | { status: "empty" };

export async function writeCommitMessage(
  conversation: CodingConversation,
  comparison: GitComparison,
  signal: AbortSignal,
): Promise<WrittenMessage> {
  const response = await codingRequest(
    `/conversations/${encodeURIComponent(conversation.id)}/commit-message`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ comparison }),
      signal,
    },
  );
  return await response.json();
}
