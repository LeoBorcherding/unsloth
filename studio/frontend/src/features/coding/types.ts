// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExpectedRoute } from "./pending-submission.ts";
import type { CodingMode } from "./plan-types.ts";
import type { CodingConfigurationChange } from "./model-selection.ts";

/** Read-only native records. Studio does not persist a second coding history. */
export interface CodingConversation {
  id: string;
  cwd: string | null;
  /** The project folder it belongs to: the main checkout of the repository when
   * `cwd` is a linked worktree. Read it through `chatProject`. */
  project?: string | null;
  title?: string | null;
  /** Supervisor incarnation that actually opened this live owner (not catalog identity). */
  runtime_generation?: number;
  /** Native live-owner presence, not proof this frontend owns it or it is busy. */
  live?: boolean;
}

/** Studio's own per-account marks on a chat; native history stays unchanged. */
export interface CodingChatMeta {
  /** The user's name for the chat; null shows the native title. */
  title: string | null;
  pinned: boolean;
  archived: boolean;
  unread: boolean;
  /** When the user last looked at the chat, in ms. */
  seen_at: number | null;
  /** Another chat's brief or plan opened this one, so its first message is that. */
  handed_over?: true;
}

/** `seen` stamps `seen_at` with the host's clock. */
export type CodingChatMetaChange = Partial<
  Pick<CodingChatMeta, "title" | "pinned" | "archived" | "unread" | "handed_over">
> & { seen?: true };

/** A saved conversation as the chat list reads it. */
export interface CodingListedConversation extends CodingConversation {
  meta: CodingChatMeta;
  /** Its newest saved entry, in ms; null when it has none. */
  updated_at: number | null;
}

/** A chat's branch and line counts, when its checkout can be read. */
export interface CodingChatGit {
  branch: string | null;
  additions: number | null;
  deletions: number | null;
  /** The checkout is a task worktree the Git plugin made, so it can be removed. */
  worktree: boolean;
}

/** `ok` once the harness deleted the chat's history, or found it already gone.
 * Refusals: `uncommitted_changes` (its worktree), `busy` (open in another process). */
export type CodingChatDeletion =
  | {
      ok: true;
      /** The removed detached worktree's commit that no branch or tag holds. */
      unreferencedHead?: string;
    }
  | { ok: false; code: string; message: string };

export interface CodingProjectDirectory {
  path: string;
  parent: string | null;
  entries: { name: string; path: string; is_git: boolean }[];
  filter: string;
  is_git: boolean;
  truncated: boolean;
}

export interface ReviewedPlanSource {
  expected_route: ExpectedRoute;
  conversation_id: string;
  runtime_generation: number;
  plan_id: string;
  revision: string;
}

export interface CodingApi {
  listConversations(): Promise<CodingListedConversation[]>;
  /** Returns the chat's marks after the change. */
  changeChatMeta(
    id: string,
    change: CodingChatMetaChange,
  ): Promise<CodingChatMeta>;
  /** Releases the chat and drops it from this account's list; its history stays.
   * `removeWorktree` removes its task worktree first; uncommitted work needs `discard`. */
  deleteChat(
    id: string,
    options: { removeWorktree: boolean; discard: boolean },
  ): Promise<CodingChatDeletion>;
  /** The first request's model, chosen before the conversation existed. */
  createConversation(
    cwd: string | null,
    configuration?: (CodingConfigurationChange & { mode?: CodingMode }) | null,
    planSource?: ReviewedPlanSource,
  ): Promise<CodingConversation>;
  openConversation(
    id: string,
    signal?: AbortSignal,
  ): Promise<CodingConversation>;
  browseProjects(
    path: string,
    signal: AbortSignal,
    hidden?: boolean,
  ): Promise<CodingProjectDirectory>;
}
