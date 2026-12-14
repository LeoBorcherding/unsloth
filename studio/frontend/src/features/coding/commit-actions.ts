// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import type {
  CommitMessage,
  GitCapabilities,
  GitResult,
  GitWorkspaceClient,
} from "./git-workspace-client.ts";

type Step = (
  client: Pick<GitWorkspaceClient, "commit" | "amend" | "push" | "pullRequest">,
  message: CommitMessage,
) => Promise<GitResult<{ url?: string | null }>>;

const commit: Step = (client, message) => client.commit(message);
const push: Step = (client) => client.push();
const pullRequest: Step = (client, message) => client.pullRequest(message);

export interface CommitAction {
  id: "commit" | "commit_push" | "commit_pull_request" | "amend";
  label: string;
  done: string;
  steps: readonly Step[];
  allowed: (can: GitCapabilities) => boolean;
}

/** The commit box's split button, in menu order. */
const commitActions: readonly CommitAction[] = [
  {
    id: "commit",
    label: "Commit",
    done: "Committed.",
    steps: [commit],
    allowed: (can) => can.commit,
  },
  {
    id: "commit_push",
    label: "Commit and push",
    done: "Committed and pushed.",
    steps: [commit, push],
    allowed: (can) => can.commit && can.push,
  },
  {
    id: "commit_pull_request",
    label: "Commit and open PR",
    done: "Committed and opened a pull request.",
    steps: [commit, push, pullRequest],
    allowed: (can) => can.commit && can.pull_request,
  },
  {
    id: "amend",
    label: "Amend last commit",
    done: "Amended the last commit.",
    steps: [(client, message) => client.amend(message)],
    allowed: (can) => can.amend,
  },
];

/** Only the actions Git says would succeed now. The first is the primary button. */
export function availableCommitActions(
  can: GitCapabilities | null,
): readonly CommitAction[] {
  return can ? commitActions.filter((action) => action.allowed(can)) : [];
}

/** Runs the action's steps in order and stops at the first refusal. */
export async function runCommitAction(
  action: CommitAction,
  client: Parameters<Step>[0],
  message: CommitMessage,
): Promise<GitResult<{ url: string | null }>> {
  let url: string | null = null;
  for (const step of action.steps) {
    const result = await step(client, message);
    if (!result.ok) return result;
    url = result.url ?? url;
  }
  return { ok: true, url };
}
