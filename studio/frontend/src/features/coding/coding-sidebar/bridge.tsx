// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useSyncExternalStore } from "react";
import { reportCodeReply } from "@/features/chat";
import { sameChild } from "../child-types";
import { useCodingPanel } from "../panel-controller";
import type { CodingRun } from "../run-session";
import { deriveWorkspace } from "../workspace-model";
import { openChatActivity } from "./activity";
import { clearPanelRequest, reportChat, useLiveChats } from "./live";

function Bridge({
  conversationId,
  run,
}: {
  conversationId: string;
  run: CodingRun;
}) {
  const panel = useCodingPanel();
  const state = useSyncExternalStore(run.subscribe, run.getSnapshot);
  const children = useSyncExternalStore(
    run.childView.subscribe,
    run.childView.getSnapshot,
  );
  const view = deriveWorkspace({
    run: state,
    children: children.attempts,
    git: panel.git,
    finishedUnread: false,
  });
  const activity = openChatActivity(view, state);
  const git = panel.git && {
    branch: panel.git.branch,
    additions: panel.git.additions,
    deletions: panel.git.deletions,
    worktree: panel.git.worktree,
  };
  // Reports only what changed, so every render may report.
  useEffect(() => reportChat(conversationId, { activity, git }));
  useEffect(() => () => reportChat(conversationId, null), [conversationId]);
  useEffect(() => {
    reportCodeReply("open", activity.running);
    return () => reportCodeReply("open", false);
  }, [activity.running]);

  const request = useLiveChats((live) => live.request);
  const target =
    request?.conversationId === conversationId ? request.target : null;
  const ready =
    target !== null &&
    (target.kind !== "agent" ||
      children.attempts.some((attempt) => sameChild(attempt, target.child)));
  useEffect(() => {
    if (!(ready && target)) return;
    clearPanelRequest();
    panel.open(target);
  }, [ready, target, panel]);
  return null;
}

/** Lets the app sidebar's chat list see the open chat and open its side panel views. */
export function OpenChatBridge({
  conversationId,
  run,
}: {
  conversationId: string | null;
  run: CodingRun | null;
}) {
  return conversationId && run ? (
    <Bridge conversationId={conversationId} run={run} />
  ) : null;
}
