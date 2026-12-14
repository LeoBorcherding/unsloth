// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { PanelTarget } from "../panel-controller";
import type { CodingChatGit } from "../types";
import type { ChatActivity } from "./activity";

/** What the chat list knows live, between the page and the app sidebar. */
interface LiveChats {
  activity: Readonly<Record<string, ChatActivity>>;
  /** Branches the open chat's side panel read, which win over the list's own. */
  git: Readonly<Record<string, CodingChatGit | null>>;
  /** A side panel view the list asked for, shown once that chat is open. */
  request: { conversationId: string; target: PanelTarget } | null;
}

export const useLiveChats = create<LiveChats>(() => ({
  activity: {},
  git: {},
  request: null,
}));

const without = <T>(record: Readonly<Record<string, T>>, id: string) =>
  Object.fromEntries(Object.entries(record).filter(([key]) => key !== id));

/** The one place a chat's activity arrives; null when it is no longer known. */
export function reportChat(
  id: string,
  report: { activity: ChatActivity; git: CodingChatGit | null } | null,
) {
  const { activity, git } = useLiveChats.getState();
  if (
    report
      ? JSON.stringify([activity[id], git[id]]) ===
        JSON.stringify([report.activity, report.git])
      : !(id in activity || id in git)
  )
    return;
  useLiveChats.setState(
    report
      ? {
          activity: { ...activity, [id]: report.activity },
          git: { ...git, [id]: report.git },
        }
      : { activity: without(activity, id), git: without(git, id) },
  );
}

export const askPanel = (conversationId: string, target: PanelTarget) =>
  useLiveChats.setState({ request: { conversationId, target } });

export const clearPanelRequest = () => useLiveChats.setState({ request: null });
