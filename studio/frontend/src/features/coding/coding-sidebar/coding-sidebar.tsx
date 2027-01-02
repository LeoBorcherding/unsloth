// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSidebar } from "@/components/ui/sidebar";
import { useIsAccountOwner } from "@/features/auth";
import { reportCodeReply } from "@/features/chat";
import { useRevealLabel } from "@/features/library/reveal";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { Plus } from "lucide-react";
import { useEffect, useMemo, useSyncExternalStore } from "react";
import { readChatGit, revealCodingProject } from "../api";
import type { PanelTarget } from "../panel-controller";
import { codingMaintenance, codingSession } from "../shared-session";
import { IconButton } from "../ui";
import { ChatList, type ChatListActions } from "./chat-list";
import { useProblemToast } from "../problem-toast";
import { DisplayOptions } from "./display-options";
import { createChatGitCache } from "./git-cache";
import { askPanel, clearPanelRequest, useLiveChats } from "./live";
import { type ChatRow, sidebarSections } from "./model";
import { useCodingSidebarPrefs } from "./prefs";
import { useChatSummaries, watchChatSummaries } from "./summaries";

const errorText = (error: unknown) =>
  error instanceof Error ? error.message : String(error);

/** Shows a side panel view of a chat, opening the chat first when needed. */
function showInPanel(chat: ChatRow, target: PanelTarget) {
  askPanel(chat.id, target);
  if (!chat.open)
    void codingSession.openConversation(chat.id).then((opened) => {
      if (!opened) clearPanelRequest();
    });
}

/** The Code chat list in the app sidebar, with its own section headers. */
export function CodingSidebar({
  rowPadding,
  headerInset,
}: {
  rowPadding: string;
  headerInset: string | null;
}) {
  const state = useSyncExternalStore(
    codingSession.subscribe,
    codingSession.getSnapshot,
    codingSession.getSnapshot,
  );
  const live = useLiveChats();
  const summaries = useChatSummaries((known) => known.activity);
  const replying = Object.values(summaries).some((chat) => chat.running);
  useEffect(() => {
    reportCodeReply("listed", replying);
    return () => reportCodeReply("listed", false);
  }, [replying]);
  const generation = useSyncExternalStore(
    codingMaintenance.subscribe,
    codingMaintenance.getGitGeneration,
    codingMaintenance.getGitGeneration,
  );
  // Opening a chat briefly clears runtime status. Keep the same generation's
  // cache dormant then, so switching chats won't reread every visible row.
  const cacheGeneration = generation ?? state.active?.runtime_generation;
  const gitCache = useMemo(
    () => createChatGitCache(async (id) =>
      cacheGeneration === codingMaintenance.getGitGeneration()
        ? readChatGit(id)
        : null,
    ),
    [cacheGeneration],
  );
  const listedGit = useSyncExternalStore(
    gitCache.subscribe,
    gitCache.getSnapshot,
    gitCache.getSnapshot,
  );
  const { display, collapsed, setDisplay, toggleProject } =
    useCodingSidebarPrefs();
  const revealLabel = useRevealLabel();
  const owner = useIsAccountOwner();
  const { isMobile, setOpenMobile } = useSidebar();

  useEffect(() => {
    const stream = new AbortController();
    void watchChatSummaries(stream.signal);
    return () => stream.abort();
  }, []);

  // The list has no refresh button: coming back to the window reads it again.
  useEffect(() => {
    const refresh = () => void codingSession.refreshConversations();
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  const openId = state.active?.id ?? null;
  const sections = useMemo(
    () =>
      sidebarSections({
        conversations: state.conversations,
        activity: { ...summaries, ...live.activity },
        git: generation === null ? {} : { ...listedGit, ...live.git },
        openId,
        prefs: display,
        collapsed: new Set(collapsed),
        provisionalTitles: state.provisionalTitles,
      }),
    [
      state.conversations,
      state.provisionalTitles,
      summaries,
      live,
      generation,
      listedGit,
      openId,
      display,
      collapsed,
    ],
  );
  // The harness titles a chat from its first saved prompt; read the list again once a chat it has not titled saves something.
  const untitledSaved = state.conversations.some((chat) => {
    const saved = (live.activity[chat.id] ?? summaries[chat.id])?.updatedAt ?? null;
    return !chat.title && saved !== null && saved !== chat.updated_at;
  });
  useEffect(() => {
    if (untitledSaved) void codingSession.refreshConversations();
  }, [untitledSaved]);

  const leaveSheet = () => {
    if (isMobile) setOpenMobile(false);
  };
  const actions: ChatListActions = {
    open(chat) {
      leaveSheet();
      void codingSession.openConversation(chat.id);
    },
    openSubagent(chat, subagent) {
      leaveSheet();
      showInPanel(chat, { kind: "agent", child: subagent.identity });
    },
    openFinishedSubagents(chat) {
      leaveSheet();
      showInPanel(chat, { kind: "agents" });
    },
    rename: (chat, title) => void codingSession.changeChat(chat.id, { title }),
    setPinned: (chat, pinned) =>
      void codingSession.changeChat(chat.id, { pinned }),
    markUnread: (chat, unread) =>
      void codingSession.markUnread(chat.id, unread),
    setArchived: (chat, archived) =>
      void codingSession.changeChat(chat.id, { archived }),
    copyBranch(branch) {
      void copyToClipboard(branch).then((copied) => {
        if (!copied) codingSession.reportChatError("Could not copy the branch name.");
      });
    },
    openFolder: revealLabel
      ? (path) =>
          revealCodingProject(path).catch((error: unknown) =>
            codingSession.reportChatError(`Could not open the folder. ${errorText(error)}`),
          )
      : null,
    // History is shared across accounts, so the server lets only the owner delete.
    deleteChat: owner
      ? (chat, { removeWorktree, discardChanges }) =>
          codingSession.deleteChat(chat.id, {
            removeWorktree,
            discard: discardChanges,
          })
      : null,
    toggleProject,
    wantGit: generation === null ? undefined : gitCache.want,
  };

  useProblemToast("code-history", state.loadingConversations ? undefined : state.historyError, {
    retry: () => void codingSession.refreshConversations(),
  });
  useProblemToast("code-chat", state.chatError, { clear: codingSession.clearChatError });
  // A commit id to copy, so it waits for the person.
  useProblemToast("code-lost-commit", state.lostCommit, {
    clear: codingSession.clearLostCommit,
    duration: Number.POSITIVE_INFINITY,
  });
  const notice = state.historyError && state.conversations.length === 0 ? (
    <p className="px-3 py-2 text-xs text-muted-foreground">
      Conversations could not be loaded
    </p>
  ) : !state.loadingConversations && state.conversations.length === 0 ? (
    <p className="px-3 py-2 text-xs text-muted-foreground">
      No conversations yet
    </p>
  ) : !state.loadingConversations && !sections.length ? (
    <p className="px-3 py-2 text-xs text-muted-foreground">
      All conversations are archived. Turn on Show archived in Display options to see them.
    </p>
  ) : null;

  return (
    <section
      aria-label="Saved coding conversations"
      className="group-data-[collapsible=icon]:hidden"
    >
      <ChatList
        headerInset={headerInset}
        rowPadding={rowPadding}
        sections={sections}
        density={display.density}
        actions={actions}
        notice={notice}
        pendingId={state.pending?.id ?? null}
        // A newer open supersedes a pending one; only a pending create or an
        // uninspected uncertain one blocks opening.
        disabled={
          state.pending?.operation === "create" ||
          Boolean(
            state.openingUncertainty && !state.openingUncertainty.inspected,
          )
        }
        headerActions={
          <>
            <DisplayOptions prefs={display} onChange={setDisplay} />
            <IconButton
              label="New conversation"
              size="sm"
              className="text-coding-sidebar-muted"
              // A pending create opens what it creates; it is never withdrawn.
              disabled={state.pending?.operation === "create"}
              onClick={() => {
                leaveSheet();
                codingSession.startNew();
              }}
            >
              <Plus strokeWidth={1.75} />
            </IconButton>
          </>
        }
      />
    </section>
  );
}
