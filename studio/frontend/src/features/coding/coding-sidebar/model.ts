// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Coding chat list as it is drawn: sections, project groups, chat rows and
// their subagents, from the listed conversations, what each is doing, its
// branch, and the Display options. No React.

import type { ChildIdentity } from "../child-types.ts";
import { projectName } from "../project-name.ts";
import { chatName, chatProject } from "../session.ts";
import type {
  CodingChatGit,
  CodingChatMeta,
  CodingListedConversation,
} from "../types.ts";
import {
  type ChatStatus,
  type WaitReason,
  chatStatus,
} from "../workspace-model.ts";
import { endedAgents } from "../subagent.ts";
import type { ChatActivity } from "./activity.ts";

type GroupBy = "project" | "status" | "none";
export type Density = "comfortable" | "compact";
export type OrderBy = "activity" | "title";
export interface DisplayPrefs {
  groupBy: GroupBy;
  density: Density;
  orderBy: OrderBy;
  /** What the comfortable second line may show besides a need. */
  secondLine: {
    doing: boolean;
    branch: boolean;
    diff: boolean;
    model: boolean;
  };
  subagents: boolean;
  needsYouFirst: boolean;
  showArchived: boolean;
}

export const DEFAULT_DISPLAY: DisplayPrefs = {
  groupBy: "project",
  density: "comfortable",
  orderBy: "activity",
  secondLine: { doing: true, branch: true, diff: true, model: false },
  subagents: true,
  needsYouFirst: true,
  showArchived: false,
};

export type SecondLine =
  | { kind: "needs_you"; text: string }
  | { kind: "doing"; text: string }
  /** `name` or the counts are null when unknown or switched off. */
  | {
      kind: "branch";
      name: string | null;
      additions: number | null;
      deletions: number | null;
    }
  | { kind: "model"; model: string };

export interface SubagentRow {
  id: string;
  identity: ChildIdentity;
  name: string;
  task: string;
  label: string | null;
  activity: string | null;
  status: "running" | "waiting" | "unknown";
  /** What it waits on the user for, while waiting. */
  wait: WaitReason["kind"] | null;
  elapsedMs: number | null;
}

export interface ChatRow {
  id: string;
  title: string;
  cwd: string | null;
  /** The project group it sits in; see `CodingConversation.project`. */
  project: string | null;
  open: boolean;
  status: ChatStatus;
  unread: boolean;
  pinned: boolean;
  archived: boolean;
  updatedAt: number | null;
  branch: string | null;
  /** Its checkout is a task worktree that deleting the chat can remove. */
  worktree: boolean;
  /** Comfortable density only. */
  secondLine: SecondLine | null;
  /** Running, waiting, or of unknown state; empty when switched off. */
  subagents: SubagentRow[];
  /** Ended subagents by how they ended, folded into one row; empty when none. */
  endedSubagents: { count: number; word: string }[];
}

export interface ProjectGroup {
  path: string;
  name: string;
  /** A chat inside, or one of its subagents, waits on the user. */
  needsYou: boolean;
  count: number;
  collapsed: boolean;
  chats: ChatRow[];
}

export type StatusGroup = "needs_you" | "running" | "finished" | "idle";

export type SidebarSection =
  | { kind: "projects"; projects: ProjectGroup[] }
  /** Chats with no project, or every chat when not grouped. */
  | { kind: "chats"; chats: ChatRow[] }
  | { kind: "status"; status: StatusGroup; chats: ChatRow[] };

export interface SidebarInput {
  conversations: readonly CodingListedConversation[];
  activity: Readonly<Record<string, ChatActivity>>;
  git: Readonly<Record<string, CodingChatGit | null>>;
  openId: string | null;
  prefs: DisplayPrefs;
  collapsed: ReadonlySet<string>;
  /** Names of chats created here that the harness has not titled yet. */
  provisionalTitles?: Readonly<Record<string, string>>;
}

/** Unread: marked so, or a turn ended after the user last looked and they are
 * not looking now. */
export function chatUnread(
  meta: CodingChatMeta,
  turnEndedAt: number | null,
  open: boolean,
): boolean {
  if (meta.unread) return true;
  if (open || turnEndedAt === null) return false;
  return meta.seen_at === null || turnEndedAt > meta.seen_at;
}

const chatNeeds: Record<WaitReason["kind"], string> = {
  approval: "Needs approval",
  question: "Has a question",
  plan: "Plan ready for review",
  goal_blocked: "Goal blocked",
  goal_paused: "Goal paused",
};
const subagentNeeds: Record<WaitReason["kind"], string> = {
  approval: "needs approval",
  question: "has a question",
  plan: "has a plan for review",
  goal_blocked: "is blocked",
  goal_paused: "is paused",
};

/** A subagent's wait in a few words, for its own row. */
export const subagentNeedText = (wait: WaitReason["kind"] | null) =>
  wait ? subagentNeeds[wait] : "needs you";

function needText(
  reason: WaitReason,
  activity: ChatActivity | undefined,
): string {
  const { from } = reason;
  if (from === "main") return chatNeeds[reason.kind];
  const name = activity?.subagents.find(
    (agent) => agent.id === from.subagentId,
  )?.name;
  return name
    ? `${name} ${subagentNeeds[reason.kind]}`
    : chatNeeds[reason.kind];
}

const shown = (count: number | null | undefined) =>
  typeof count === "number" && count > 0 ? count : null;

/** First match wins: a need, then what it does, its branch, its model. */
function secondLine(
  status: ChatStatus,
  activity: ChatActivity | undefined,
  git: CodingChatGit | null | undefined,
  { secondLine: show }: DisplayPrefs,
): SecondLine | null {
  if (status.kind === "waiting")
    return { kind: "needs_you", text: needText(status.reasons[0], activity) };
  if (show.doing && activity?.doing)
    return { kind: "doing", text: activity.doing };
  const name = show.branch ? (git?.branch ?? null) : null;
  const additions = show.diff ? shown(git?.additions) : null;
  const deletions = show.diff ? shown(git?.deletions) : null;
  if (name || additions || deletions)
    return { kind: "branch", name, additions, deletions };
  if (show.model && activity?.model)
    return { kind: "model", model: activity.model };
  return null;
}

/** The list was read once; a live chat's own report moves forward with it. */
const newest = (listed: number | null, live: number | null) =>
  listed === null || live === null ? (listed ?? live) : Math.max(listed, live);

function chatRow(
  conversation: CodingListedConversation,
  input: SidebarInput,
): ChatRow {
  const { id, meta } = conversation;
  const activity = input.activity[id];
  const git = input.git[id];
  const open = id === input.openId;
  const unread = chatUnread(meta, activity?.turnEndedAt ?? null, open);
  const status = chatStatus({
    waits: activity?.waits ?? [],
    running: activity?.running ?? false,
    finishedUnread: unread,
  });
  const subagents: SubagentRow[] = [];
  const agents = input.prefs.subagents ? (activity?.subagents ?? []) : [];
  for (const agent of agents)
    if (
      agent.status !== "done" &&
      agent.status !== "stopped" &&
      agent.status !== "failed"
    )
      subagents.push({
        id: agent.id,
        identity: agent.identity,
        name: agent.name,
        task: agent.task,
        label: agent.label,
        activity: agent.activity,
        status: agent.status,
        wait:
          activity?.waits.find(
            ({ from }) => from !== "main" && from.subagentId === agent.id,
          )?.kind ?? null,
        elapsedMs: agent.elapsedMs,
      });
  return {
    id,
    title:
      chatName(
        {
          conversations: input.conversations,
          provisionalTitles: input.provisionalTitles ?? {},
        },
        conversation,
      ) || "Untitled chat",
    cwd: conversation.cwd,
    project: chatProject(conversation),
    open,
    status,
    unread,
    pinned: meta.pinned,
    archived: meta.archived,
    updatedAt: newest(conversation.updated_at, activity?.updatedAt ?? null),
    branch: git?.branch ?? null,
    worktree: git?.worktree ?? false,
    secondLine:
      input.prefs.density === "comfortable"
        ? secondLine(status, activity, git, input.prefs)
        : null,
    subagents,
    endedSubagents: endedAgents(agents),
  };
}

const byTitle = new Intl.Collator(undefined, { sensitivity: "base" });

/** Pinned first, then chats that need you if asked, then the chosen order.
 * Chats with no saved entry keep the native order, which is newest first. */
function ordered(chats: ChatRow[], prefs: DisplayPrefs): ChatRow[] {
  const position = new Map(chats.map((chat, index) => [chat.id, index]));
  const rank = (chat: ChatRow) =>
    (chat.pinned ? 0 : 2) +
    (prefs.needsYouFirst && chat.status.kind === "waiting" ? 0 : 1);
  return [...chats].sort(
    (left, right) =>
      rank(left) - rank(right) ||
      (prefs.orderBy === "title"
        ? byTitle.compare(left.title, right.title)
        : (right.updatedAt ?? Number.NEGATIVE_INFINITY) -
            (left.updatedAt ?? Number.NEGATIVE_INFINITY) || 0) ||
      (position.get(left.id) ?? 0) - (position.get(right.id) ?? 0),
  );
}

const statusGroup: Record<ChatStatus["kind"], StatusGroup> = {
  waiting: "needs_you",
  running: "running",
  done_unread: "finished",
  idle: "idle",
};
const statusOrder: StatusGroup[] = ["needs_you", "running", "finished", "idle"];

export function sidebarSections(input: SidebarInput): SidebarSection[] {
  const { prefs } = input;
  const chats = ordered(
    input.conversations
      .filter(
        (conversation) => prefs.showArchived || !conversation.meta.archived,
      )
      .map((conversation) => chatRow(conversation, input)),
    prefs,
  );
  if (prefs.groupBy === "none")
    return chats.length ? [{ kind: "chats", chats }] : [];
  if (prefs.groupBy === "status")
    return statusOrder.flatMap((status): SidebarSection[] => {
      const members = chats.filter(
        (chat) => statusGroup[chat.status.kind] === status,
      );
      return members.length ? [{ kind: "status", status, chats: members }] : [];
    });

  const byPath = new Map<string, ChatRow[]>();
  const loose: ChatRow[] = [];
  for (const chat of chats)
    if (chat.project === null) loose.push(chat);
    else byPath.set(chat.project, [...(byPath.get(chat.project) ?? []), chat]);
  const projects = [...byPath].map(
    ([path, members]): ProjectGroup => ({
      path,
      name: projectName(path),
      needsYou: members.some((chat) => chat.status.kind === "waiting"),
      count: members.length,
      collapsed: input.collapsed.has(path),
      chats: members,
    }),
  );
  if (prefs.orderBy === "title")
    projects.sort((left, right) => byTitle.compare(left.name, right.name));
  const sections: SidebarSection[] = [];
  if (projects.length) sections.push({ kind: "projects", projects });
  if (loose.length) sections.push({ kind: "chats", chats: loose });
  return sections;
}

/** One drawn row. `nested` rows sit under a project row. */
export type ListRow =
  | { kind: "project"; id: string; project: ProjectGroup }
  | {
      kind: "chat";
      id: string;
      chat: ChatRow;
      nested: boolean;
      /** Subagent rows follow, so the connector starts under its icon. */
      threaded: boolean;
    }
  | {
      kind: "subagent";
      id: string;
      chat: ChatRow;
      subagent: SubagentRow;
      nested: boolean;
      last: boolean;
    }
  | {
      kind: "finished";
      id: string;
      chat: ChatRow;
      ended: ChatRow["endedSubagents"];
      nested: boolean;
    };

function chatRows(chat: ChatRow, nested: boolean): ListRow[] {
  const ended = chat.endedSubagents.length > 0;
  const threaded = chat.subagents.length > 0 || ended;
  return [
    { kind: "chat", id: `chat:${chat.id}`, chat, nested, threaded },
    ...chat.subagents.map(
      (subagent, index): ListRow => ({
        kind: "subagent",
        id: `subagent:${chat.id}:${subagent.id}`,
        chat,
        subagent,
        nested,
        last: index === chat.subagents.length - 1 && !ended,
      }),
    ),
    ...(ended
      ? [
          {
            kind: "finished",
            id: `finished:${chat.id}`,
            chat,
            ended: chat.endedSubagents,
            nested,
          } as const,
        ]
      : []),
  ];
}

/** A section's rows top to bottom; a collapsed project hides its chats. */
export function sectionRows(section: SidebarSection): ListRow[] {
  if (section.kind !== "projects")
    return section.chats.flatMap((chat) => chatRows(chat, false));
  return section.projects.flatMap((project) => [
    { kind: "project", id: `project:${project.path}`, project } as const,
    ...(project.collapsed
      ? []
      : project.chats.flatMap((chat) => chatRows(chat, true))),
  ]);
}
