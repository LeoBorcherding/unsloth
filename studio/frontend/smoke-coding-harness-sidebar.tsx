// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Chat list fixtures for smoke-coding-harness.html: the real list, Display
// options, chat menu and delete dialog, 280px wide.

import {
  type ChatActivity,
  applySummaryEvent,
} from "@/features/coding/coding-sidebar/activity";
import {
  ChatList,
  type ChatListActions,
} from "@/features/coding/coding-sidebar/chat-list";
import { DeleteChatDialog } from "@/features/coding/coding-sidebar/delete-chat-dialog";
import { DisplayOptions } from "@/features/coding/coding-sidebar/display-options";
import {
  DEFAULT_DISPLAY,
  type DisplayPrefs,
  sidebarSections,
} from "@/features/coding/coding-sidebar/model";
import type {
  CodingChatGit,
  CodingListedConversation,
} from "@/features/coding/types";
import { IconButton, StatusIcon, type StatusKind } from "@/features/coding/ui";
import type { ConversationSummary } from "@/features/coding/run-types";
import type { Subagent } from "@/features/coding/workspace-model";
import { Plus } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";

const now = Date.now();
const minutes = (count: number) => now - count * 60_000;
const studio = "/home/me/unsloth-studio";
const zoo = "/home/me/unsloth-zoo";
const notebooks = "/home/me/notebooks";

function chat(
  id: string,
  title: string,
  cwd: string | null,
  updatedAt: number,
  meta: Partial<CodingListedConversation["meta"]> = {},
): CodingListedConversation {
  return {
    id,
    cwd,
    title,
    meta: {
      title: null,
      pinned: false,
      archived: false,
      unread: false,
      seen_at: null,
      ...meta,
    },
    updated_at: updatedAt,
  };
}

const conversations = [
  chat("resume", "Resume broken downloads", studio, minutes(0)),
  chat("gguf", "GGUF export for LoRA", studio, minutes(2)),
  chat("tokenizer", "Tokenizer cache race", studio, minutes(60), {
    unread: true,
  }),
  chat("hub", "Hub search ranking", studio, minutes(180)),
  chat("triton", "Triton RoPE benchmarks", zoo, minutes(1440)),
  chat("merge", "How does LoRA merge work in 4-bit", zoo, minutes(2880)),
  chat("zoo-old", "Kernel cache cleanup", zoo, minutes(4000)),
  chat("notebook", "Colab notebook refresh", notebooks, minutes(300)),
  chat("awq", "GGUF vs AWQ at 4-bit", null, minutes(4320)),
  chat("qlora", "Explain QLoRA rank choice", null, minutes(5760)),
];

function agent(
  id: string,
  name: string,
  task: string,
  status: Subagent["status"],
  end: Subagent["end"] = null,
): Subagent {
  return {
    id,
    identity: { handle: id, attempt: 1 },
    name,
    task,
    label: null,
    status,
    activity: null,
    model: null,
    tokens: null,
    elapsedMs: 38_000,
    readOnly: false,
    end,
  };
}

const quiet: ChatActivity = {
  waits: [],
  running: false,
  doing: null,
  subagents: [],
  model: null,
  turnEndedAt: null,
  updatedAt: null,
};
const activity: Record<string, ChatActivity> = {
  resume: {
    ...quiet,
    running: true,
    waits: [
      { kind: "approval", from: { subagentId: "runner" }, requestId: "u1" },
    ],
    subagents: [
      agent("runner", "Test runner", "Run the hub tests", "waiting"),
      agent("explore", "Explore", "other retry paths", "running"),
      agent("lint", "Lint", "Check the diff", "done"),
      agent("docs", "Docs check", "Check the docs", "stopped", {
        kind: "user",
        message: null,
      }),
      agent("types", "Type check", "Run the type check", "failed", {
        kind: "failure",
        message: "Provider returned 500",
      }),
    ],
  },
  gguf: { ...quiet, running: true, doing: "Building · step 2 of 4" },
  notebook: {
    ...quiet,
    waits: [{ kind: "question", from: "main", requestId: "u2" }],
  },
};
const git: Record<string, CodingChatGit> = {
  tokenizer: {
    branch: "fix/tok-cache",
    additions: 42,
    deletions: 8,
    worktree: false,
  },
  gguf: {
    branch: "feat/gguf-export",
    additions: null,
    deletions: null,
    worktree: true,
  },
};

const noop = () => {};
/** Each action logs what it was asked, so a browser check can read it. */
const told =
  (name: string) =>
  (...args: unknown[]) =>
    console.info(
      `chat-list ${name}`,
      JSON.stringify(
        args.map((arg) =>
          arg && typeof arg === "object" && "id" in arg ? arg.id : arg,
        ),
      ),
    );
const actions: ChatListActions = {
  open: told("open"),
  openSubagent: told("openSubagent"),
  openFinishedSubagents: told("openFinishedSubagents"),
  rename: told("rename"),
  setPinned: told("setPinned"),
  markUnread: told("markUnread"),
  setArchived: told("setArchived"),
  copyBranch: told("copyBranch"),
  openFolder: told("openFolder"),
  deleteChat: async () => "uncommitted_changes",
  toggleProject: told("toggleProject"),
  wantGit: noop,
};

function Aside({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`w-[280px] shrink-0 rounded-2xl border border-coding-border bg-sidebar px-1.5 pb-3 ${className ?? ""}`}
    >
      {children}
    </div>
  );
}

const iso = (time: number) => new Date(time).toISOString();
const seen = { seen_at: minutes(30) };
/** Chats that are not open, as Mimir's summary stream reports them. */
const summarized = [
  chat("asks", "Round-trip GGUF export", studio, minutes(1), seen),
  chat("works", "Speed up LoRA merge", studio, minutes(4), seen),
  chat("ended", "Fix tokenizer padding", zoo, minutes(12), seen),
  chat("quiet", "Notebook links", zoo, minutes(90), seen),
];
const summaryActivity = applySummaryEvent(
  {},
  {
    type: "reset",
    summaries: [
      {
        conversation_id: "asks",
        updated_at: iso(minutes(1)),
        running: true,
        waiting: [
          {
            kind: "approval",
            source: { kind: "child", handle: "agent-7f23", attempt: 1 },
            request_id: "u1",
          },
        ],
        todos: null,
        children: [
          {
            handle: "agent-7f23",
            attempt: 1,
            label: "pytest export/test_gguf.py",
            profile: "test-runner",
            activity: null,
          },
        ],
      },
      {
        conversation_id: "works",
        updated_at: iso(minutes(4)),
        running: true,
        waiting: [],
        todos: { in_progress: "Profiling the merge" },
        children: [],
      },
      {
        conversation_id: "ended",
        updated_at: iso(minutes(12)),
        running: false,
        waiting: [],
        todos: null,
        children: [],
      },
      {
        conversation_id: "quiet",
        updated_at: iso(minutes(90)),
        running: false,
        waiting: [],
        todos: null,
        children: [],
      },
    ] satisfies ConversationSummary[],
  },
);

function List({
  prefs = {},
  collapsed = [],
  displayIn,
  only,
  fromSummaries = false,
}: {
  prefs?: Partial<DisplayPrefs>;
  collapsed?: string[];
  /** Holds Display options open, drawn in this element. */
  displayIn?: HTMLElement | null;
  only?: string[];
  /** Chats that are not open, with their status from summaries. */
  fromSummaries?: boolean;
}) {
  const [display, setDisplay] = useState({ ...DEFAULT_DISPLAY, ...prefs });
  const listed = fromSummaries ? summarized : conversations;
  const sections = sidebarSections({
    conversations: only
      ? listed.filter((item) => only.includes(item.id))
      : listed,
    activity: fromSummaries ? summaryActivity : activity,
    git,
    openId: fromSummaries ? null : "resume",
    prefs: display,
    collapsed: new Set(collapsed),
  });
  return (
    <ChatList
      sections={sections}
      density={display.density}
      actions={actions}
      notice={null}
      pendingId={null}
      disabled={false}
      headerActions={
        <>
          <DisplayOptions
            prefs={display}
            onChange={(change) => setDisplay({ ...display, ...change })}
            {...(displayIn
              ? { open: true, onOpenChange: noop, container: displayIn }
              : {})}
          />
          <IconButton
            label="New conversation"
            size="sm"
            className="text-coding-sidebar-muted"
          >
            <Plus strokeWidth={1.75} />
          </IconButton>
        </>
      }
    />
  );
}

/** A menu opens at the pointer, so its row is right-clicked again whenever the
 * page scrolls (before the menu repositions) and closed while it is off screen,
 * so each screenshot finds the menu by its row. */
function MenuOpen({ id }: { id: string }) {
  const marker = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    let open = false;
    const place = () => {
      const row = marker.current
        ?.closest("[data-smoke-section]")
        ?.querySelector(`[data-conversation-id="${id}"]`);
      const box = row?.getBoundingClientRect();
      if (!(row && box)) return;
      if (box.top >= 0 && box.bottom + 260 <= innerHeight) {
        open = true;
        row.dispatchEvent(
          new MouseEvent("contextmenu", {
            bubbles: true,
            clientX: box.left + 24,
            clientY: box.bottom - 4,
          }),
        );
      } else if (open) {
        open = false;
        document.dispatchEvent(
          new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
        );
      }
    };
    const timer = setTimeout(place, 250);
    addEventListener("scroll", place);
    return () => {
      clearTimeout(timer);
      removeEventListener("scroll", place);
    };
  }, [id]);
  return (
    <span ref={marker} hidden={true}>
      {/* Screenshots pause animations, which would hold a reopened menu at its first, invisible frame. */}
      <style>
        {'[data-slot="context-menu-content"] { animation: none !important; }'}
      </style>
    </span>
  );
}

/** Holds Display options open in place: a transformed box makes the fixed
 * popover follow the section instead of the window, and clips it there when
 * another section's screenshot leaves it no room and it flips. */
function CompactWithDisplay() {
  const [layer, setLayer] = useState<HTMLDivElement | null>(null);
  return (
    <div className="relative">
      <div
        ref={setLayer}
        className="pointer-events-none absolute inset-0 z-10 overflow-hidden [transform:translateZ(0)] [&>*]:pointer-events-auto"
      />
      <Aside className="min-h-[600px]">
        {layer && (
          <List
            prefs={{ density: "compact" }}
            collapsed={[notebooks]}
            displayIn={layer}
          />
        )}
      </Aside>
    </div>
  );
}

const legend: [StatusKind, string][] = [
  ["running", "Working"],
  ["waiting", "Needs you: approval, question or plan"],
  ["done", "Finished, not opened yet"],
  ["idle", "Idle"],
];

function Legend() {
  return (
    <div className="flex w-[240px] flex-col gap-0.5 rounded-2xl bg-sidebar px-3.5 py-3 font-heading">
      {legend.map(([kind, label]) => (
        <div
          key={kind}
          className="flex min-h-7 items-center gap-2.5 text-ui-12p5 text-nav-fg"
        >
          <StatusIcon kind={kind} />
          {label}
        </div>
      ))}
      <div className="flex min-h-7 items-center gap-2.5 text-ui-12p5 text-nav-fg">
        <span
          aria-hidden={true}
          className="mx-[3px] -mt-1.5 size-2.5 rounded-bl-[6px] border-b-[1.5px] border-l-[1.5px] border-coding-hollow"
        />
        Subagent, opens in the side panel
      </div>
    </div>
  );
}

/** The dialog as it opens, or after Delete met `refusal`. */
function DeleteDialog({
  refusal,
}: {
  refusal: "uncommitted_changes" | "busy" | null;
}) {
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!(refusal && container)) return;
    const timer = setTimeout(() => {
      for (const button of container.querySelectorAll("button"))
        if (button.textContent === "Delete") button.click();
    }, 100);
    return () => clearTimeout(timer);
  }, [refusal, container]);
  const target = conversations[1];
  return (
    <div ref={setContainer} className="relative h-[170px] w-[280px]">
      {container && (
        <DeleteChatDialog
          chat={{
            id: target.id,
            title: target.title ?? "",
            cwd: target.cwd,
            project: target.cwd,
            open: false,
            status: { kind: "idle" },
            unread: false,
            pinned: false,
            archived: false,
            updatedAt: null,
            branch: "feat/gguf-export",
            worktree: true,
            secondLine: null,
            subagents: [],
            endedSubagents: [],
          }}
          worktree={{ branch: "feat/gguf-export" }}
          onDelete={async () => refusal ?? "deleted"}
          onClose={noop}
          container={container}
        />
      )}
    </div>
  );
}

export const chatListSections: SmokeSection[] = [
  {
    id: "sidebar-comfortable",
    title: "Chat list · comfortable",
    width: 312,
    render: () => (
      <Aside>
        <List collapsed={[zoo, notebooks]} />
      </Aside>
    ),
  },
  {
    id: "sidebar-summaries",
    title: "Chat list · chats that are not open, from summaries",
    width: 312,
    render: () => (
      <Aside>
        <List fromSummaries />
      </Aside>
    ),
  },
  {
    id: "sidebar-compact-display",
    title: "Chat list · compact, Display options open",
    width: 640,
    render: () => <CompactWithDisplay />,
  },
  {
    id: "sidebar-legend",
    title: "Chat list · status icons",
    width: 272,
    render: () => <Legend />,
  },
  {
    id: "sidebar-menu",
    title: "Chat list · right-click a chat",
    width: 312,
    render: () => (
      <Aside className="min-h-[480px]">
        <List only={["gguf", "tokenizer", "hub"]} />
        <MenuOpen id="tokenizer" />
      </Aside>
    ),
  },
  {
    id: "sidebar-delete",
    title: "Chat list · deleting asks about the worktree",
    width: 312,
    render: () => <DeleteDialog refusal={null} />,
  },
  {
    id: "sidebar-delete-discard",
    title: "Chat list · deleting with uncommitted changes",
    width: 312,
    render: () => <DeleteDialog refusal="uncommitted_changes" />,
  },
  {
    id: "sidebar-delete-busy",
    title: "Chat list · deleting a chat open elsewhere",
    width: 312,
    render: () => <DeleteDialog refusal="busy" />,
  },
];
