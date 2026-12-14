// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ProgressiveRows } from "@/components/progressive-rows";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuGroup,
  ContextMenuItem,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { cn } from "@/lib/utils";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Folder,
  GitBranch,
  LoaderCircle,
} from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { shortAge, shortDuration } from "../format";
import { useElapsed } from "../subagent-card";
import { agentLine, agentTitle } from "../subagent";
import { DiffCount, StatusIcon, type StatusKind } from "../ui";
import type { WaitReason } from "../workspace-model";
import { type DeleteChat, DeleteChatDialog } from "./delete-chat-dialog";
import {
  type ChatRow,
  type Density,
  type ListRow,
  type ProjectGroup,
  type SecondLine,
  type SidebarSection,
  type StatusGroup,
  type SubagentRow,
  sectionRows,
  subagentNeedText,
} from "./model";

const PAGE_SIZE = 50;

export interface ChatListActions {
  open(chat: ChatRow): void;
  openSubagent(chat: ChatRow, subagent: SubagentRow): void;
  openFinishedSubagents(chat: ChatRow): void;
  /** A null title restores the chat's own. */
  rename(chat: ChatRow, title: string | null): void;
  setPinned(chat: ChatRow, pinned: boolean): void;
  markUnread(chat: ChatRow, unread: boolean): void;
  setArchived(chat: ChatRow, archived: boolean): void;
  copyBranch(branch: string): void;
  /** Null when this host cannot open a file manager for the user. */
  openFolder: ((path: string) => void) | null;
  /** Null when this account may not delete chats. */
  deleteChat: DeleteChat | null;
  toggleProject(path: string): void;
  /** A chat row is on screen; stable across renders. */
  wantGit(id: string, running: boolean): void;
}

const sectionLabels: Record<StatusGroup, string> = {
  needs_you: "Needs you",
  running: "Running",
  finished: "Finished",
  idle: "Idle",
};
const sectionLabel = (section: SidebarSection) =>
  section.kind === "projects"
    ? "Projects"
    : section.kind === "chats"
      ? "Chats"
      : sectionLabels[section.status];

const statusGlyph: Record<ChatRow["status"]["kind"], [StatusKind, string]> = {
  waiting: ["waiting", "Needs you"],
  running: ["running", "Working"],
  done_unread: ["done", "Finished, not opened yet"],
  idle: ["idle", "Idle"],
};
const shortNeed: Record<WaitReason["kind"], string> = {
  approval: "approve",
  question: "answer",
  plan: "review",
  goal_blocked: "blocked",
  goal_paused: "paused",
};

const FOCUS =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset";
const ROW_HOVER = "transition-colors hover:bg-nav-surface-hover";
/** The thread line, a step lighter than the idle circle. */
const THREAD =
  "bg-[color-mix(in_oklab,var(--coding-hollow),var(--sidebar)_40%)]";
const THREAD_BORDER =
  "border-[color-mix(in_oklab,var(--coding-hollow),var(--sidebar)_40%)]";

/** The thread runs under the chat's status icon: 36px in a project, 20px outside one. */
const threadLeft = (nested: boolean) =>
  nested ? "left-[35.25px]" : "left-[19.25px]";

function SectionHeader({
  label,
  first,
  children,
}: {
  label: string;
  first: boolean;
  children?: ReactNode;
}) {
  return (
    <div
      className={cn(
        "flex h-[30px] items-center justify-between pr-1 pl-3",
        first ? "mt-3.5" : "mt-3",
      )}
    >
      <h3 className="font-heading text-ui-13 font-medium text-coding-sidebar-muted">
        {label}
      </h3>
      {children && <div className="flex gap-0.5">{children}</div>}
    </div>
  );
}

function SecondLineView({ line }: { line: SecondLine }) {
  switch (line.kind) {
    case "needs_you":
      return (
        <span className="min-w-0 truncate font-medium text-coding-amber-text">
          {line.text}
        </span>
      );
    case "branch":
      return (
        <>
          {line.name && (
            <span className="flex min-w-0 items-center gap-1">
              <GitBranch
                aria-label="Branch"
                className="size-[11px] shrink-0"
                strokeWidth={2}
              />
              <span className="min-w-0 truncate font-mono text-ui-11">
                {line.name}
              </span>
            </span>
          )}
          <DiffCount
            added={line.additions}
            removed={line.deletions}
            className="gap-1 text-ui-11"
          />
        </>
      );
    case "doing":
      return <span className="min-w-0 truncate">{line.text}</span>;
    case "model":
      return <span className="min-w-0 truncate">{line.model}</span>;
  }
}

function Trailing({ chat, pending }: { chat: ChatRow; pending: boolean }) {
  if (pending)
    return (
      <LoaderCircle
        aria-label="Opening conversation"
        className="size-3.5 animate-spin self-center text-coding-sidebar-muted"
      />
    );
  if (chat.updatedAt === null) return null;
  return (
    <span className="text-ui-11p5 leading-[18px] text-coding-sidebar-muted">
      {shortAge(Date.now() - chat.updatedAt, { nowBelowMinute: true })}
    </span>
  );
}

function RenameField({
  title,
  onDone,
}: {
  title: string;
  onDone: (title: string | null | undefined) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const finished = useRef(false);
  useEffect(() => {
    input.current?.focus();
    input.current?.select();
  }, []);
  const finish = (value: string | null | undefined) => {
    if (finished.current) return;
    finished.current = true;
    onDone(value);
  };
  return (
    <input
      ref={input}
      aria-label="Chat name"
      defaultValue={title}
      maxLength={160}
      onKeyDown={(event) => {
        if (event.key === "Enter") finish(event.currentTarget.value);
        else if (event.key === "Escape") finish(undefined);
        else return;
        event.preventDefault();
        event.stopPropagation();
      }}
      onBlur={(event) => finish(event.currentTarget.value)}
      className="-mx-1 min-w-0 rounded-md bg-background px-1 text-ui-13p5 leading-[18px] font-medium text-foreground outline-none ring-1 ring-ring"
    />
  );
}

interface ChatRowProps {
  row: Extract<ListRow, { kind: "chat" }>;
  density: Density;
  pending: boolean;
  disabled: boolean;
  renaming: boolean;
  actions: ChatListActions;
  onRename: () => void;
  onRenamed: (title: string | null | undefined) => void;
  onDelete: () => void;
}

function ChatRowView({
  row,
  density,
  pending,
  disabled,
  renaming,
  actions,
  onRename,
  onRenamed,
  onDelete,
}: ChatRowProps) {
  const { chat, nested, threaded } = row;
  const running = chat.status.kind === "running";
  const { wantGit } = actions;
  useEffect(() => {
    if (!chat.open && chat.cwd) wantGit(chat.id, running);
  }, [wantGit, chat.id, chat.open, chat.cwd, running]);
  const renameAsked = useRef(false);
  const [kind, label] = statusGlyph[chat.status.kind];
  const compact = density === "compact";
  const title = renaming ? (
    <RenameField title={chat.title} onDone={onRenamed} />
  ) : (
    <span
      className={cn(
        "min-w-0 truncate text-ui-13p5 leading-[18px] font-medium",
        chat.archived ? "text-coding-sidebar-muted" : "text-foreground",
        compact && "flex-1",
      )}
    >
      {chat.title}
      {chat.archived && <span className="sr-only">, archived</span>}
    </span>
  );
  const body = (
    <>
      {compact ? (
        <StatusIcon kind={kind} label={label} />
      ) : (
        <span className="grid h-[18px] place-items-center">
          <StatusIcon kind={kind} label={label} />
        </span>
      )}
      {compact ? (
        title
      ) : (
        <span className="flex min-w-0 flex-col gap-0.5">
          {title}
          {chat.secondLine && (
            <span className="flex h-4 min-w-0 items-center gap-1.5 overflow-hidden whitespace-nowrap text-ui-11p5 text-coding-sidebar-muted">
              <SecondLineView line={chat.secondLine} />
            </span>
          )}
        </span>
      )}
      <Trailing chat={chat} pending={pending} />
      {threaded && (
        <span
          aria-hidden={true}
          className={cn(
            "absolute -bottom-px w-[1.5px]",
            THREAD,
            threadLeft(nested),
            compact ? "top-[27px]" : "top-[28px]",
          )}
        />
      )}
    </>
  );
  const shape = cn(
    "relative w-full pr-2.5 text-left font-heading",
    nested ? "pl-7" : "pl-3",
    compact
      ? "flex h-[30px] items-center gap-[9px] rounded-full"
      : "grid grid-cols-[16px_minmax(0,1fr)_auto] gap-x-[9px] rounded-xl py-[7px]",
    chat.open && "bg-nav-surface-hover",
  );

  const groups: ReactNode[][] = [
    [
      <MenuItem
        key="rename"
        hint="F2"
        onSelect={() => {
          renameAsked.current = true;
        }}
      >
        Rename
      </MenuItem>,
      <MenuItem
        key="pin"
        onSelect={() => actions.setPinned(chat, !chat.pinned)}
      >
        {chat.pinned ? "Unpin" : "Pin to top"}
      </MenuItem>,
      <MenuItem
        key="unread"
        onSelect={() => actions.markUnread(chat, !chat.unread)}
      >
        {chat.unread ? "Mark as read" : "Mark as unread"}
      </MenuItem>,
    ],
    [
      chat.branch && (
        <MenuItem
          key="branch"
          onSelect={() => chat.branch && actions.copyBranch(chat.branch)}
        >
          Copy branch name
        </MenuItem>
      ),
      chat.cwd && actions.openFolder && (
        <MenuItem
          key="folder"
          onSelect={() => chat.cwd && actions.openFolder?.(chat.cwd)}
        >
          Open folder
        </MenuItem>
      ),
    ].filter(Boolean),
    [
      <MenuItem
        key="archive"
        onSelect={() => actions.setArchived(chat, !chat.archived)}
      >
        {chat.archived ? "Unarchive" : "Archive"}
      </MenuItem>,
      actions.deleteChat && (
        <MenuItem key="delete" destructive={true} onSelect={onDelete}>
          Delete chat…
        </MenuItem>
      ),
    ].filter(Boolean),
  ];

  return (
    <ContextMenu>
      <ContextMenuTrigger asChild={true} disabled={renaming}>
        {renaming ? (
          <div className={shape}>{body}</div>
        ) : (
          <button
            type="button"
            data-conversation-id={chat.id}
            aria-current={chat.open ? "true" : undefined}
            aria-busy={pending || undefined}
            disabled={disabled}
            title={chat.cwd ?? undefined}
            onClick={() => actions.open(chat)}
            onKeyDown={(event) => {
              if (event.key !== "F2") return;
              event.preventDefault();
              onRename();
            }}
            className={cn(shape, ROW_HOVER, FOCUS, "disabled:cursor-default")}
          >
            {body}
          </button>
        )}
      </ContextMenuTrigger>
      <ContextMenuContent
        aria-label="Chat actions"
        className="w-60 rounded-[14px] border border-black/6 p-1.5 font-heading shadow-[var(--popup-shadow)] ring-0 dark:border-white/6"
        // The menu holds focus while open, so renaming starts once it has closed.
        onCloseAutoFocus={(event) => {
          if (!renameAsked.current) return;
          renameAsked.current = false;
          event.preventDefault();
          onRename();
        }}
      >
        <div className="flex flex-col gap-2">
          {groups
            .filter((items) => items.length)
            .map((items, index) => (
              // biome-ignore lint/suspicious/noArrayIndexKey: the groups are fixed and never reorder.
              <ContextMenuGroup key={index} className="flex flex-col">
                {items}
              </ContextMenuGroup>
            ))}
        </div>
      </ContextMenuContent>
    </ContextMenu>
  );
}

function MenuItem({
  children,
  hint,
  destructive = false,
  onSelect,
}: {
  children: ReactNode;
  hint?: string;
  destructive?: boolean;
  onSelect: () => void;
}) {
  return (
    <ContextMenuItem
      onSelect={onSelect}
      className={cn(
        "h-[30px] gap-2.5 rounded-lg px-2.5 py-0 text-ui-13 font-medium focus:bg-secondary",
        destructive
          ? "text-coding-destructive focus:text-coding-destructive"
          : "text-secondary-foreground focus:text-secondary-foreground",
      )}
    >
      <span className="flex-1">{children}</span>
      {hint && (
        <span className="font-mono text-ui-11 text-muted-foreground">
          {hint}
        </span>
      )}
    </ContextMenuItem>
  );
}

function SubagentGlyph({ subagent }: { subagent: SubagentRow }) {
  switch (subagent.status) {
    case "waiting":
      return (
        <span
          role="img"
          aria-label="Needs you"
          className="size-[7px] rounded-full bg-coding-amber"
        />
      );
    case "running":
      return (
        <LoaderCircle
          aria-label="Working"
          className="size-3 animate-spin text-nav-fg"
          strokeWidth={2.5}
        />
      );
    case "unknown":
      return (
        <span
          role="img"
          aria-label="State unknown"
          className="size-[7px] rounded-full border-[1.5px] border-coding-hollow"
        />
      );
  }
}

/** The thread into a subagent row: on through it, or bending into the last one. */
function Thread({ nested, last }: { nested: boolean; last: boolean }) {
  const left = threadLeft(nested);
  return last ? (
    <span
      aria-hidden={true}
      className={cn(
        "absolute top-0 h-[13.75px] w-2.5 rounded-bl-[7px] border-b-[1.5px] border-l-[1.5px]",
        THREAD_BORDER,
        left,
      )}
    />
  ) : (
    <>
      <span
        aria-hidden={true}
        className={cn("absolute top-0 -bottom-px w-[1.5px]", THREAD, left)}
      />
      <span
        aria-hidden={true}
        className={cn(
          "absolute top-[12.25px] h-[1.5px] w-[11px]",
          THREAD,
          left,
        )}
      />
    </>
  );
}

const SUBAGENT_ROW = cn(
  "relative flex h-[26px] w-full items-center gap-2 rounded-lg pr-2.5 text-left font-heading",
  ROW_HOVER,
  FOCUS,
);

function SubagentRowView({
  row,
  density,
  actions,
}: {
  row: Extract<ListRow, { kind: "subagent" }>;
  density: Density;
  actions: ChatListActions;
}) {
  const { subagent, nested } = row;
  const waiting = subagent.status === "waiting";
  const running = useElapsed(
    subagent.status === "running" ? subagent.elapsedMs : null,
    true,
  );
  const elapsed = running === null ? null : shortDuration(running);
  const trailing =
    density === "compact" && waiting
      ? subagent.wait
        ? shortNeed[subagent.wait]
        : null
      : elapsed;
  return (
    <button
      type="button"
      onClick={() => actions.openSubagent(row.chat, subagent)}
      className={cn(SUBAGENT_ROW, nested ? "pl-[54px]" : "pl-[38px]")}
    >
      <Thread nested={nested} last={row.last} />
      <span className="grid size-3 shrink-0 place-items-center">
        <SubagentGlyph subagent={subagent} />
      </span>
      <span
        className={cn(
          "min-w-0 truncate text-ui-12p5 font-medium",
          density === "compact" ? "flex-1" : "max-w-[55%] shrink-0",
          waiting ? "text-coding-amber-text" : "text-nav-fg",
        )}
      >
        {density === "compact" ? agentTitle(subagent) : subagent.name}
      </span>
      {density === "comfortable" && (
        <span
          className={cn(
            "min-w-0 flex-1 truncate text-ui-12",
            waiting ? "text-coding-amber-text" : "text-coding-sidebar-muted",
          )}
        >
          {waiting
            ? subagentNeedText(subagent.wait)
            : agentLine(subagent)}
        </span>
      )}
      {trailing && (
        <span
          className={cn(
            "text-ui-11",
            waiting ? "text-coding-amber-text" : "text-nav-fg-muted",
          )}
        >
          {trailing}
        </span>
      )}
    </button>
  );
}

function FinishedRowView({
  row,
  actions,
}: {
  row: Extract<ListRow, { kind: "finished" }>;
  actions: ChatListActions;
}) {
  return (
    <button
      type="button"
      onClick={() => actions.openFinishedSubagents(row.chat)}
      className={cn(SUBAGENT_ROW, row.nested ? "pl-[54px]" : "pl-[38px]")}
    >
      <Thread nested={row.nested} last={true} />
      <span className="grid size-3 shrink-0 place-items-center">
        <Check
          aria-hidden={true}
          className="size-3 text-primary"
          strokeWidth={2.75}
        />
      </span>
      <span className="min-w-0 flex-1 truncate text-ui-12p5 text-coding-sidebar-muted">
        <span className="sr-only">Subagents: </span>
        {row.ended.map(({ count, word }) => `${count} ${word}`).join(" · ")}
      </span>
    </button>
  );
}

function ProjectRowView({
  project,
  actions,
}: {
  project: ProjectGroup;
  actions: ChatListActions;
}) {
  const Chevron = project.collapsed ? ChevronRight : ChevronDown;
  return (
    <button
      type="button"
      aria-expanded={!project.collapsed}
      title={project.path}
      onClick={() => actions.toggleProject(project.path)}
      className={cn(
        "flex h-[30px] w-full items-center gap-[7px] rounded-full px-2.5 text-left font-heading text-ui-13 font-semibold text-nav-fg",
        ROW_HOVER,
        FOCUS,
      )}
    >
      <Chevron
        aria-hidden={true}
        className="size-3 shrink-0 text-nav-icon-idle"
        strokeWidth={2}
      />
      <Folder
        aria-hidden={true}
        className="size-3.5 shrink-0 text-coding-sidebar-muted"
        strokeWidth={1.75}
      />
      <span className="min-w-0 flex-1 truncate">{project.name}</span>
      {project.needsYou && (
        <span
          role="img"
          aria-label="Needs you"
          className="size-1.5 shrink-0 rounded-full bg-coding-amber"
        />
      )}
      <span className="text-ui-11p5 font-medium text-nav-fg-muted">
        <span className="sr-only">, </span>
        {project.count}
        <span className="sr-only">
          {project.count === 1 ? " chat" : " chats"}
        </span>
      </span>
    </button>
  );
}

/** Every section of the Coding chat list with its header; `actions` go on the first header. */
export function ChatList({
  sections,
  density,
  actions,
  headerActions,
  notice,
  pendingId,
  disabled,
}: {
  sections: SidebarSection[];
  density: Density;
  actions: ChatListActions;
  headerActions: ReactNode;
  /** Shown under the first header: an error or the empty state. */
  notice: ReactNode;
  pendingId: string | null;
  disabled: boolean;
}) {
  const root = useRef<HTMLDivElement>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<ChatRow | null>(null);

  const renamed = (chat: ChatRow, title: string | null | undefined) => {
    setRenaming(null);
    const name = title?.trim();
    if (title !== undefined && name !== chat.title)
      actions.rename(chat, name || null);
    requestAnimationFrame(() =>
      root.current
        ?.querySelector<HTMLElement>(
          `[data-conversation-id="${CSS.escape(chat.id)}"]`,
        )
        ?.focus(),
    );
  };

  const renderRow = (row: ListRow, index: number) => {
    switch (row.kind) {
      case "project":
        return (
          <li key={row.id} className={cn(index > 0 && "mt-[3px]")}>
            <ProjectRowView project={row.project} actions={actions} />
          </li>
        );
      case "chat":
        return (
          <li key={row.id}>
            <ChatRowView
              row={row}
              density={density}
              pending={row.chat.id === pendingId}
              disabled={disabled}
              renaming={renaming === row.chat.id}
              actions={actions}
              onRename={() => setRenaming(row.chat.id)}
              onRenamed={(title) => renamed(row.chat, title)}
              onDelete={() => setDeleting(row.chat)}
            />
          </li>
        );
      case "subagent":
        return (
          <li key={row.id}>
            <SubagentRowView row={row} density={density} actions={actions} />
          </li>
        );
      case "finished":
        return (
          <li key={row.id}>
            <FinishedRowView row={row} actions={actions} />
          </li>
        );
    }
  };

  const shown = sections.length
    ? sections
    : [{ kind: "chats", chats: [] } as SidebarSection];
  return (
    <div ref={root}>
      {shown.map((section, index) => {
        const rows = sectionRows(section);
        const order = new Map(rows.map((row, position) => [row.id, position]));
        return (
          <div key={sectionLabel(section)}>
            <SectionHeader label={sectionLabel(section)} first={index === 0}>
              {index === 0 && headerActions}
            </SectionHeader>
            {index === 0 && notice}
            {rows.length > 0 && (
              <ul className="flex flex-col gap-px">
                <ProgressiveRows
                  items={rows}
                  pageSize={PAGE_SIZE}
                  renderItem={(row) => renderRow(row, order.get(row.id) ?? 0)}
                />
              </ul>
            )}
          </div>
        );
      })}
      {deleting && actions.deleteChat && (
        <DeleteChatDialog
          chat={deleting}
          worktree={deleting.worktree ? { branch: deleting.branch } : null}
          onDelete={actions.deleteChat}
          onClose={() => setDeleting(null)}
        />
      )}
    </div>
  );
}
