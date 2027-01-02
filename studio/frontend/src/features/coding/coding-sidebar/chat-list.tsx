// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SidebarGroupLabel } from "@/components/ui/sidebar";
import { ProgressiveRows } from "@/components/progressive-rows";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuGroup,
  ContextMenuItem,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import { DropdownMenuGroup, DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import { cn } from "@/lib/utils";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Folder,
  GitBranch,
  LoaderCircle,
  MoreVertical,
  Pin,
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
  wantGit?(id: string, running: boolean): void;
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
  nested ? "left-[calc(35.25px*var(--ui-space-scale,1))]" : "left-[calc(19.25px*var(--ui-space-scale,1))]";

function SectionHeader({
  label,
  headerInset,
  children,
}: {
  label: string;
  headerInset: string | null;
  children?: ReactNode;
}) {
  return (
    <SidebarGroupLabel
      className={cn(
        "sidebar-sticky-label sidebar-sticky-label-following group/sidebar-header gap-1",
        headerInset,
        "justify-between",
      )}
    >
      <h3 className="font-heading">{label}</h3>
      {children && <div className="flex gap-0.5">{children}</div>}
    </SidebarGroupLabel>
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
                className="size-[calc(11px*var(--ui-space-scale,1))] shrink-0"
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
    <span className="text-ui-11p5 leading-ui-18 text-coding-sidebar-muted">
      {shortAge(Date.now() - chat.updatedAt, { nowBelowMinute: true })}
    </span>
  );
}

function RenameField({
  title,
  onDone,
}: {
  title: string;
  onDone: (title: string | null | undefined, restore: boolean) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const finished = useRef(false);
  useEffect(() => {
    input.current?.focus();
    input.current?.select();
  }, []);
  const finish = (value: string | null | undefined, restore = true) => {
    if (finished.current) return;
    finished.current = true;
    onDone(value, restore);
  };
  return (
    <input
      ref={input}
      aria-label="Chat name"
      defaultValue={title}
      maxLength={160}
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing) return;
        if (event.key === "Enter") finish(event.currentTarget.value);
        else if (event.key === "Escape") finish(undefined);
        else return;
        event.preventDefault();
        event.stopPropagation();
      }}
      onBlur={(event) => finish(event.currentTarget.value, false)}
      className="-mx-1 min-w-0 rounded-md bg-background px-1 text-ui-13p5 leading-ui-18 font-medium text-foreground outline-none ring-1 ring-ring"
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
  onRenamed: (title: string | null | undefined, restore: boolean) => void;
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
    if (!chat.open && chat.cwd) wantGit?.(chat.id, running);
  }, [wantGit, chat.id, chat.open, chat.cwd, running]);
  const renameAsked = useRef(false);
  const [kind, label] = statusGlyph[chat.status.kind];
  const compact = density === "compact";
  const title = renaming ? (
    <RenameField title={chat.title} onDone={onRenamed} />
  ) : (
    <span
      className={cn(
        "min-w-0 truncate text-ui-13p5 leading-ui-18 font-medium",
        chat.archived ? "text-coding-sidebar-muted" : "text-foreground",
        compact && "flex-1",
      )}
    >
      {chat.pinned && <Pin aria-label="Pinned" className="mr-1 inline size-3 text-nav-fg-muted" />}
      {chat.title}
      {chat.archived && <span className="sr-only">, archived</span>}
    </span>
  );
  const body = (
    <>
      {compact ? (
        <StatusIcon kind={kind} label={label} />
      ) : (
        <span className="grid h-4.5 place-items-center">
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
      <span className="min-w-5 text-right leading-ui-18 opacity-[var(--age-opacity,1)] group-hover/code-row:opacity-0 pointer-coarse:!opacity-100">
        <Trailing chat={chat} pending={pending} />
      </span>
      {threaded && (
        <span
          aria-hidden={true}
          className={cn(
            "absolute -bottom-px w-[1.5px]",
            THREAD,
            threadLeft(nested),
            compact ? "top-[calc(27px*var(--ui-space-scale,1))]" : "top-7",
          )}
        />
      )}
    </>
  );
  const shape = cn(
    "relative w-full pr-2.5 text-left font-heading pointer-coarse:pr-8",
    nested ? "pl-7" : "pl-3",
    compact
      ? "flex h-7.5 items-center gap-[calc(9px*var(--ui-space-scale,1))] rounded-full"
      : "grid grid-cols-[calc(var(--spacing)*4)_minmax(0,1fr)_auto] gap-x-[calc(9px*var(--ui-space-scale,1))] rounded-xl py-[calc(7px*var(--ui-space-scale,1))]",
    chat.open && "coding-glass-on bg-nav-surface-hover",
  );

  const finishMenu = (event: Event) => {
    if (!renameAsked.current) return;
    renameAsked.current = false;
    event.preventDefault();
    onRename();
  };
  const menuClass = "unsloth-plus-menu sidebar-row-menu sidebar-menu w-52";
  const menu = (dropdown: boolean) => {
    const Group = dropdown ? DropdownMenuGroup : ContextMenuGroup;
    const Item = dropdown ? DropdownMenuItem : ContextMenuItem;
    return (
      <>
        <Group>
          <Item onSelect={() => { renameAsked.current = true; }}>
            <span className="flex-1">Rename</span>
            <span className="text-ui-11 text-muted-foreground">F2</span>
          </Item>
          <Item onSelect={() => actions.setPinned(chat, !chat.pinned)}>
            <span>{chat.pinned ? "Unpin" : "Pin to top"}</span>
          </Item>
          <Item onSelect={() => actions.markUnread(chat, !chat.unread)}>
            <span>{chat.unread ? "Mark as read" : "Mark as unread"}</span>
          </Item>
        </Group>
        {(chat.branch || (chat.cwd && actions.openFolder)) && (
          <Group>
            {chat.branch && (
              <Item onSelect={() => chat.branch && actions.copyBranch(chat.branch)}>
                <span>Copy branch name</span>
              </Item>
            )}
            {chat.cwd && actions.openFolder && (
              <Item onSelect={() => chat.cwd && actions.openFolder?.(chat.cwd)}>
                <span>Open folder</span>
              </Item>
            )}
          </Group>
        )}
        <Group>
          <Item onSelect={() => actions.setArchived(chat, !chat.archived)}>
            <span>{chat.archived ? "Unarchive" : "Archive"}</span>
          </Item>
          {actions.deleteChat && (
            <Item variant="destructive" onSelect={onDelete}>
              <span>Delete chat…</span>
            </Item>
          )}
        </Group>
      </>
    );
  };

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
            title={chat.cwd ? `${chat.title}\n${chat.cwd}` : chat.title}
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
      <ContextMenuContent aria-label="Chat actions" className={menuClass} onCloseAutoFocus={finishMenu}>
        {menu(false)}
      </ContextMenuContent>
      {!renaming && (
        <NonModalDropdownMenu
          align="end"
          sideOffset={0}
          className={menuClass}
          onCloseAutoFocus={finishMenu}
          trigger={(triggerRef) => (
            <button
              ref={triggerRef}
              type="button"
              disabled={disabled}
              aria-label={`Options for ${chat.title}`}
              className="sidebar-row-action sidebar-touch-reveal group-hover/code-row:pointer-events-auto group-hover/code-row:opacity-100 focus-visible:pointer-events-auto focus-visible:opacity-100"
            >
              <span className="sidebar-row-action-glyph">
                <MoreVertical className="size-icon" strokeWidth={1.75} />
              </span>
            </button>
          )}
        >
          {() => menu(true)}
        </NonModalDropdownMenu>
      )}
    </ContextMenu>
  );
}

function SubagentGlyph({ subagent }: { subagent: SubagentRow }) {
  switch (subagent.status) {
    case "waiting":
      return (
        <span
          role="img"
          aria-label="Needs you"
          className="size-[calc(7px*var(--ui-space-scale,1))] rounded-full bg-coding-amber"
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
          className="size-[calc(7px*var(--ui-space-scale,1))] rounded-full border-[1.5px] border-coding-hollow"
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
        "absolute top-0 h-[calc(13.75px*var(--ui-space-scale,1))] w-2.5 rounded-bl-[7px] border-b-[1.5px] border-l-[1.5px]",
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
          "absolute top-[calc(12.25px*var(--ui-space-scale,1))] h-[1.5px] w-[calc(11px*var(--ui-space-scale,1))]",
          THREAD,
          left,
        )}
      />
    </>
  );
}

const SUBAGENT_ROW = cn(
  "relative flex h-6.5 w-full items-center gap-2 rounded-lg pr-2.5 text-left font-heading",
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
  const reason = row.chat.status.kind === "waiting" ? row.chat.status.reasons[0] : null;
  const namedAbove = reason && reason.from !== "main" && reason.from.subagentId === subagent.id;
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
      className={cn(SUBAGENT_ROW, nested ? "pl-13.5" : "pl-9.5")}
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
          {waiting && !namedAbove ? subagentNeedText(subagent.wait) : agentLine(subagent)}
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
      className={cn(SUBAGENT_ROW, row.nested ? "pl-13.5" : "pl-9.5")}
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
        "flex h-7.5 w-full items-center gap-[calc(7px*var(--ui-space-scale,1))] rounded-full px-2.5 text-left font-heading text-ui-13 font-semibold text-nav-fg",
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

/** Every section of the Code chat list with its header; `actions` go on the first header. */
export function ChatList({
  headerInset = null,
  rowPadding,
  sections,
  density,
  actions,
  headerActions,
  notice,
  pendingId,
  disabled,
}: {
  headerInset?: string | null;
  rowPadding?: string;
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

  const focusChat = (id: string) =>
    root.current
      ?.querySelector<HTMLElement>(`[data-conversation-id="${CSS.escape(id)}"]`)
      ?.focus();

  const renamed = (chat: ChatRow, title: string | null | undefined, restore: boolean) => {
    setRenaming(null);
    const name = title?.trim();
    if (title !== undefined && name !== chat.title)
      actions.rename(chat, name || null);
    if (restore) requestAnimationFrame(() => focusChat(chat.id));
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
          <li
            key={row.id}
            className="group/code-row relative has-[.sidebar-row-action:focus-visible]:[--age-opacity:0] has-[.sidebar-row-action[data-state=open]]:[--age-opacity:0]"
          >
            <ChatRowView
              row={row}
              density={density}
              pending={row.chat.id === pendingId}
              disabled={disabled}
              renaming={renaming === row.chat.id}
              actions={actions}
              onRename={() => setRenaming(row.chat.id)}
              onRenamed={(title, restore) => renamed(row.chat, title, restore)}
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
          // The first header owns Display options. Keep it mounted while regrouping.
          <div key={index === 0 ? "primary" : sectionLabel(section)}>
            <SectionHeader label={sectionLabel(section)} headerInset={headerInset}>
              {index === 0 && headerActions}
            </SectionHeader>
            {index === 0 && notice && <div className={rowPadding}>{notice}</div>}
            {rows.length > 0 && (
              <ul className={cn("flex flex-col gap-px", rowPadding)}>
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
          worktree={actions.wantGit && deleting.worktree ? { branch: deleting.branch } : null}
          onDelete={actions.deleteChat}
          onClose={() => setDeleting(null)}
          onCloseFocus={() => focusChat(deleting.id)}
        />
      )}
    </div>
  );
}
