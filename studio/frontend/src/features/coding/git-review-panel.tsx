// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import {
  Check,
  ChevronDown,
  ChevronRight,
  FileDiff,
  GitBranch,
  GitBranchPlus,
  LoaderCircle,
} from "lucide-react";
import {
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type { CommitAction } from "./commit-actions";
import { CommitBox, type WriteFromDiff } from "./commit-box";
import { GitReviewDiff } from "./git-review-diff";
import {
  type GitCapabilities,
  type GitChanges,
  type GitComparison,
  type GitFile,
  type GitPatch,
  type GitWorkspace,
  type GitWorkspaceClient,
  addToChat,
  gitWorkspace,
  openGitWorkspace,
  writeCommitMessage,
} from "./git-workspace-api";
import { fileKey } from "./git-workspace-client";
import type { PanelHost, PanelView, PanelViewProps } from "./panel-controller";
import type { ReadState } from "./project-files";
import type { CodingConversation } from "./types";
import { IconButton } from "./ui";

const message = (error: unknown) =>
  error instanceof Error ? error.message : "Couldn’t read Git changes.";

/** The letter a changed file shows, its spoken name, and its colour. */
export const fileStatus: Record<
  GitFile["status"],
  { letter: string; label: string; tone: string }
> = {
  added: { letter: "A", label: "Added", tone: "text-coding-green-text" },
  untracked: { letter: "A", label: "New file", tone: "text-coding-green-text" },
  modified: { letter: "M", label: "Modified", tone: "text-coding-amber-text" },
  deleted: { letter: "D", label: "Deleted", tone: "text-coding-red-text" },
  renamed: { letter: "R", label: "Renamed", tone: "text-muted-foreground" },
  copied: { letter: "C", label: "Copied", tone: "text-muted-foreground" },
  type_changed: {
    letter: "T",
    label: "Type changed",
    tone: "text-muted-foreground",
  },
  conflicted: { letter: "!", label: "Conflict", tone: "text-coding-red-text" },
};

/** The comparison a checkout starts on: the task when Mimir made the worktree. */
export const defaultComparison = (workspace: GitWorkspace): GitComparison =>
  workspace.base ? "task" : "uncommitted";

const comparisons: Record<GitComparison, { label: string; empty: string }> = {
  task: {
    label: "Since the task started",
    empty: "No changes since the task started",
  },
  uncommitted: {
    label: "Uncommitted changes",
    empty: "Nothing to commit",
  },
};

/** What a panel needs from the host's Git reads. */
export interface GitSource {
  api: GitWorkspaceClient;
  workspace: GitWorkspace;
  /** The default comparison's listing, which the host reads for every surface. */
  changes: ReadState<GitChanges>;
  refreshKey: number;
  refresh: () => void;
  can: GitCapabilities | null;
  /** The commit action to offer first. */
  commit: CommitAction["id"] | null;
}

/** One comparison's changed files: the host's listing for the default, else read here while `active`. */
export function useGitChanges(
  git: GitSource,
  comparison: GitComparison,
  active: boolean,
) {
  const own = comparison !== defaultComparison(git.workspace);
  const [read, setRead] = useState<ReadState<GitChanges>>({ phase: "loading" });
  const { api, refreshKey } = git;
  // biome-ignore lint/correctness/useExhaustiveDependencies: refreshKey moves on each settled turn.
  useEffect(() => {
    if (!own || !active) return;
    let current = true;
    api
      .changes(comparison)
      .then((value) => {
        if (current) setRead({ phase: "ready", value });
      })
      .catch((reason) => {
        if (current) setRead({ phase: "failed", message: message(reason) });
      });
    return () => {
      current = false;
    };
  }, [own, active, api, comparison, refreshKey]);
  const base = own ? read : git.changes;
  return {
    changes: base.phase === "ready" ? base.value : null,
    error: base.phase === "failed" ? base.message : "",
  };
}

function NewWorktree({
  conversation,
  workspace,
}: { conversation: CodingConversation; workspace: GitWorkspace }) {
  const inputId = useId();
  const [open, setOpen] = useState(false);
  const [id, setId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!workspace.head) return null;
  return (
    <Popover
      open={open}
      onOpenChange={(value) => {
        if (!busy) {
          setOpen(value);
          setError("");
        }
      }}
    >
      <PopoverTrigger asChild>
        <IconButton label="New worktree" size="sm" title="New worktree">
          <GitBranchPlus strokeWidth={1.75} />
        </IconButton>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        sideOffset={7}
        className="unsloth-plus-menu gap-3"
      >
        <form
          className="grid gap-3"
          onSubmit={async (e) => {
            e.preventDefault();
            if (busy) return;
            setBusy(true);
            setError("");
            try {
              await openGitWorkspace(conversation, id);
              setOpen(false);
            } catch (reason) {
              setError(message(reason));
            } finally {
              setBusy(false);
            }
          }}
        >
          <h3 className="text-sm font-medium">New worktree</h3>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Start a conversation from{" "}
            <strong className="font-medium text-foreground">
              {workspace.branch || workspace.head.slice(0, 7)}
            </strong>
            . Local edits stay in this checkout.
          </p>
          <label htmlFor={inputId} className="grid gap-1.5 text-xs font-medium">
            Worktree name
            <Input
              id={inputId}
              value={id}
              onChange={(e) => setId(e.target.value)}
              placeholder="fix-parser"
              pattern="[a-z0-9][a-z0-9\-]{0,63}"
              maxLength={64}
              required
              title="Lowercase letters, numbers and hyphens"
              disabled={busy}
            />
          </label>
          {error && (
            <p role="alert" className="text-xs text-destructive">
              {error}
            </p>
          )}
          <Button
            type="submit"
            size="sm"
            variant="dark"
            disabled={busy || !id.trim()}
          >
            {busy && <LoaderCircle className="animate-spin" />} Open worktree
          </Button>
        </form>
      </PopoverContent>
    </Popover>
  );
}

export function PatchView({
  patch,
  error,
  path,
  onReference,
  onRefresh,
}: {
  patch: GitPatch | null;
  error: string;
  path: string;
  onReference: ((reference: string, ask: boolean) => void) | null;
  onRefresh: () => void;
}) {
  if (error)
    return (
      <p role="alert" className="px-2 py-2 text-ui-12 text-destructive">
        {error}
      </p>
    );
  if (!patch)
    return (
      <output className="block px-2 py-2 text-ui-12 text-muted-foreground">
        Loading diff…
      </output>
    );
  if (patch.kind === "text")
    return (
      <GitReviewDiff
        key={patch.revision}
        path={path}
        text={patch.text}
        onReference={onReference}
        className="mt-1 mb-2"
      />
    );
  return (
    <p className="px-2 py-2 text-ui-12 text-muted-foreground">
      {
        {
          refresh_required:
            "This file changed. Refresh to see its current diff.",
          binary: "Binary file",
          too_large: "This diff is too large to show.",
          unchanged: "This file has no changes.",
        }[patch.kind]
      }
      {patch.kind === "refresh_required" && (
        <Button variant="ghost" size="xs" className="ml-1" onClick={onRefresh}>
          Refresh
        </Button>
      )}
    </p>
  );
}

/** One file's diff, read when its row opens. */
export function usePatch(
  api: GitWorkspaceClient | null,
  comparison: GitComparison,
  file: GitFile | null,
) {
  const [patch, setPatch] = useState<GitPatch | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!api || !file) return;
    let current = true;
    setPatch(null);
    setError("");
    api
      .patch(comparison, file)
      .then((result) => {
        if (current) setPatch(result);
      })
      .catch((reason) => {
        if (current) setError(message(reason));
      });
    return () => {
      current = false;
    };
  }, [api, comparison, file]);
  return { patch, error };
}

export function GitReviewPanel({
  git,
  visible,
  onReference,
  writeFromDiff,
  worktree,
}: {
  git: GitSource;
  visible: boolean;
  /** Null hides Add to chat and Ask. */
  onReference: ((reference: string, ask: boolean) => void) | null;
  /** Null hides the write-from-diff button. */
  writeFromDiff: WriteFromDiff | null;
  worktree: ReactNode;
}) {
  const { api, workspace, refresh, can } = git;
  const [comparison, setComparison] = useState(defaultComparison(workspace));
  const { changes, error } = useGitChanges(git, comparison, visible);
  const [selected, setSelected] = useState<string | null | undefined>(
    undefined,
  );
  const firstFile = changes?.files[0];
  const key =
    selected === undefined && firstFile ? fileKey(firstFile) : selected;
  const file = changes?.files.find((item) => fileKey(item) === key) ?? null;
  const { patch, error: patchError } = usePatch(api, comparison, file);
  const branch = workspace.branch ?? workspace.head?.slice(0, 8);
  // Commit stages everything, so the listing is the commit only when no task commit exists yet.
  const allInCommit =
    can?.commit &&
    (comparison === "uncommitted" || workspace.head === workspace.base);
  return (
    <div
      className="flex min-h-0 min-w-0 flex-1 flex-col bg-coding-panel text-foreground"
      data-testid="git-review-panel"
    >
      <div className="flex flex-col gap-1.5 pt-3.5 pr-3 pb-1.5 pl-4">
        <div className="flex min-w-0 items-center gap-2 text-ui-12p5">
          <GitBranch
            className="size-3.5 shrink-0 text-muted-foreground"
            strokeWidth={1.75}
            aria-hidden
          />
          {branch && (
            <span className="min-w-0 truncate font-mono text-ui-12 font-medium">
              {branch}
            </span>
          )}
          {workspace.base_branch && (
            <>
              <span className="shrink-0 text-muted-foreground">into</span>
              <span className="min-w-0 truncate font-mono text-ui-12 text-nav-fg">
                {workspace.base_branch}
              </span>
            </>
          )}
          <span className="ml-auto flex shrink-0 items-center gap-1">
            {workspace.base && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button
                    type="button"
                    aria-label={`Compare: ${comparisons[comparison].label}`}
                    className="flex h-6.5 items-center gap-1.25 rounded-full bg-secondary px-2.5 font-heading text-ui-12 font-medium text-secondary-foreground hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {comparisons[comparison].label}
                    <ChevronDown className="size-3" aria-hidden />
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="unsloth-plus-menu">
                  {(Object.keys(comparisons) as GitComparison[]).map(
                    (value) => (
                      <DropdownMenuItem
                        key={value}
                        onSelect={() => {
                          setComparison(value);
                          setSelected(undefined);
                        }}
                        className="gap-2"
                      >
                        {comparisons[value].label}
                        {value === comparison && (
                          <Check className="ml-auto size-3.5" aria-hidden />
                        )}
                      </DropdownMenuItem>
                    ),
                  )}
                </DropdownMenuContent>
              </DropdownMenu>
            )}
            {worktree}
          </span>
        </div>
        {changes && changes.total > 0 && (
          <div className="flex items-center gap-2 text-ui-12p5 text-muted-foreground">
            <span>
              {changes.total} {changes.total === 1 ? "file" : "files"}
            </span>
            {!!changes.additions && (
              <span className="font-mono text-ui-12 text-coding-green-text">
                +{changes.additions}
              </span>
            )}
            {!!changes.deletions && (
              <span className="font-mono text-ui-12 text-coding-red-text">
                −{changes.deletions}
              </span>
            )}
            {allInCommit && <span>· all of it goes into the commit</span>}
          </div>
        )}
      </div>
      <div className="flex min-h-0 flex-1 flex-col overflow-auto overscroll-contain px-2 py-1">
        {error ? (
          <div role="alert" className="p-2 text-ui-12 text-destructive">
            {error}
          </div>
        ) : !changes ? (
          <output className="flex items-center gap-2 p-2 text-ui-12 text-muted-foreground">
            <LoaderCircle className="size-3 animate-spin" />
            Reading changes…
          </output>
        ) : changes.total === 0 ? (
          <div className="flex min-h-32 flex-1 flex-col items-center justify-center gap-2 pb-6 text-center">
            <Check className="size-5 text-muted-foreground" />
            <p className="text-sm text-muted-foreground">
              {comparisons[comparison].empty}
            </p>
          </div>
        ) : (
          changes.files.map((item) => {
            const id = fileKey(item);
            const expanded = id === key;
            const slash = item.path.lastIndexOf("/");
            const status = fileStatus[item.status];
            return (
              <div key={id} className="min-w-0">
                <button
                  type="button"
                  aria-expanded={expanded}
                  title={
                    item.old_path
                      ? `${item.old_path} → ${item.path}`
                      : item.path
                  }
                  onClick={() => setSelected(expanded ? null : id)}
                  className={cn(
                    "flex h-8 w-full min-w-0 items-center gap-2.25 rounded-lg px-2 text-left text-ui-13 transition-colors hover:bg-[var(--panel-input-surface)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                    expanded && "bg-[var(--panel-input-surface)]",
                  )}
                >
                  <span className="grid w-3 shrink-0 place-items-center text-muted-foreground">
                    {expanded ? (
                      <ChevronDown className="size-3" aria-hidden />
                    ) : (
                      <ChevronRight className="size-3" aria-hidden />
                    )}
                  </span>
                  <span
                    title={status.label}
                    className={cn(
                      "w-3.5 shrink-0 font-mono text-ui-11 font-semibold",
                      status.tone,
                    )}
                  >
                    <span aria-hidden>{status.letter}</span>
                    <span className="sr-only">{status.label}</span>
                  </span>
                  <span className="shrink-0 truncate font-medium">
                    {item.path.slice(slash + 1)}
                  </span>
                  <span className="min-w-0 flex-1 truncate text-ui-12 text-muted-foreground">
                    {slash >= 0 ? item.path.slice(0, slash) : ""}
                  </span>
                  {!!item.additions && (
                    <span className="shrink-0 font-mono text-ui-11p5 text-coding-green-text">
                      +{item.additions}
                    </span>
                  )}
                  <span className="w-7 shrink-0 font-mono text-ui-11p5 text-coding-red-text">
                    {item.deletions ? `−${item.deletions}` : ""}
                  </span>
                </button>
                {expanded && (
                  <PatchView
                    patch={patch}
                    error={patchError}
                    path={item.path}
                    onReference={onReference}
                    onRefresh={refresh}
                  />
                )}
              </div>
            );
          })
        )}
      </div>
      <CommitBox
        api={api}
        can={can}
        first={git.commit}
        writeFromDiff={writeFromDiff}
        comparison={comparison}
        onDone={refresh}
      />
    </div>
  );
}

/** The host's Git reads as a panel sees them; null without a Git checkout. */
export function gitSource(host: PanelHost): GitSource | null {
  if (!host.conversation || !host.git) return null;
  return {
    api: gitWorkspace(host.conversation),
    workspace: host.git.workspace,
    changes: host.git.changes,
    refreshKey: host.git.refreshKey,
    refresh: host.panel.refreshGit,
    can: host.git.can,
    commit: host.git.commit,
  };
}

const noRun = () => () => {};
const noState = () => null;

function ChangesBody({ host, active }: PanelViewProps<"changes">) {
  const state = useSyncExternalStore(
    host.run?.subscribe ?? noRun,
    host.run?.getSnapshot ?? noState,
  );
  const [unavailable, setUnavailable] = useState<string | null>(null);
  const git = gitSource(host);
  const conversation = host.conversation;
  if (!git || !conversation) return null;
  const configuration = state?.native?.configuration;
  // A local model drafts the message; refused mid-turn, so the button waits for the turn to end.
  const canWrite =
    configuration?.provider === "studio-local" &&
    configuration.model !== unavailable &&
    state?.native?.active_request === null;
  return (
    <GitReviewPanel
      git={git}
      visible={active}
      onReference={(reference, ask) => addToChat(conversation, reference, ask)}
      writeFromDiff={
        canWrite
          ? async (comparison, signal) => {
              const reply = await writeCommitMessage(
                conversation,
                comparison,
                signal,
              );
              if (reply.status === "unavailable")
                setUnavailable(configuration.model);
              return reply;
            }
          : null
      }
      worktree={
        <NewWorktree conversation={conversation} workspace={git.workspace} />
      }
    />
  );
}

export const changesPanel: PanelView<"changes"> = {
  title: () => "Changes",
  icon: () => <FileDiff className="size-3.5 shrink-0" />,
  keepMounted: true,
  Body: ChangesBody,
};
