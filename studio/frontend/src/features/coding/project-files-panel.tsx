// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { languageDisplayName } from "@/components/assistant-ui/code-plugin";
import { attachmentTextLanguage } from "@/features/chat";
import { cn } from "@/lib/utils";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronsDownUp,
  CodeXml,
  Eye,
  EyeOff,
  FolderCode,
  LoaderCircle,
  PanelRightClose,
  PanelRightOpen,
  Search,
} from "lucide-react";
import {
  type RefObject,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  type GitSource,
  PatchView,
  defaultComparison,
  fileStatus,
  gitSource,
  usePatch,
} from "./git-review-panel";
import { changedLines, lineReference } from "./git-review-lines";
import { type GitFile, addToChat } from "./git-workspace-api";
import type { PanelView, PanelViewProps } from "./panel-controller";
import {
  type ProjectEntry,
  type ProjectFiles,
  changedTreeRows,
} from "./project-files";
import { ProjectFileIcon } from "./project-file-icons";
import { projectName } from "./project-name";
import { ProjectSource, type SourceSelection } from "./project-source";
import { IconButton, SegmentedToggle } from "./ui";
import { filesBeingWritten } from "./workspace-model";

const sizeText = (size: number) =>
  size < 1024
    ? `${size} B`
    : size < 1024 * 1024
      ? `${(size / 1024).toFixed(1)} KB`
      : `${(size / (1024 * 1024)).toFixed(1)} MB`;
const MAX_MARKDOWN_PREVIEW = 64 * 1024;
const NO_LINES: ReadonlySet<number> = new Set();

type TreeRow = { entry: ProjectEntry; depth: number };
type Scope = "all" | "changed";
type View = "file" | "diff";

/** A changed file can show its diff; a deleted one has only its diff. */
const viewsOf = (file: GitFile | null): View[] =>
  !file ? ["file"] : file.status === "deleted" ? ["diff"] : ["file", "diff"];

const ancestors = (path: string) =>
  path
    .split("/")
    .slice(0, -1)
    .map((_, index, parts) => parts.slice(0, index + 1).join("/"));

function ProjectTree({
  files,
  filter,
  query,
  onQuery,
  changed,
  writing,
}: {
  files: ProjectFiles;
  filter: RefObject<HTMLInputElement | null>;
  query: string;
  onQuery: (query: string) => void;
  /** Changed files by path; null when Git is unavailable. */
  changed: ReadonlyMap<string, GitFile> | null;
  writing: ReadonlySet<string>;
}) {
  const state = useSyncExternalStore(files.subscribe, files.getSnapshot);
  const viewport = useRef<HTMLDivElement>(null);
  const pendingFocus = useRef<number | null>(null);
  const [chosenScope, setScope] = useState<Scope>("all");
  const scope = changed ? chosenScope : "all";
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(new Set());
  const rows = useMemo(() => {
    if (scope === "changed" && changed) {
      const needle = query.trim().toLowerCase();
      return changedTreeRows(
        [...changed.keys()].filter((path) =>
          path.toLowerCase().includes(needle),
        ),
      ).filter(
        (row) => !ancestors(row.entry.path).some((dir) => collapsed.has(dir)),
      );
    }
    if (state.query)
      return state.search?.phase === "ready"
        ? state.search.value.entries.map((entry) => ({ entry, depth: 0 }))
        : [];
    const rows: TreeRow[] = [];
    const visit = (path: string, depth: number) => {
      const page = state.directories.get(path);
      if (page?.phase !== "ready") return;
      for (const entry of page.value.entries) {
        rows.push({ entry, depth });
        if (entry.kind === "directory" && state.expanded.has(entry.path))
          visit(entry.path, depth + 1);
      }
    };
    visit("", 0);
    return rows;
  }, [
    scope,
    changed,
    collapsed,
    query,
    state.directories,
    state.expanded,
    state.query,
    state.search,
  ]);
  const virtual = useVirtualizer({
    count: rows.length,
    getScrollElement: () => viewport.current,
    estimateSize: () => 28,
    overscan: 8,
  });
  const isOpen = (path: string) =>
    scope === "changed" ? !collapsed.has(path) : state.expanded.has(path);
  const openDirectory = (path: string) => {
    if (scope === "changed") {
      const next = new Set(collapsed);
      if (!next.delete(path)) next.add(path);
      setCollapsed(next);
    } else if (state.query) {
      onQuery("");
      void files.search("");
      void files.reveal(path, "directory");
    } else void files.toggleDirectory(path);
  };
  const root = state.directories.get("");
  const result = scope === "changed" ? null : state.query ? state.search : root;
  const failed = [...state.directories.values()].find(
    (page) => page.phase === "failed",
  );
  const busy = [...state.directories.values()].some(
    (page) => page.phase === "loading",
  );
  const truncated =
    scope === "all" &&
    (state.query
      ? state.search?.phase === "ready" && state.search.value.truncated
      : [...state.directories.values()].some(
          (page) => page.phase === "ready" && page.value.truncated,
        ));
  const selected = files.activeTab()?.path;
  return (
    <aside
      className="flex min-h-0 w-55 shrink-0 flex-col border-l border-[#f0f0ef] dark:border-coding-border"
      aria-label="Project files"
    >
      <div className="flex items-center gap-0.5 pt-2 pr-1.5 pb-1.5 pl-2">
        <div className="flex h-7.5 min-w-0 flex-1 items-center gap-1.5 rounded-full bg-[var(--panel-input-surface)] pr-2 pl-2.5 focus-within:ring-2 focus-within:ring-ring">
          <Search
            className="size-3.5 shrink-0 text-muted-foreground"
            aria-hidden
          />
          <input
            ref={filter}
            value={query}
            onChange={(event) => onQuery(event.target.value)}
            placeholder="Filter files"
            aria-label="Filter files"
            className="min-w-0 flex-1 bg-transparent font-heading text-ui-12p5 outline-none placeholder:text-muted-foreground"
          />
          {!query && (
            <kbd className="font-mono text-ui-11 text-[#8a8a88]">/</kbd>
          )}
        </div>
        {scope === "all" && (
          <IconButton
            label={state.hidden ? "Hide hidden files" : "Show hidden files"}
            title={state.hidden ? "Hide hidden files" : "Show hidden files"}
            size="sm"
            onClick={() => void files.toggleHidden()}
          >
            {state.hidden ? <Eye /> : <EyeOff />}
          </IconButton>
        )}
        <IconButton
          label="Collapse all folders"
          title="Collapse all folders"
          size="sm"
          onClick={() =>
            scope === "changed"
              ? setCollapsed(
                  new Set(
                    rows
                      .filter((row) => row.entry.kind === "directory")
                      .map((row) => row.entry.path),
                  ),
                )
              : files.collapse()
          }
        >
          <ChevronsDownUp />
        </IconButton>
      </div>
      {changed && (
        <div className="mx-2 mb-1.5">
          <SegmentedToggle
            label="Which files"
            value={scope}
            onChange={setScope}
            options={[
              { value: "all", label: "All" },
              { value: "changed", label: `Changed · ${changed.size}` },
            ]}
          />
        </div>
      )}
      <div
        ref={viewport}
        className="min-h-0 flex-1 overflow-auto pb-2"
        role="tree"
        aria-label="Project file tree"
        aria-busy={result?.phase === "loading" || busy}
      >
        {result?.phase === "loading" && !rows.length && (
          <div className="flex items-center gap-2 px-3 py-2 text-ui-12 text-muted-foreground">
            <LoaderCircle className="size-3 animate-spin" />
            Loading files…
          </div>
        )}
        {result?.phase === "failed" && (
          <div className="px-3 py-2 text-ui-12 text-destructive" role="alert">
            {result.message}
            <button
              type="button"
              className="mt-2 block underline"
              onClick={() =>
                void (state.query
                  ? files.search(state.query)
                  : files.directory("", true))
              }
            >
              Retry
            </button>
          </div>
        )}
        {(result?.phase === "ready" || scope === "changed") &&
          rows.length === 0 && (
            <p className="px-3 py-2 text-ui-12 text-muted-foreground">
              {query
                ? "No matching files"
                : scope === "changed"
                  ? "No changed files"
                  : "This folder is empty"}
            </p>
          )}
        <div className="relative" style={{ height: virtual.getTotalSize() }}>
          {virtual.getVirtualItems().map((item) => {
            const { entry, depth } = rows[item.index];
            const directory = entry.kind === "directory";
            const expanded = directory && isOpen(entry.path);
            const loading =
              scope === "all" &&
              state.directories.get(entry.path)?.phase === "loading";
            const change = changed?.get(entry.path);
            const status = change && fileStatus[change.status];
            const active = selected === entry.path;
            return (
              <button
                type="button"
                key={entry.path}
                ref={(node) => {
                  if (node && pendingFocus.current === item.index) {
                    pendingFocus.current = null;
                    node.focus({ preventScroll: true });
                  }
                }}
                role="treeitem"
                aria-level={depth + 1}
                aria-expanded={directory ? expanded : undefined}
                aria-selected={active}
                title={
                  entry.kind === "symlink"
                    ? `${entry.path} · symbolic links are not followed`
                    : entry.path
                }
                disabled={entry.kind !== "file" && !directory}
                onClick={() => {
                  if (directory) openDirectory(entry.path);
                  else void files.open(entry.path);
                }}
                onKeyDown={(event) => {
                  if (
                    directory &&
                    ((event.key === "ArrowRight" &&
                      (state.query || !expanded)) ||
                      (event.key === "ArrowLeft" && expanded))
                  ) {
                    event.preventDefault();
                    openDirectory(entry.path);
                  }
                  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                    event.preventDefault();
                    const step = event.key === "ArrowDown" ? 1 : -1;
                    let index = Math.max(
                      0,
                      Math.min(
                        rows.length - 1,
                        (pendingFocus.current ?? item.index) + step,
                      ),
                    );
                    while (
                      index >= 0 &&
                      index < rows.length &&
                      rows[index].entry.kind !== "file" &&
                      rows[index].entry.kind !== "directory"
                    )
                      index += step;
                    if (index < 0 || index >= rows.length) return;
                    pendingFocus.current = index;
                    virtual.scrollToIndex(index);
                    const target = viewport.current?.querySelector<HTMLElement>(
                      `[data-tree-index="${index}"]`,
                    );
                    if (target) {
                      pendingFocus.current = null;
                      target.focus({ preventScroll: true });
                    }
                  }
                }}
                data-tree-index={item.index}
                className={cn(
                  "absolute left-0 flex h-7 w-full min-w-0 items-center gap-1.5 pr-2.5 text-left text-ui-12p5 text-foreground outline-none hover:bg-foreground/5 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring disabled:opacity-50",
                  active && "bg-[#f0f0f0] font-semibold dark:bg-accent",
                )}
                style={{ top: item.start, paddingLeft: 8 + depth * 10 }}
              >
                <span className="flex w-2.75 shrink-0 items-center text-muted-foreground">
                  {loading ? (
                    <LoaderCircle className="size-2.75 animate-spin" />
                  ) : directory ? (
                    expanded ? (
                      <ChevronDown className="size-2.75" />
                    ) : (
                      <ChevronRight className="size-2.75" />
                    )
                  ) : null}
                </span>
                <ProjectFileIcon
                  path={entry.path}
                  kind={entry.kind}
                  expanded={expanded}
                />
                <span className="min-w-0 flex-1 truncate">
                  {state.query && scope === "all" ? entry.path : entry.name}
                </span>
                {writing.has(entry.path) && (
                  <span
                    title="The agent is writing this file"
                    className="size-1.5 shrink-0 animate-pulse rounded-full bg-primary"
                  >
                    <span className="sr-only">Being written</span>
                  </span>
                )}
                {status && (
                  <span
                    title={status.label}
                    className={cn(
                      "shrink-0 font-mono text-ui-10p5 font-medium",
                      status.tone,
                    )}
                  >
                    <span aria-hidden>{status.letter}</span>
                    <span className="sr-only">{status.label}</span>
                  </span>
                )}
              </button>
            );
          })}
        </div>
        {scope === "all" &&
          failed?.phase === "failed" &&
          result?.phase !== "failed" && (
            <p className="px-3 py-2 text-ui-12 text-destructive">
              {failed.message}
            </p>
          )}
        {truncated && (
          <p className="px-3 py-2 text-ui-11 text-muted-foreground">
            More files are available. Refine the filter to find them.
          </p>
        )}
      </div>
    </aside>
  );
}

export function ProjectFilesPanel({
  files,
  git,
  active,
  line,
  writing,
  onReference,
}: {
  files: ProjectFiles;
  git: GitSource | null;
  active: boolean;
  /** A line the open tab asks to reveal. */
  line: number | null;
  /** The files the agent is writing now, relative to the project. */
  writing: ReadonlySet<string>;
  /** Null hides Add to chat and Ask. */
  onReference: ((reference: string, ask: boolean) => void) | null;
}) {
  const state = useSyncExternalStore(files.subscribe, files.getSnapshot);
  const [query, setQuery] = useState(state.query);
  const [treeVisible, setTreeVisible] = useState(true);
  const filter = useRef<HTMLInputElement>(null);
  useEffect(() => {
    void files.directory("");
  }, [files]);
  useEffect(() => {
    const timer = setTimeout(() => void files.search(query), 150);
    return () => clearTimeout(timer);
  }, [files, query]);
  // A settled turn may have rewritten the open file and the tree.
  const seenTurn = useRef(git?.refreshKey);
  useEffect(() => {
    if (!active || git?.refreshKey === seenTurn.current) return;
    seenTurn.current = git?.refreshKey;
    if (files.activeTab()) void files.refresh();
    void files.refreshTree();
  }, [active, files, git?.refreshKey]);

  const comparison = git ? defaultComparison(git.workspace) : "uncommitted";
  const listing = git?.changes.phase === "ready" ? git.changes.value : null;
  const changed = useMemo(
    () =>
      listing ? new Map(listing.files.map((file) => [file.path, file])) : null,
    [listing],
  );
  const selected = files.activeTab();
  const change = (selected && changed?.get(selected.path)) ?? null;
  const { patch, error: patchError } = usePatch(
    git?.api ?? null,
    comparison,
    change,
  );
  const marks = useMemo(
    () =>
      change && patch?.kind === "text" ? changedLines(patch.text) : NO_LINES,
    [change, patch],
  );
  const views = viewsOf(change);
  const [chosenView, setView] = useState<View>("file");
  const view = views.includes(chosenView) ? chosenView : views[0];

  const read = files.activeDocument();
  const document = read?.phase === "ready" ? read.value : null;
  const sourceKey = selected
    ? `${selected.path}:${selected.position.offset}`
    : "";
  const [picked, setPicked] = useState<{
    key: string;
    lines: SourceSelection;
  } | null>(null);
  const selection = picked?.key === sourceKey ? picked.lines : null;

  const language = selected
    ? attachmentTextLanguage(selected.path, null)
    : null;
  const markdown = /\.(md|mdx|markdown)$/i.test(selected?.path ?? "");
  const canPreview =
    markdown &&
    document?.kind === "text" &&
    document.offset === 0 &&
    document.next_offset === null &&
    document.text.length <= MAX_MARKDOWN_PREVIEW;
  const preview = canPreview && selected?.mode !== "source";
  const focusFilter = () => {
    setTreeVisible(true);
    requestAnimationFrame(() => filter.current?.focus());
  };
  const slash = selected?.path.lastIndexOf("/") ?? -1;
  return (
    <div
      className="flex min-h-0 flex-1 flex-col bg-coding-panel"
      onKeyDown={(event) => {
        if (
          event.key === "/" &&
          !(
            event.target instanceof HTMLInputElement ||
            event.target instanceof HTMLTextAreaElement
          )
        ) {
          event.preventDefault();
          focusFilter();
        }
      }}
    >
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <div className="flex h-11 shrink-0 items-center gap-2 pr-1.5 pl-3.5">
            {selected && <ProjectFileIcon path={selected.path} />}
            <button
              type="button"
              title={
                selected
                  ? `Reveal ${selected.path} in the file tree`
                  : files.root
              }
              onClick={() => {
                if (selected) {
                  setTreeVisible(true);
                  setQuery("");
                  void files.reveal(selected.path);
                }
              }}
              className="min-w-0 flex-1 truncate rounded-sm text-left text-ui-12p5 text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {selected ? (
                <>
                  {selected.path
                    .slice(0, Math.max(slash, 0))
                    .split("/")
                    .filter(Boolean)
                    .map((part) => `${part} / `)
                    .join("")}
                  <span className="font-semibold text-foreground">
                    {selected.path.slice(slash + 1)}
                  </span>
                </>
              ) : (
                projectName(files.root)
              )}
            </button>
            {markdown && view === "file" && canPreview && (
              <IconButton
                label={preview ? "Show Markdown source" : "Preview Markdown"}
                title={preview ? "Show Markdown source" : "Preview Markdown"}
                onClick={() => files.setMode(preview ? "source" : "preview")}
              >
                {preview ? <CodeXml /> : <Eye />}
              </IconButton>
            )}
            {views.length > 1 && (
              <SegmentedToggle
                label="View"
                size="sm"
                value={view}
                onChange={setView}
                options={[
                  { value: "file", label: "File" },
                  { value: "diff", label: "Diff" },
                ]}
              />
            )}
            <IconButton
              label={treeVisible ? "Hide file tree" : "Show file tree"}
              title={treeVisible ? "Hide file tree" : "Show file tree"}
              onClick={() => setTreeVisible((visible) => !visible)}
            >
              {treeVisible ? (
                <PanelRightClose strokeWidth={1.75} />
              ) : (
                <PanelRightOpen strokeWidth={1.75} />
              )}
            </IconButton>
          </div>
          {!selected && (
            <div className="m-auto px-6 text-center text-sm text-muted-foreground">
              Select a file to preview it.
            </div>
          )}
          {selected && view === "diff" && (
            <div className="min-h-0 flex-1 overflow-auto px-2 pb-2">
              <PatchView
                patch={patch}
                error={patchError}
                path={selected.path}
                onReference={onReference}
                onRefresh={() => git?.refresh()}
              />
            </div>
          )}
          {view === "file" && read?.phase === "loading" && (
            <div className="m-auto flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              Opening file…
            </div>
          )}
          {view === "file" && read?.phase === "failed" && (
            <div
              className="m-auto max-w-sm space-y-3 p-5 text-center text-sm"
              role="alert"
            >
              <p>{read.message}</p>
              <button
                type="button"
                className="text-muted-foreground underline"
                onClick={() => void files.refresh()}
              >
                Reload file
              </button>
            </div>
          )}
          {view === "file" && document && document.kind !== "text" && (
            <p className="m-auto max-w-sm px-6 text-center text-sm text-muted-foreground">
              {document.kind === "binary"
                ? "This binary file has no text preview."
                : "This file encoding is not supported."}
            </p>
          )}
          {view === "file" &&
            document?.kind === "text" &&
            selected &&
            (preview ? (
              <div className="min-h-0 flex-1 overflow-auto px-7 py-6">
                <MarkdownPreview
                  markdown={document.text}
                  defer
                  className="max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 text-sm leading-relaxed"
                />
              </div>
            ) : (
              <ProjectSource
                key={sourceKey}
                text={document.text}
                language={language}
                firstLine={selected.position.firstLine}
                changed={marks}
                selection={selection}
                onSelect={(lines) =>
                  setPicked(lines && { key: sourceKey, lines })
                }
                reveal={line}
                onReference={
                  onReference &&
                  ((lines, ask) =>
                    onReference(
                      lineReference(selected.path, {
                        side: "new",
                        start: lines.start,
                        end: lines.end,
                      }),
                      ask,
                    ))
                }
              />
            ))}
          {document && selected && (
            <footer className="flex h-7.5 shrink-0 items-center gap-2 px-3.5 text-ui-11p5 text-muted-foreground">
              <span>
                {language
                  ? languageDisplayName(language)
                  : document.kind === "text"
                    ? "Text"
                    : "File"}
              </span>
              <span aria-hidden>·</span>
              {document.kind === "text" && (
                <>
                  <span>
                    {document.text.split("\n").length.toLocaleString()}{" "}
                    {document.offset > 0 || document.next_offset !== null
                      ? "lines shown"
                      : "lines"}
                  </span>
                  <span aria-hidden>·</span>
                </>
              )}
              <span>{sizeText(document.size)}</span>
              <span className="flex-1" />
              {selection && view === "file" && (
                <output className="text-nav-fg">
                  {selection.start === selection.end
                    ? `Line ${selection.start} selected`
                    : `${selection.start}–${selection.end} selected`}
                </output>
              )}
              {(document.offset > 0 || document.next_offset !== null) && (
                <>
                  <span>
                    {sizeText(document.offset)}–
                    {sizeText(document.next_offset ?? document.size)}
                  </span>
                  {selected.previous.length > 0 && (
                    <IconButton
                      label="Previous file section"
                      size="sm"
                      onClick={() => void files.previous()}
                    >
                      <ChevronLeft />
                    </IconButton>
                  )}
                  {document.next_offset !== null && (
                    <IconButton
                      label="Next file section"
                      size="sm"
                      onClick={() => void files.next()}
                    >
                      <ChevronRight />
                    </IconButton>
                  )}
                </>
              )}
            </footer>
          )}
        </div>
        {treeVisible && (
          <ProjectTree
            files={files}
            filter={filter}
            query={query}
            onQuery={setQuery}
            changed={changed}
            writing={writing}
          />
        )}
      </div>
    </div>
  );
}

export const filePanel: PanelView<"file"> = {
  title: (tab) => tab.path?.split("/").at(-1) ?? "Files",
  icon: (tab) =>
    tab.path ? (
      <ProjectFileIcon path={tab.path} />
    ) : (
      <FolderCode className="size-3.5 shrink-0" />
    ),
  keepMounted: true,
  Body: (props) => <FileTab {...props} />,
};

const noRun = () => () => {};
const NOTHING: ReadonlySet<string> = new Set();

function FileTab({
  tab,
  host,
  active,
}: PanelViewProps<"file">) {
  const { conversation, run } = host;
  const rows = useSyncExternalStore(
    run?.subscribe ?? noRun,
    () => run?.getSnapshot().rows ?? null,
  );
  const writing = useMemo(
    () => (rows ? filesBeingWritten(rows) : NOTHING),
    [rows],
  );
  return host.files ? (
    <ProjectFilesPanel
      files={host.files}
      git={gitSource(host)}
      active={active}
      // A hidden Files pane holds the first file tab, not the selected one.
      line={tab.path === host.files.activeTab()?.path ? tab.line : null}
      writing={writing}
      onReference={
        conversation &&
        ((reference, ask) => addToChat(conversation, reference, ask))
      }
    />
  ) : null;
}
