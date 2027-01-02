// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { HardDriveIcon, Home09Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { Folder02Icon } from "@/lib/folder-icons";
import { cn } from "@/lib/utils";
import { codingApi } from "./api";
import {
  createProjectFolderBrowser,
  displayedDirectory,
  folderCrumbs,
  isDriveRoot,
  typedFolder,
} from "./project-folder-browser";
import type { RecentProject } from "./project-picker";
import { mainButton } from "./ui/buttons";

// The row, crumb and field styles follow the shared FolderBrowser.
const sideRowClass =
  "flex w-full min-w-0 items-center gap-2 rounded-lg px-2 py-1.5 text-left text-ui-13 text-muted-foreground transition-colors hover:bg-wash-5 hover:text-foreground data-[active=true]:bg-wash-5 data-[active=true]:text-foreground";
const chipClass =
  "max-w-40 shrink-0 truncate rounded-full border border-border px-2.5 py-0.5 text-ui-12 text-muted-foreground transition-colors hover:bg-wash-5 hover:text-foreground data-[active=true]:bg-wash-5 data-[active=true]:text-foreground";
const crumbClass =
  "max-w-40 truncate rounded-md px-1.5 py-0.5 hover:bg-wash-5 hover:text-foreground";

function GitMark() {
  return (
    <span className="shrink-0 rounded-full border border-border px-1.5 text-ui-10 text-muted-foreground">
      Git
    </span>
  );
}

export function ProjectFolderDialog({
  open,
  onOpenChange,
  onRestoreFocus,
  onSelect,
  project,
  projects,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onRestoreFocus: () => void;
  onSelect: (path: string) => void;
  project: string | null;
  projects: RecentProject[];
}) {
  const [browser] = useState(() =>
    createProjectFolderBrowser(codingApi.browseProjects),
  );
  const state = useSyncExternalStore(browser.subscribe, browser.getSnapshot);
  const [active, setActive] = useState(-1);
  const [text, setText] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  // The folder last opened. Typed names are looked up inside it.
  const opened = useRef("~");
  const {
    attach: attachList,
    onScroll: onListScroll,
    className: listFadeClass,
  } = useScrollFades();
  useEffect(() => {
    if (open) {
      opened.current = project ?? "~";
      browser.browse(opened.current);
    }
    return () => browser.close();
  }, [browser, open, project]);
  useEffect(() => {
    list.current
      ?.querySelector('[aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest" });
  }, [active]);

  const directory = displayedDirectory(state);
  const ready = state.status === "ready";
  const selected = ready && !state.directory.filter ? state.directory : null;
  const entries = directory?.entries ?? [];
  const highlighted = ready ? entries[active] : undefined;
  const parent = directory?.filter ? directory.path : directory?.parent;
  const crumbs = folderCrumbs(directory?.path);
  const navigate = (path: string) => {
    opened.current = path;
    setText("");
    setActive(-1);
    browser.browse(path);
    input.current?.focus();
  };
  const close = (next: boolean) => {
    if (!next) {
      browser.close();
      setText("");
      setActive(-1);
    }
    onOpenChange(next);
  };
  const choose = () => {
    // Read the current owner as well as the rendered selection: an edit may be batched.
    const current = browser.getSnapshot();
    if (current.status !== "ready" || current.directory.filter) return;
    onSelect(current.directory.path);
    close(false);
  };

  return (
    <Dialog open={open} onOpenChange={close}>
      <DialogContent
        className="corner-squircle dialog-soft-surface gap-0 p-0 max-sm:grid-rows-[auto_minmax(0,1fr)] sm:max-w-2xl [&_[data-slot=dialog-close]]:top-4"
        overlayClassName="bg-black/20 backdrop-blur-none"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          input.current?.focus();
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          onRestoreFocus();
        }}
      >
        <DialogHeader className="px-6 pt-6 pb-4">
          <DialogTitle>Choose a project folder</DialogTitle>
          <DialogDescription className="sr-only">
            Folders on the computer running Unsloth
          </DialogDescription>
        </DialogHeader>
        <div className="flex h-[calc(27rem*var(--ui-space-scale,1))] min-h-0 min-w-0 border-t border-border max-sm:h-full">
          <nav
            className="hidden w-44 shrink-0 flex-col gap-3 overflow-y-auto border-r border-border p-2 sm:flex"
            aria-label="Folder shortcuts"
          >
            <button
              type="button"
              className={sideRowClass}
              aria-label="Go to home folder"
              onClick={() => navigate("~")}
            >
              <HugeiconsIcon
                icon={Home09Icon}
                strokeWidth={1.75}
                className="size-4 shrink-0"
              />
              Home
            </button>
            {projects.length > 0 && (
              <div className="flex flex-col gap-0.5">
                <p className="px-2 pb-0.5 text-ui-11 font-medium text-muted-foreground/80">
                  Recent projects
                </p>
                {projects.map((item) => (
                  <button
                    key={item.cwd}
                    type="button"
                    title={item.cwd}
                    data-active={directory?.path === item.cwd}
                    className={sideRowClass}
                    onClick={() => navigate(item.cwd)}
                  >
                    <HugeiconsIcon
                      icon={Folder02Icon}
                      strokeWidth={1.75}
                      className="size-4 shrink-0"
                    />
                    <span className="truncate">{item.name}</span>
                  </button>
                ))}
              </div>
            )}
          </nav>
          <section
            className="flex min-h-0 min-w-0 flex-1 flex-col"
            aria-label="Folder browser"
          >
            <div className="flex h-11 shrink-0 items-center gap-2 px-3">
              <div
                className="flex min-w-0 items-center gap-0.5 overflow-hidden text-ui-13 text-muted-foreground"
                data-testid="coding-browsed-path"
                title={directory?.path}
              >
                {crumbs.hidden.length > 0 && (
                  <button
                    type="button"
                    className="shrink-0 rounded-md px-1.5 py-0.5 hover:bg-wash-5 hover:text-foreground"
                    aria-label="Earlier folders"
                    title={crumbs.hidden[crumbs.hidden.length - 1].value}
                    onClick={() =>
                      navigate(crumbs.hidden[crumbs.hidden.length - 1].value)
                    }
                  >
                    …
                  </button>
                )}
                {crumbs.shown.map((crumb, index) => {
                  const last = index === crumbs.shown.length - 1;
                  return (
                    <span
                      key={crumb.value}
                      className="flex min-w-0 items-center gap-0.5"
                    >
                      {(index > 0 || crumbs.hidden.length > 0) && (
                        <HugeiconsIcon
                          icon={ChevronRightStandardIcon}
                          className="size-3 shrink-0 text-muted-foreground/60"
                        />
                      )}
                      <button
                        type="button"
                        className={cn(
                          crumbClass,
                          last && "font-medium text-foreground",
                        )}
                        aria-current={last ? "location" : undefined}
                        onClick={() => navigate(crumb.value)}
                      >
                        {crumb.label}
                      </button>
                    </span>
                  );
                })}
              </div>
              {directory?.is_git && <GitMark />}
            </div>
            <div className="flex shrink-0 gap-1 overflow-x-auto px-4 pb-2 sm:hidden">
              <button
                type="button"
                className={chipClass}
                aria-label="Go to home folder"
                onClick={() => navigate("~")}
              >
                Home
              </button>
              {projects.map((item) => (
                <button
                  key={item.cwd}
                  type="button"
                  title={item.cwd}
                  data-active={directory?.path === item.cwd}
                  className={chipClass}
                  onClick={() => navigate(item.cwd)}
                >
                  {item.name}
                </button>
              ))}
            </div>
            <div className="shrink-0 px-4 pb-2">
              <div className="flex h-9 items-center gap-2 rounded-full border border-border bg-background px-3.5 transition-colors focus-within:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
                <input
                  ref={input}
                  id="coding-host-path"
                  type="text"
                  value={text}
                  aria-label="Folder name or path"
                  role="combobox"
                  aria-controls="coding-host-folders"
                  aria-expanded="true"
                  aria-autocomplete="list"
                  aria-activedescendant={
                    highlighted ? `coding-host-folder-${active}` : undefined
                  }
                  aria-describedby="coding-folder-status"
                  autoComplete="off"
                  autoCapitalize="off"
                  autoCorrect="off"
                  spellCheck={false}
                  placeholder="Type a folder name, or a path like ~/code"
                  className="h-full min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground"
                  onChange={(event) => {
                    setText(event.target.value);
                    setActive(-1);
                    browser.browse(
                      typedFolder(opened.current, event.target.value),
                      { debounce: true },
                    );
                  }}
                  onKeyDown={(event) => {
                    if (event.nativeEvent.isComposing) return;
                    if (
                      ready &&
                      parent &&
                      ((event.altKey && event.key === "ArrowUp") ||
                        (event.key === "Backspace" && !text && !event.repeat))
                    ) {
                      event.preventDefault();
                      navigate(parent);
                      return;
                    }
                    if (
                      (event.key === "ArrowDown" || event.key === "ArrowUp") &&
                      ready &&
                      entries.length
                    ) {
                      event.preventDefault();
                      setActive((index) =>
                        event.key === "ArrowDown"
                          ? (index + 1) % entries.length
                          : index <= 0
                            ? entries.length - 1
                            : index - 1,
                      );
                    } else if (event.key === "Tab" && !event.shiftKey && ready) {
                      const completion =
                        highlighted ??
                        (directory?.filter && entries.length === 1
                          ? entries[0]
                          : undefined);
                      if (completion) {
                        event.preventDefault();
                        navigate(completion.path);
                      }
                    } else if (event.key === "Enter") {
                      event.preventDefault();
                      if (event.ctrlKey || event.metaKey) choose();
                      else if (highlighted) navigate(highlighted.path);
                      else if (selected) choose();
                      else if (ready && entries.length === 1)
                        navigate(entries[0].path);
                    }
                  }}
                />
                {state.status === "loading" && (
                  <Spinner className="size-3.5 shrink-0 text-muted-foreground" />
                )}
              </div>
            </div>
            <div
              ref={attachList}
              onScroll={onListScroll}
              className={cn(
                "model-list-scroll min-h-0 flex-1 overflow-y-auto overflow-x-hidden px-2 py-1.5 transition-opacity duration-150",
                state.status === "loading" && "opacity-50",
                listFadeClass,
              )}
            >
              {state.status === "error" && (
                <p
                  role="alert"
                  className="px-2.5 py-2 text-ui-13 text-destructive"
                >
                  {state.message}
                </p>
              )}
              {directory?.truncated && (
                <p className="px-2.5 py-1.5 text-ui-12 text-muted-foreground/80">
                  Showing the first {entries.length} folders. Type a name to
                  find the rest.
                </p>
              )}
              {ready && !entries.length && (
                <p className="px-2.5 py-6 text-center text-ui-13 text-muted-foreground">
                  {directory?.filter
                    ? `No folder here starts with “${directory.filter}”`
                    : "No folders inside this one"}
                </p>
              )}
              <div
                ref={list}
                id="coding-host-folders"
                role="listbox"
                aria-label="Folders"
                aria-busy={state.status === "loading"}
              >
                {entries.map((entry, index) => (
                  <div
                    key={entry.path}
                    id={`coding-host-folder-${index}`}
                    role="option"
                    aria-selected={ready && active === index}
                    aria-disabled={!ready}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => {
                      if (ready) navigate(entry.path);
                    }}
                    title={entry.path}
                    className={cn(
                      "group flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm transition-colors",
                      ready
                        ? "cursor-pointer hover:bg-wash-5"
                        : "pointer-events-none",
                      ready && active === index && "bg-wash-5",
                      entry.name.startsWith(".") && "text-muted-foreground",
                    )}
                  >
                    <HugeiconsIcon
                      icon={isDriveRoot(entry.path) ? HardDriveIcon : Folder02Icon}
                      strokeWidth={1.75}
                      className="size-4 shrink-0 text-muted-foreground"
                    />
                    <span className="min-w-0 flex-1 truncate">
                      {entry.name}
                    </span>
                    {entry.is_git && <GitMark />}
                    <HugeiconsIcon
                      icon={ChevronRightStandardIcon}
                      className={cn(
                        "size-3.5 shrink-0 text-muted-foreground/70 group-hover:visible",
                        active !== index && "invisible",
                      )}
                    />
                  </div>
                ))}
              </div>
            </div>
            <p id="coding-folder-status" role="status" className="sr-only">
              {state.status === "loading"
                ? "Finding folders…"
                : ready
                  ? `${entries.length} ${entries.length === 1 ? "folder" : "folders"}`
                  : ""}
            </p>
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-t border-border py-3 pr-4 pl-5">
              <label
                htmlFor="coding-folder-hidden"
                className="flex shrink-0 cursor-pointer items-center gap-2 text-ui-13 text-muted-foreground"
              >
                <Checkbox
                  id="coding-folder-hidden"
                  className="rounded-full"
                  checked={state.hidden}
                  onCheckedChange={(checked) => {
                    setActive(-1);
                    browser.browse(state.query, { hidden: checked === true });
                  }}
                />
                Show hidden folders
              </label>
              <div className="ms-auto flex items-center gap-2">
                <Button variant="ghost" onClick={() => close(false)}>
                  Cancel
                </Button>
                <Button
                  className={mainButton}
                  disabled={!selected}
                  title={selected?.path}
                  onClick={choose}
                >
                  Use this folder
                </Button>
              </div>
            </div>
          </section>
        </div>
      </DialogContent>
    </Dialog>
  );
}
