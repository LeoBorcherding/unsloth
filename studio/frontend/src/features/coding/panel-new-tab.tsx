// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useBrowserAgentStore } from "@/features/browser/agent/agent-store";
import {
  Bot,
  File,
  FileDiff,
  Folder,
  Globe,
  LayoutGrid,
  type LucideIcon,
  Map as MapIcon,
  Search,
  SquareTerminal,
} from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { typedAddress } from "./browser-address";
import { childDescription } from "./child-types";
import { shortAge } from "./format";
import type {
  PanelHost,
  PanelTarget,
  PanelView,
  RecentTab,
} from "./panel-controller";
import { useCodingPanelPrefs } from "./panel-prefs";
import { projectFilesApi } from "./project-files-api";
import type { PanelTabKind } from "./workspace-model";

const kindIcons: Record<PanelTabKind, LucideIcon> = {
  new: LayoutGrid,
  file: File,
  changes: FileDiff,
  agent: Bot,
  agents: Bot,
  plan: MapIcon,
  browser: Globe,
  terminal: SquareTerminal,
};

const tiles: {
  target: PanelTarget;
  title: string;
  detail: string;
  icon: LucideIcon;
  available: (host: PanelHost) => boolean;
}[] = [
  {
    target: { kind: "browser" },
    title: "Browser",
    detail: "Pages, dev servers",
    icon: Globe,
    available: () => true,
  },
  {
    target: { kind: "file" },
    title: "Files",
    detail: "Browse and read",
    icon: Folder,
    available: (host) => Boolean(host.files),
  },
  {
    target: { kind: "changes" },
    title: "Changes",
    detail: "Review and commit",
    icon: FileDiff,
    available: (host) => Boolean(host.git),
  },
  {
    target: { kind: "terminal" },
    title: "Terminal",
    detail: "Project shell",
    icon: SquareTerminal,
    available: () => true,
  },
  {
    target: { kind: "agents" },
    title: "Agents",
    detail: "Subagents and runs",
    icon: Bot,
    available: (host) => Boolean(host.children),
  },
  {
    target: { kind: "plan" },
    title: "Plan",
    detail: "The current plan",
    icon: MapIcon,
    available: (host) => Boolean(host.run),
  },
];

function recentDetail({ tab }: RecentTab): string | null {
  if (tab.kind === "file")
    return tab.path?.split("/").slice(0, -1).join("/") || null;
  if (tab.kind === "agent") return "Subagent";
  if (tab.kind === "browser") return tab.url;
  return null;
}

const SECTION_LABEL =
  "font-heading text-[13px] font-medium text-muted-foreground";
const ROW =
  "flex h-[38px] min-w-0 items-center gap-[11px] rounded-[10px] px-2 -mx-2 text-left hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

function GoToField({ host }: { host: PanelHost }) {
  const [query, setQuery] = useState("");
  const [files, setFiles] = useState<string[]>([]);
  const root = host.files?.root ?? null;
  useEffect(() => {
    if (!root || !query.trim()) {
      setFiles([]);
      return;
    }
    const abort = new AbortController();
    projectFilesApi
      .search(root, query.trim(), false, abort.signal)
      .then((page) =>
        setFiles(
          page.entries
            .filter((entry) => entry.kind === "file")
            .slice(0, 6)
            .map((entry) => entry.path),
        ),
      )
      .catch(() => {});
    return () => abort.abort();
  }, [root, query]);
  const needle = query.trim().toLowerCase();
  const agents = needle
    ? (host.children?.getSnapshot().attempts ?? [])
        .filter((child) =>
          `${child.presentation?.agent ?? ""} ${childDescription(child)}`
            .toLowerCase()
            .includes(needle),
        )
        .slice(0, 4)
    : [];
  const typed = typedAddress(query);
  const page = typed && {
    key: "url",
    label: typed.url,
    icon: Globe,
    target: { kind: "browser", url: typed.url } as const,
  };
  const matches: {
    key: string;
    label: string;
    icon: LucideIcon;
    target: PanelTarget;
  }[] = [
    ...(page && typed.sure ? [page] : []),
    ...agents.map((child) => ({
      key: `agent:${child.handle}:${child.attempt}`,
      label: childDescription(child),
      icon: Bot,
      target: {
        kind: "agent",
        child: { handle: child.handle, attempt: child.attempt },
      } as const,
    })),
    ...files.map((path) => ({
      key: `file:${path}`,
      label: path,
      icon: File,
      target: { kind: "file", path } as const,
    })),
    ...(page && !typed.sure ? [page] : []),
  ];
  return (
    <div className="flex flex-col gap-1">
      <div className="flex h-10 items-center gap-2.5 rounded-full bg-[var(--panel-input-surface)] pr-3 pl-3.5">
        <Search
          className="size-[15px] shrink-0 text-muted-foreground"
          strokeWidth={1.75}
          aria-hidden={true}
        />
        <input
          aria-label="Open in panel"
          placeholder={
            host.files ? "Open a file, URL or agent" : "Open a URL or agent"
          }
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && matches[0])
              host.panel.open(matches[0].target);
          }}
          className="min-w-0 flex-1 bg-transparent font-heading text-[13.5px] text-foreground outline-none placeholder:text-muted-foreground"
        />
      </div>
      {matches.length > 0 && (
        <ul aria-label="Matches" className="flex flex-col px-2">
          {matches.map(({ key, label, icon: Icon, target }) => (
            <li key={key}>
              <button
                type="button"
                className={`${ROW} w-full`}
                onClick={() => host.panel.open(target)}
              >
                <Icon
                  className="size-4 shrink-0 text-muted-foreground"
                  strokeWidth={1.75}
                  aria-hidden={true}
                />
                <span className="min-w-0 truncate font-mono text-[12.5px]">
                  {label}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Toggle({
  title,
  detail,
  checked,
  onChange,
}: {
  title: string;
  detail: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    // biome-ignore lint/a11y/noLabelWithoutControl: The switch inside is the control.
    <label className="flex cursor-pointer items-center gap-3 px-3.5 py-3">
      <span className="flex flex-1 flex-col gap-0.5">
        <span className="text-[13.5px] font-medium">{title}</span>
        <span className="text-xs text-muted-foreground">{detail}</span>
      </span>
      <Switch checked={checked} onCheckedChange={onChange} />
    </label>
  );
}

function NewTab({ host }: { host: PanelHost }): ReactNode {
  const openAgents = useCodingPanelPrefs((prefs) => prefs.openAgentsOnStart);
  const setOpenAgents = useCodingPanelPrefs(
    (prefs) => prefs.setOpenAgentsOnStart,
  );
  const browserUse = useBrowserAgentStore((state) => state.enabled);
  const setBrowserUse = useBrowserAgentStore((state) => state.setEnabled);
  return (
    <div
      className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-[18px] pt-[18px] pb-5 font-heading"
      data-testid="coding-panel-new-tab"
    >
      <GoToField host={host} />
      <section className="flex flex-col gap-2" aria-label="Open">
        <h3 className={SECTION_LABEL}>Open</h3>
        <div className="grid grid-cols-2 gap-2">
          {tiles
            .filter((tile) => tile.available(host))
            .map(({ target, title, detail, icon: Icon }) => (
              <button
                key={title}
                type="button"
                onClick={() => host.panel.open(target)}
                className="flex h-[62px] min-w-0 items-center gap-[11px] rounded-[14px] bg-[var(--panel-input-surface)] px-3 text-left transition-colors hover:bg-[var(--panel-input-surface-hover)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span className="grid size-8 shrink-0 place-items-center rounded-[9px] bg-card text-nav-fg shadow-[0_1px_2px_rgba(0,0,0,0.06)]">
                  <Icon
                    className="size-4"
                    strokeWidth={1.75}
                    aria-hidden={true}
                  />
                </span>
                <span className="flex min-w-0 flex-col gap-0.5">
                  <span className="text-sm font-semibold text-foreground">
                    {title}
                  </span>
                  <span className="truncate text-xs text-muted-foreground">
                    {detail}
                  </span>
                </span>
              </button>
            ))}
        </div>
      </section>
      {host.recent.length > 0 && (
        <section className="flex flex-col gap-1" aria-label="Recent">
          <h3 className={`${SECTION_LABEL} mb-1`}>Recent</h3>
          {host.recent.map((item) => {
            const Icon = kindIcons[item.tab.kind];
            const detail = recentDetail(item);
            return (
              <button
                key={`${item.tab.kind}:${item.title}:${item.openedAt}`}
                type="button"
                className={ROW}
                onClick={() => host.panel.open(item.tab)}
              >
                <span className="grid w-4 shrink-0 place-items-center text-[#555] dark:text-muted-foreground">
                  <Icon
                    className="size-[15px]"
                    strokeWidth={1.75}
                    aria-hidden={true}
                  />
                </span>
                <span className="shrink-0 truncate text-[13.5px] font-medium text-foreground">
                  {item.title}
                </span>
                <span className="min-w-0 flex-1 truncate text-[12.5px] text-muted-foreground">
                  {detail}
                </span>
                <span className="shrink-0 text-xs text-muted-foreground">
                  {shortAge(Date.now() - item.openedAt, {
                    nowBelowMinute: true,
                  })}
                </span>
              </button>
            );
          })}
        </section>
      )}
      <section
        className="flex flex-col rounded-[14px] bg-[var(--panel-input-surface)]"
        aria-label="Panel settings"
      >
        <Toggle
          title="Open agents here when they start"
          detail="Otherwise they stay in the chat"
          checked={openAgents}
          onChange={setOpenAgents}
        />
        <Toggle
          title="Browser use"
          detail="Let Chat models control the in-built browser"
          checked={browserUse}
          onChange={setBrowserUse}
        />
      </section>
    </div>
  );
}

export const newTabPanel: PanelView<"new"> = {
  title: () => "New tab",
  icon: () => <LayoutGrid className="size-3.5 shrink-0" strokeWidth={1.75} />,
  Body: ({ host }) => <NewTab host={host} />,
};
