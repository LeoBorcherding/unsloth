// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Files and Changes fixtures for smoke-coding-harness.html: the real panel bodies over fixture Git
// and project reads. Interactions a person would make (picking lines, the Changed filter, the
// Diff toggle, writing the message) are replayed as DOM events after first layout.

import type { WriteFromDiff } from "@/features/coding/commit-box";
import {
  GitReviewPanel,
  type GitSource,
} from "@/features/coding/git-review-panel";
import type {
  GitCapabilities,
  GitChanges,
  GitFile,
  GitWorkspace,
  GitWorkspaceClient,
} from "@/features/coding/git-workspace-api";
import { createProjectFiles } from "@/features/coding/project-files";
import { ProjectFilesPanel } from "@/features/coding/project-files-panel";
import { filesBeingWritten } from "@/features/coding/workspace-model";
import { type ReactNode, useEffect, useRef, useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";

const download = [
  "import requests",
  "",
  "from .resume_state import ResumeState",
  "",
  "CHUNK = 1 << 20",
  "",
  "",
  "# Streams url to dest. Resumes from the partial",
  "# file when the server supports Range.",
  "",
  "def stream(url, dest, http):",
  "    state = ResumeState.load(dest)",
  "    hdrs = {}",
  "    if state and state.etag:",
  '        hdrs["Range"] = f"bytes={state.size}-"',
  '        hdrs["If-Range"] = state.etag',
  "    r = http.get(url, headers=hdrs, stream=True)",
  "    if r.status_code == 200:",
  "        state = ResumeState.new(dest, r)",
  '    mode = "ab" if state.resumed(r) else "wb"',
  "    with open(dest.partial, mode) as f:",
  "        for chunk in r.iter_content(CHUNK):",
  "            f.write(chunk)",
  "            state.advance(len(chunk))",
  "    dest.partial.rename(dest)",
  "    state.clear()",
  "    return dest",
  "",
  "",
  "def resume_or_restart(url, dest, http):",
  "    state = ResumeState.load(dest)",
  "    if state and not state.valid():",
  "        state.discard()",
  "    return stream(url, dest, http)",
  "",
];
const patch = [
  "diff --git a/hub/workers/download.py b/hub/workers/download.py",
  "--- a/hub/workers/download.py",
  "+++ b/hub/workers/download.py",
  "@@ -11,6 +11,11 @@ def stream",
  " def stream(url, dest, http):",
  "-    r = http.get(url, stream=True)",
  "+    state = ResumeState.load(dest)",
  "+    hdrs = {}",
  "+    if state and state.etag:",
  '+        hdrs["Range"] = f"bytes={state.size}-"',
  '+        hdrs["If-Range"] = state.etag',
  "+    r = http.get(url, headers=hdrs, stream=True)",
  "     if r.status_code == 200:",
  "@@ -20,3 +23,7 @@ def stream",
  "             f.write(chunk)",
  "+            state.advance(len(chunk))",
  "+    dest.partial.rename(dest)",
  "+    state.clear()",
  "     return dest",
  "",
].join("\n");

const file = (
  path: string,
  status: GitFile["status"],
  additions: number | null,
  deletions: number | null,
): GitFile => ({ path, status, additions, deletions });
const listing: GitChanges = {
  files: [
    file("hub/workers/download.py", "modified", 96, 22),
    file("hub/workers/resume_state.py", "added", 41, 0),
    file("hub/services/progress.py", "modified", 18, 9),
    file("hub/tests/test_resume.py", "untracked", 23, 0),
    file("hub/tests/fixtures/server.py", "modified", 4, 4),
    file("CHANGELOG.md", "modified", 2, 2),
  ],
  base: "5c1f0e3",
  total: 6,
  additions: 184,
  deletions: 37,
};
const workspace: GitWorkspace = {
  checkout: "/demo",
  branch: "feat/download-resume",
  head: "5c1f0e3",
  base: "5c1f0e3",
  base_branch: "main",
  id: "download-resume",
  linked_worktree: true,
};
const ok = <T extends object>(value: T) =>
  Promise.resolve({ ok: true as const, ...value });

function source(can: GitCapabilities): GitSource {
  const api = {
    changes: () => Promise.resolve(listing),
    patch: (_comparison: string, target: GitFile) =>
      Promise.resolve(
        target.path === "hub/workers/download.py"
          ? {
              kind: "text",
              text: patch,
              revision: "r1",
              path: target.path,
              base: "5c1f0e3",
            }
          : {
              kind: "text",
              text: "@@ -1 +1 @@\n-old\n+new\n",
              revision: "r2",
              path: target.path,
              base: "5c1f0e3",
            },
      ),
    capabilities: () => ok(can),
    commit: () => ok({ branch: workspace.branch, head: "ea45ad2" }),
    amend: () => ok({ branch: workspace.branch, head: "ea45ad2" }),
    push: () => ok({ branch: workspace.branch, remote: "origin" }),
    pullRequest: () => ok({ url: null, base: "main" }),
  } as unknown as GitWorkspaceClient;
  return {
    api,
    workspace,
    changes: { phase: "ready", value: listing },
    refreshKey: 0,
    refresh() {},
    can,
    commit: null,
  };
}

const write: WriteFromDiff = () =>
  Promise.resolve({
    status: "ok",
    title: "Resume interrupted downloads with Range requests",
    body: "Keep the partial file and its ETag, send Range and If-Range on retry, and add a dropped-connection test.",
  });

const tree: Record<string, [string, "file" | "directory"][]> = {
  "": [
    ["hub", "directory"],
    ["CHANGELOG.md", "file"],
    ["README.md", "file"],
  ],
  hub: [
    ["services", "directory"],
    ["tests", "directory"],
    ["workers", "directory"],
  ],
  "hub/workers": [
    ["download.py", "file"],
    ["resume_state.py", "file"],
  ],
};
function projectFiles() {
  const files = createProjectFiles("/demo", {
    directory: async (_root, path) => ({
      path,
      truncated: false,
      entries: (tree[path] ?? []).map(([name, kind]) => ({
        name,
        kind,
        path: path ? `${path}/${name}` : name,
      })),
    }),
    search: async () => ({ entries: [], truncated: false }),
    file: async (_root, path) => {
      const text = download.join("\n");
      return {
        path,
        kind: "text",
        text,
        size: new TextEncoder().encode(text).byteLength,
        revision: "r1",
        offset: 0,
        next_offset: null,
      };
    },
  });
  void files
    .reveal("hub/workers/download.py")
    .then(() => files.open("hub/workers/download.py"));
  return files;
}

/** Replays clicks after the fixture has laid out. */
function Replay({
  steps,
  children,
}: {
  steps: ((root: HTMLElement) => void)[];
  children: ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: Replays once, like a person clicking.
  useEffect(() => {
    const timers = steps.map((step, index) =>
      setTimeout(() => root.current && step(root.current), 150 + index * 80),
    );
    return () => timers.forEach(clearTimeout);
  }, []);
  return (
    <div
      ref={root}
      className="flex h-[780px] overflow-hidden rounded-2xl border border-coding-border bg-coding-panel"
    >
      {children}
    </div>
  );
}

const click =
  (selector: string, init: MouseEventInit = {}) =>
  (root: HTMLElement) =>
    root
      .querySelector<HTMLElement>(selector)
      ?.dispatchEvent(new MouseEvent("click", { bubbles: true, ...init }));
const pressLine =
  (line: number, shiftKey = false) =>
  (root: HTMLElement) =>
    root
      .querySelector(`[data-source-line="${line}"] > span`)
      ?.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, shiftKey }));
const button = (name: string) => (root: HTMLElement) =>
  [...root.querySelectorAll("button")]
    .find(
      (node) =>
        node.textContent?.startsWith(name) ||
        node.getAttribute("aria-label") === name,
    )
    ?.click();

function Files({ steps }: { steps: ((root: HTMLElement) => void)[] }) {
  const [files] = useState(projectFiles);
  return (
    <Replay steps={steps}>
      <ProjectFilesPanel
        files={files}
        git={source({
          commit: true,
          amend: false,
          push: true,
          pull_request: true,
        })}
        active
        line={null}
        writing={filesBeingWritten([
          {
            id: "tool:write",
            kind: "tool",
            at: null,
            tool: {
              invocation_id: "write",
              call_id: "write",
              request_id: null,
              name: "write_file",
              title: "Writing file",
              status: "running",
              output: "",
              clipped: false,
              quiet: false,
              row_group: null,
              target_path: "hub/tests/test_resume.py",
            },
          },
        ])}
        onReference={() => {}}
      />
    </Replay>
  );
}

function Changes({
  can,
  steps = [],
}: {
  can: GitCapabilities;
  steps?: ((root: HTMLElement) => void)[];
}) {
  const [git] = useState(() => source(can));
  return (
    <Replay steps={steps}>
      <GitReviewPanel
        git={git}
        visible
        onReference={() => {}}
        writeFromDiff={write}
        worktree={null}
      />
    </Replay>
  );
}

export const filesSections: SmokeSection[] = [
  {
    id: "files-selection",
    title: "Files · changed tree, gutter marks and picked lines",
    width: 632,
    render: () => (
      <Files
        steps={[button("Changed · 6"), pressLine(14), pressLine(16, true)]}
      />
    ),
  },
  {
    id: "files-diff",
    title: "Files · Diff view, all files",
    width: 632,
    render: () => <Files steps={[button("Diff")]} />,
  },
  {
    id: "changes",
    title: "Changes · expanded diff and a message written from the diff",
    width: 492,
    render: () => (
      <Changes
        can={{ commit: true, amend: true, push: true, pull_request: true }}
        steps={[button("Write the message from the diff")]}
      />
    ),
  },
  {
    id: "changes-commit-only",
    title: "Changes · only Commit is possible, so no menu",
    width: 492,
    render: () => (
      <Changes
        can={{ commit: true, amend: false, push: false, pull_request: false }}
        steps={[click('[aria-expanded="true"]')]}
      />
    ),
  },
];
