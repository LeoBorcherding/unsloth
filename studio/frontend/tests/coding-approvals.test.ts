// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import * as surfaceRegistry from "../src/lib/surface-registry.ts";
import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import * as approvalModule from "../src/features/coding/approval.ts";
import * as childTypes from "../src/features/coding/child-types.ts";
import * as subagentModule from "../src/features/coding/subagent.ts";
import * as questionFlow from "../src/features/coding/question-flow.ts";
import type * as ApprovalView from "../src/features/coding/pending-approval.tsx";
import type {
  NativeAnswer,
  NativeUserRequest,
  ToolApprovalDetails,
} from "../src/features/coding/run-types.ts";
import { optionKeyAction } from "../src/features/coding/ui/option-keys.ts";
import * as workspaceModel from "../src/features/coding/workspace-model.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const {
  approvalOptions,
  approvalWording,
  commandWhere,
  editCounts,
  editFilePath,
  editLines,
  editPreview,
  editStartLine,
  numberDiff,
} = approvalModule;
const { toApproval } = workspaceModel;

const request = (approval: ToolApprovalDetails): NativeUserRequest => ({
  id: "ask-1",
  approval,
  questions: [
    {
      id: "approve_tool_execution",
      prompt: "Allow?",
      allow_multiple: false,
      options: [
        { label: "Approve", description: "" },
        { label: "Deny", description: "" },
      ],
    },
  ],
  source: { kind: "main" },
});
const shell = (
  command: string,
  policy?: ToolApprovalDetails["policy"],
  sandbox = true,
) =>
  request({
    sandbox,
    tool: "shell",
    cwd: "/home/me/code/studio",
    reason: "Check the tree.",
    input: { command },
    ...(policy && { policy }),
  });
const approval = (req: NativeUserRequest) => {
  const value = toApproval(req);
  assert.ok(value);
  return value;
};
const labels = (result: ReturnType<typeof approvalOptions>) =>
  result.options.map(({ label }) => label);
const ask = { terminal: "ask" as const, goalActive: false };

test("Studio's reading of a command reaches the approval; without it nothing is claimed", () => {
  const read = approval(
    shell("git status --short", {
      effect: "read_only",
      outside_project: false,
      always_allow: "git status",
    }),
  );
  assert.equal(read.kind, "command");
  assert.equal(read.effect, "read_only");
  assert.equal(read.outsideProject, false);
  assert.equal(read.kind === "command" && read.alwaysAllow, "git status");
  const bare = approval(shell("make"));
  assert.equal(bare.effect, null);
  assert.equal(bare.outsideProject, null);
  assert.equal(bare.kind === "command" && bare.alwaysAllow, null);
});

test("every shell launch asks as a command, and inspecting or stopping a session offers no Always allow", () => {
  const policy = {
    effect: "runs_tests" as const,
    outside_project: false,
    always_allow: "pytest",
  };
  const call = (input: Record<string, unknown>, sent?: typeof policy) =>
    approval(
      request({ tool: "shell", cwd: "/p", reason: "", input, ...(sent && { policy: sent }) }),
    );
  for (const input of [
    { command: "pytest -q", timeout_seconds: 600, yield_time_ms: 30000 },
    { action: "run", command: "pytest -q" },
  ]) {
    const launch = call(input, policy);
    assert.equal(launch.kind === "command" && launch.command, "pytest -q");
    assert.equal(launch.kind === "command" && launch.alwaysAllow, "pytest");
    assert.deepEqual(labels(approvalOptions(launch, ask)), [
      "Allow once",
      "Always allow pytest",
      "Deny",
    ]);
  }
  for (const input of [
    { action: "inspect", session_id: 3, yield_time_ms: 10000 },
    { action: "terminate", session_id: 3 },
  ]) {
    const session = call(input);
    assert.equal(session.kind, "tool");
    assert.equal(session.effect, null);
    assert.ok(!labels(approvalOptions(session, ask)).some((label) => label.startsWith("Always")));
  }
});

test("a command offers Allow once, Always allow its prefix in Ask mode, and Deny", () => {
  const read = approval(
    shell("git status --short", {
      effect: "read_only",
      outside_project: false,
      always_allow: "git status",
    }),
  );
  assert.deepEqual(labels(approvalOptions(read, ask)), [
    "Allow once",
    "Always allow git status",
    "Deny",
  ]);
  assert.equal(approvalOptions(read, ask).selected, 0);
  assert.equal(
    approvalOptions(read, ask).options.at(-1)?.cancel,
    true,
    "Esc denies",
  );
  // The allowlist only changes Ask mode, so other modes do not offer it.
  assert.deepEqual(
    labels(approvalOptions(read, { ...ask, terminal: "auto" })),
    ["Allow once", "Deny"],
  );
  assert.deepEqual(labels(approvalOptions(read, { ...ask, terminal: null })), [
    "Allow once",
    "Deny",
  ]);
  assert.equal(approvalWording(read).question, "Run this command?");
});

test("a destructive or outside command offers no grant and selects Deny", () => {
  const rm = approval(
    shell("rm -rf ~/.cache/x", {
      effect: "deletes",
      outside_project: true,
      always_allow: null,
    }),
  );
  const result = approvalOptions(rm, ask);
  assert.deepEqual(labels(result), ["Allow once", "Deny"]);
  assert.equal(result.selected, 1);
  assert.deepEqual(approvalWording(rm), {
    action: "Approve a command",
    row: "Delete files outside the project",
    question: "Delete files outside the project?",
  });
  assert.equal(
    commandWhere(rm, "/home/me/code/studio"),
    "in /home/me/code/studio · outside studio",
  );
  assert.equal(
    commandWhere({ ...rm, where: "~/code/studio" }, "/home/me/code/studio"),
    "in ~/code/studio · outside studio",
    "the folder reads as the backend names it, with ~ for the host's home",
  );
  // Outside the project the sandbox blocks deletions, so nothing says it can't be undone.
  const look = approval(
    shell("cat ~/notes", {
      effect: "read_only",
      outside_project: true,
      always_allow: null,
    }),
  );
  assert.equal(approvalOptions(look, ask).selected, 1);
  assert.equal(approvalWording(look).question, "Run this command outside the project?");
  assert.equal(
    commandWhere(look, null),
    "in /home/me/code/studio · outside the project",
  );
  // A deletion inside the project still offers no grant, even if a prefix were sent.
  const inside = approval(
    shell("rm x", {
      effect: "deletes",
      outside_project: false,
      always_allow: "rm",
    }),
  );
  assert.deepEqual(labels(approvalOptions(inside, ask)), [
    "Allow once",
    "Deny",
  ]);
  assert.equal(approvalWording(inside).question, "Delete files?");
  // What Allow once says is what happens: a deletion in the project is real and
  // final, outside it the sandbox refuses one, and another command gets the paths it names.
  assert.equal(approvalOptions(inside, ask).options[0].detail, "Deletes the files");
  assert.equal(
    commandWhere(inside, "/home/me/code/studio"),
    "in /home/me/code/studio · can't be undone",
  );
  assert.equal(
    approvalOptions(rm, ask).options[0].detail,
    "The sandbox blocks deleting outside the project",
  );
  assert.equal(
    approvalOptions(look, ask).options[0].detail,
    "Lets this command use the paths it names",
  );
  // Windows, macOS and a folder the sandbox can't hold.
  const direct = { ...rm, sandboxed: false };
  assert.equal(
    approvalOptions(direct, ask).options[0].detail,
    "Runs without a sandbox, so any change is real",
  );
  assert.equal(
    commandWhere(direct, "/home/me/code/studio"),
    "in /home/me/code/studio · outside studio · can't be undone",
  );
});

test("a file edit is its own kind, with the goal grant only while a goal is active", () => {
  const edit = approval(
    request({
      tool: "edit_file",
      cwd: "/p",
      reason: "Ask before edits is on, so the user decides on each file edit.",
      input: {
        path: "hub/workers/download.py",
        old_string: "a\nb\nc",
        new_string: "a\nB\nB2\nc",
        replace_all: false,
      },
    }),
  );
  assert.equal(edit.kind, "edit");
  assert.equal(approvalWording(edit).question, "Edit download.py?");
  assert.deepEqual(labels(approvalOptions(edit, ask)), [
    "Allow this edit",
    "Deny",
  ]);
  assert.deepEqual(
    labels(approvalOptions(edit, { ...ask, goalActive: true })),
    ["Allow this edit", "Allow edits until the goal ends", "Deny"],
  );
  const write = approval(
    request({
      tool: "write_file",
      cwd: "/p",
      reason: "",
      input: { path: "new.txt", content: "x" },
    }),
  );
  assert.equal(write.kind === "edit" && write.change.kind, "write");
  assert.equal(approvalWording(write).question, "Write new.txt in full?");
  assert.match(approvalOptions(write, ask).options[0].detail ?? "", /Overwrites/);
  assert.ok(edit.kind === "edit" && edit.change.kind === "replace");
  const all = { ...edit, change: { ...edit.change, everywhere: true } };
  assert.equal(approvalWording(all).question, "Replace every match in download.py?");
  assert.equal(approvalOptions(all, ask).options[0].detail, "Change every match");
  const other = approval(
    request({ tool: "edit_file", cwd: "/p", reason: "", input: null }),
  );
  assert.equal(
    other.kind,
    "tool",
    "an edit too large to send cannot be shown as one",
  );
  assert.deepEqual(labels(approvalOptions(other, ask)), ["Deny"]);
});

test("the mini diff keeps unchanged lines as context, removals before additions", () => {
  const change = {
    kind: "replace" as const,
    before: "hdrs = {}\nr = get(url)\n",
    after: "hdrs = {}\nif etag:\n  hdrs['Range'] = 1\nr = get(url, hdrs)\n",
    everywhere: false,
  };
  const diff = editLines(change);
  assert.deepEqual(diff, [
    { kind: "context", text: "hdrs = {}" },
    { kind: "removed", text: "r = get(url)" },
    { kind: "added", text: "if etag:" },
    { kind: "added", text: "  hdrs['Range'] = 1" },
    { kind: "added", text: "r = get(url, hdrs)" },
  ]);
  assert.deepEqual(editCounts(change, diff), { added: 3, removed: 1 });
  // A replacement repeated through the file has no honest per-file count.
  assert.deepEqual(editCounts({ ...change, everywhere: true }, diff), {
    added: null,
    removed: null,
  });
  assert.deepEqual(editCounts({ kind: "write", content: "x" }, null), {
    added: null,
    removed: null,
  });
});

test("the mini diff numbers its lines as the file does, and only when the change is found once", () => {
  const file = "import os\n\ndef get(url):\n    hdrs = {}\n    r = get(url)\n    return r\n";
  const change = {
    kind: "replace" as const,
    before: "    hdrs = {}\n    r = get(url)",
    after: "    hdrs = {}\n    if etag:\n        hdrs['Range'] = 1\n    r = get(url, hdrs)",
    everywhere: false,
  };
  const start = editStartLine(file, change.before);
  assert.equal(start, 4);
  assert.deepEqual(
    numberDiff(editLines(change) ?? [], start ?? 0).map(
      ({ kind, line }) => `${kind[0]}${line}`,
    ),
    ["c4", "r5", "a5", "a6", "a7"],
  );
  assert.deepEqual(
    numberDiff(
      [
        { kind: "removed", text: "a" },
        { kind: "removed", text: "b" },
        { kind: "added", text: "c" },
        { kind: "context", text: "d" },
      ],
      10,
    ).map(({ line }) => line),
    [10, 11, 10, 11],
  );
  assert.equal(editStartLine(file + file, change.before), null);
  assert.equal(editStartLine(file, "missing"), null);
  assert.equal(editStartLine(file, ""), null);
});

test("Open in panel finds the existing line for a replacement or insertion, with one unambiguous match", () => {
  const file = "header\nfirst\nold\nlast\n";
  const change = {
    kind: "replace" as const,
    before: "first\nold",
    after: "first\nnew",
    everywhere: false,
  };
  const preview = editPreview(change, file);
  assert.equal(preview.line, 3);
  assert.equal(preview.firstChange, 1);
  assert.deepEqual(preview.counts, { added: 1, removed: 1 });
  assert.equal(editPreview({ ...change, after: "first\ninsert\nold" }, file).line, 3);
  const append = editPreview({ ...change, after: "first\nold\n\nextra" }, file);
  assert.equal(append.rows[append.firstChange].line, 5);
  assert.equal(append.line, 3);
  assert.equal(editPreview(change, null).line, null);
  assert.equal(editPreview(change, file + file).line, null);
  assert.equal(editPreview(change, "different text").line, null);
  assert.equal(editPreview({ kind: "write", content: "x" }, null).line, null);
});

test("approval previews and panel links share one project-relative path", () => {
  assert.equal(editFilePath("/repo", "./src/index.ts"), "src/index.ts");
  assert.equal(editFilePath("/repo/", "/repo/src/index.ts"), "src/index.ts");
  assert.equal(editFilePath("D:\\repo", "D:\\repo\\src\\index.ts"), "src/index.ts");
  assert.equal(editFilePath("/repo", "/repo-old/index.ts"), null);
  assert.equal(editFilePath("/repo", "../other/file"), null);
  assert.equal(editFilePath(null, "index.ts"), null);
});

// The decision itself, with the card and the portal captured so their handlers can be driven.
type CardProps = {
  options: { id: string; label: string; cancel?: boolean }[];
  defaultSelected: number;
  onChoose: (option: CardProps["options"][number], via: string) => void;
  pager: {
    index: number;
    total: number;
    onPrevious: (() => void) | null;
    onNext: (() => void) | null;
  } | null;
};
let card: CardProps | null = null;
const portals: React.ReactElement[] = [];
const allowed: [string, string][] = [];
const { PendingApproval } = loadWithStubs<typeof ApprovalView>(
  new URL("../src/features/coding/pending-approval.tsx", import.meta.url),
  {
    "@/lib/surface-registry": surfaceRegistry,
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "react-dom": {
      createPortal: (node: React.ReactElement) => {
        portals.push(node);
        return null;
      },
    },
    "@/components/ui/button": { Button: "button" },
    "@/lib/utils": {
      cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
    },
    "lucide-react": new Proxy({}, { get: () => () => null }),
    "./api": {
      alwaysAllowCommand: async (project: string, command: string) =>
        void allowed.push([project, command]),
    },
    "./approval": approvalModule,
    "./child-types": childTypes,
    "./panel-controller": { useCodingPanel: () => ({ open() {} }) },
    "./project-files-api": { projectFilesApi: {} },
    "./subagent": subagentModule,
    "./question-flow": questionFlow,
    "./ui": {
      DiffCount: () => null,
      NumberedOptionCard: (props: CardProps) => {
        card = props;
        return null;
      },
    },
    "./workspace-model": workspaceModel,
  },
);

function decide(
  req: NativeUserRequest,
  typed: string | null = null,
  goal = false,
  queue = { index: 0, total: 1, previous: null, next: null } as {
    index: number;
    total: number;
    previous: string | null;
    next: string | null;
  },
) {
  const target = { subscription: "s", user_request_id: req.id };
  const sent: { answers: NativeAnswer[] }[] = [];
  const log: string[] = [];
  const shown: string[] = [];
  let answers: NativeAnswer[] = [
    {
      question_id: "approve_tool_execution",
      selected_options: [],
      freeform_text: typed,
    },
  ];
  const run = {
    childView: {
      subscribe: () => () => {},
      getSnapshot: () => ({ attempts: [] }),
    },
    editAnswer: (_target: unknown, next: NativeAnswer[]) => {
      answers = next;
    },
    answer: async () => void sent.push({ answers }),
    changePermissions: async (change: unknown) =>
      void log.push(JSON.stringify(change)),
    showRequest: (id: string) => void shown.push(id),
  };
  const render = () => {
    card = null;
    portals.length = 0;
    const form = {
      target,
      question: req,
      answers,
      status: "waiting",
      error: null,
    };
    const state = {
      connection: "connected",
      stopping: null,
      answerTargets: [target],
      terminalPermissions: {
        kind: "ready",
        permissions: {
          terminal: "ask",
          edits: "allow",
          allowEditsUntilGoalEnds: false,
        },
      },
      native: {
        info: { cwd: "/home/me/code/studio" },
        goal: goal ? { phase: "active" } : null,
      },
    };
    renderToStaticMarkup(
      React.createElement(PendingApproval, {
        decision: { kind: "approval", approval: approval(req), form, queue },
        state,
        run,
        slots: { input: {}, action: {} },
        focusOnArrival: false,
        onReleaseFocus: () => {},
      } as never),
    );
    assert.ok(card, "the card rendered");
    return card as CardProps;
  };
  /** A key pressed in the empty composer input, as the card maps it. */
  const press = async (key: string) => {
    const shown = render();
    const action = optionKeyAction(
      { key, metaKey: false, ctrlKey: false, altKey: false, shiftKey: false },
      shown.options,
      shown.defaultSelected,
      Boolean(typed),
    );
    if (action?.kind === "choose")
      shown.onChoose(shown.options[action.index], action.via);
    await new Promise((resolve) => setImmediate(resolve));
    return action;
  };
  const textarea = () => {
    render();
    const find = (
      node: unknown,
    ): React.ReactElement<Record<string, unknown>> | null => {
      if (!node || typeof node !== "object" || !("props" in node)) return null;
      const element = node as React.ReactElement<Record<string, unknown>>;
      if (element.type === "textarea") return element;
      const children = ([] as unknown[]).concat(element.props.children ?? []);
      return children.map(find).find(Boolean) ?? null;
    };
    const found = portals.map(find).find(Boolean);
    assert.ok(found, "the decision owns the composer input");
    return found.props;
  };
  return {
    sent,
    log,
    shown,
    press,
    textarea,
    render,
    selected: () => sent.at(-1)?.answers[0],
  };
}

const gitStatus = () =>
  shell("git status --short", {
    effect: "read_only",
    outside_project: false,
    always_allow: "git status",
  });

test("digits, Enter and Esc answer the approval from the empty input", async () => {
  const one = decide(gitStatus());
  await one.press("1");
  assert.deepEqual(one.selected(), {
    question_id: "approve_tool_execution",
    selected_options: ["Approve"],
    freeform_text: null,
  });
  const enter = decide(gitStatus());
  await enter.press("Enter");
  assert.deepEqual(
    enter.selected()?.selected_options,
    ["Approve"],
    "Enter takes the selected Allow once",
  );
  const esc = decide(gitStatus());
  await esc.press("Escape");
  assert.deepEqual(esc.selected()?.selected_options, ["Deny"]);
  const three = decide(gitStatus());
  await three.press("3");
  assert.deepEqual(three.selected()?.selected_options, ["Deny"]);
});

test("Enter on a destructive command denies, because Deny is selected", async () => {
  const rm = decide(
    shell("rm -rf ~/x", {
      effect: "deletes",
      outside_project: true,
      always_allow: null,
    }),
  );
  await rm.press("Enter");
  assert.deepEqual(rm.selected()?.selected_options, ["Deny"]);
});

test("Always allow stores the command for this project, then allows it once", async () => {
  allowed.length = 0;
  const always = decide(gitStatus());
  await always.press("2");
  assert.deepEqual(allowed, [["/home/me/code/studio", "git status --short"]]);
  assert.deepEqual(always.selected()?.selected_options, ["Approve"]);
});

test("allowing edits until the goal ends grants it before the edit goes ahead", async () => {
  const edit = decide(
    request({
      tool: "edit_file",
      cwd: "/p",
      reason: "",
      input: {
        path: "a.py",
        old_string: "a",
        new_string: "b",
        replace_all: false,
      },
    }),
    null,
    true,
  );
  await edit.press("2");
  assert.deepEqual(edit.log, [
    JSON.stringify({ allow_edits_until_goal_ends: true }),
  ]);
  assert.deepEqual(edit.selected()?.selected_options, ["Approve"]);
});

test("typing hands the keys to the input, and Enter denies with the text as the reason", async () => {
  const typed = decide(gitStatus(), "Use git diff instead");
  assert.equal(await typed.press("1"), null, "a typed digit is text");
  assert.equal(typed.sent.length, 0);
  let prevented = false;
  const props = typed.textarea();
  (props.onKeyDown as (event: unknown) => void)({
    key: "Enter",
    shiftKey: false,
    nativeEvent: { isComposing: false },
    preventDefault: () => {
      prevented = true;
    },
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(prevented, true);
  assert.deepEqual(typed.selected(), {
    question_id: "approve_tool_execution",
    selected_options: ["Deny"],
    freeform_text: "Use git diff instead",
  });
  assert.equal(props.placeholder, "Or tell the agent what to do instead…");
});

test("Shift+Enter and an empty input never send", async () => {
  const empty = decide(gitStatus());
  const props = empty.textarea();
  (props.onKeyDown as (event: unknown) => void)({
    key: "Enter",
    shiftKey: false,
    nativeEvent: { isComposing: false },
    preventDefault() {},
  });
  const typed = decide(gitStatus(), "x");
  (typed.textarea().onKeyDown as (event: unknown) => void)({
    key: "Enter",
    shiftKey: true,
    nativeEvent: { isComposing: false },
    preventDefault() {},
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(empty.sent.length + typed.sent.length, 0);
});

test("several pending requests page as 1 of n, and paging shows the neighbour", () => {
  const first = decide(gitStatus(), null, false, {
    index: 0,
    total: 2,
    previous: null,
    next: "ur-next",
  });
  const pager = first.render().pager;
  assert.equal(pager?.index, 0);
  assert.equal(pager?.total, 2);
  assert.equal(pager?.onPrevious, null);
  pager?.onNext?.();
  assert.deepEqual(first.shown, ["ur-next"]);
  assert.equal(decide(gitStatus()).render().pager, null, "one request has no pager");
});
