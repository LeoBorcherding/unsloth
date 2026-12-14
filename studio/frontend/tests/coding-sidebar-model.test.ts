// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  type ChatActivity,
  applySummaryEvent,
  openChatActivity,
} from "../src/features/coding/coding-sidebar/activity.ts";
import { createChatGitCache } from "../src/features/coding/coding-sidebar/git-cache.ts";
import {
  reportChat,
  useLiveChats,
} from "../src/features/coding/coding-sidebar/live.ts";
import {
  type ChatRow,
  DEFAULT_DISPLAY,
  type DisplayPrefs,
  type SidebarInput,
  type SidebarSection,
  chatUnread,
  sectionRows,
  sidebarSections,
} from "../src/features/coding/coding-sidebar/model.ts";
import type { ConversationSummary } from "../src/features/coding/run-types.ts";
import type {
  CodingChatGit,
  CodingChatMeta,
  CodingListedConversation,
} from "../src/features/coding/types.ts";
import {
  type Subagent,
  type WaitReason,
  deriveWorkspace,
} from "../src/features/coding/workspace-model.ts";
import { childAttempt, runState, todoList } from "./helpers/coding-fixtures.ts";

const chat = (
  id: string,
  cwd: string | null = "/work/studio",
  meta: Partial<CodingChatMeta> = {},
  title: string | null = `Chat ${id}`,
): CodingListedConversation => ({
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
  updated_at: null,
});

const subagent = (
  id: string,
  status: Subagent["status"],
  name = id,
): Subagent => ({
  id,
  identity: { handle: id, attempt: 1 },
  name,
  task: `Task of ${id}`,
  label: null,
  status,
  activity: null,
  model: null,
  tokens: null,
  elapsedMs: 38_000,
  readOnly: false,
  end: null,
});

const activity = (overrides: Partial<ChatActivity> = {}): ChatActivity => ({
  waits: [],
  running: false,
  doing: null,
  subagents: [],
  model: null,
  turnEndedAt: null,
  updatedAt: null,
  ...overrides,
});

function sections(
  conversations: CodingListedConversation[],
  {
    prefs = {},
    ...rest
  }: Partial<Omit<SidebarInput, "prefs">> & {
    prefs?: Partial<DisplayPrefs>;
  } = {},
) {
  return sidebarSections({
    conversations,
    activity: {},
    git: {},
    openId: null,
    collapsed: new Set(),
    ...rest,
    prefs: { ...DEFAULT_DISPLAY, ...prefs },
  });
}

const allChats = (list: SidebarSection[]): ChatRow[] =>
  list.flatMap((section) =>
    section.kind === "projects"
      ? section.projects.flatMap((project) => project.chats)
      : section.chats,
  );
const find = (list: SidebarSection[], id: string) => {
  const row = allChats(list).find((item) => item.id === id);
  assert.ok(row, `row ${id} is drawn`);
  return row;
};
const order = (list: SidebarSection[]) => allChats(list).map((row) => row.id);

test("a waiting subagent makes its chat and its project need you, over running and unread", () => {
  const waits: WaitReason[] = [
    { kind: "approval", from: { subagentId: "runner" }, requestId: "u1" },
  ];
  const list = sections(
    [chat("a", "/work/studio", { unread: true }), chat("b")],
    {
      activity: {
        a: activity({
          waits,
          subagents: [
            subagent("runner", "waiting", "Test runner"),
            subagent("explore", "running", "Explore"),
            subagent("done", "done"),
            subagent("halted", "stopped"),
            subagent("broken", "failed"),
            subagent("restored", "unknown"),
          ],
        }),
        b: activity({ running: true }),
      },
    },
  );
  assert.equal(list[0].kind, "projects");
  const project = list[0].kind === "projects" ? list[0].projects[0] : null;
  assert.equal(project?.needsYou, true);
  const row = find(list, "a");
  assert.equal(row.status.kind, "waiting");
  assert.deepEqual(row.secondLine, {
    kind: "needs_you",
    text: "Test runner needs approval",
  });
  assert.deepEqual(
    row.subagents.map((agent) => [agent.name, agent.status, agent.wait]),
    [
      ["Test runner", "waiting", "approval"],
      ["Explore", "running", null],
      ["restored", "unknown", null],
    ],
  );
  assert.deepEqual(
    row.endedSubagents.map(({ count, word }) => `${count} ${word}`),
    ["1 finished", "1 stopped", "1 failed"],
    "a stopped or failed agent is not counted as finished",
  );
  assert.equal(find(list, "b").status.kind, "running");
});

test("running outranks a finished turn nobody has read; a quiet chat is idle", () => {
  const list = sections(
    [
      chat("run", null, { unread: true }),
      chat("read", null, { unread: true }),
      chat("quiet", null),
    ],
    { activity: { run: activity({ running: true }) } },
  );
  assert.equal(find(list, "run").status.kind, "running");
  assert.equal(find(list, "read").status.kind, "done_unread");
  assert.equal(find(list, "quiet").status.kind, "idle");
  const project = sections([chat("a"), chat("b")]);
  assert.equal(
    project[0].kind === "projects" && project[0].projects[0].needsYou,
    false,
  );
});

test("the chat's own need names what it waits for", () => {
  const needs = (reason: WaitReason["kind"]) =>
    find(
      sections([chat("a")], {
        activity: {
          a: activity({
            waits: [
              reason === "approval" || reason === "question"
                ? { kind: reason, from: "main", requestId: "u" }
                : { kind: reason, from: "main" },
            ],
          }),
        },
      }),
      "a",
    ).secondLine;
  assert.deepEqual(needs("approval"), {
    kind: "needs_you",
    text: "Needs approval",
  });
  assert.deepEqual(needs("question"), {
    kind: "needs_you",
    text: "Has a question",
  });
  assert.deepEqual(needs("plan"), {
    kind: "needs_you",
    text: "Plan ready for review",
  });
  assert.deepEqual(needs("goal_blocked"), {
    kind: "needs_you",
    text: "Goal blocked",
  });
});

test("the comfortable second line shows the first enabled match; compact has none", () => {
  const git: Record<string, CodingChatGit> = {
    a: { branch: "fix/cache", additions: 42, deletions: 0, worktree: true },
  };
  const line = (
    secondLine: Partial<DisplayPrefs["secondLine"]>,
    doing: string | null = "Building · step 2 of 4",
    extra: Partial<DisplayPrefs> = {},
  ) =>
    find(
      sections([chat("a")], {
        activity: {
          a: activity({ running: true, doing, model: "local-coder" }),
        },
        git,
        prefs: {
          ...extra,
          secondLine: { ...DEFAULT_DISPLAY.secondLine, ...secondLine },
        },
      }),
      "a",
    ).secondLine;
  assert.deepEqual(line({}), { kind: "doing", text: "Building · step 2 of 4" });
  assert.deepEqual(line({ doing: false }), {
    kind: "branch",
    name: "fix/cache",
    additions: 42,
    deletions: null,
  });
  assert.deepEqual(line({ doing: false, diff: false }), {
    kind: "branch",
    name: "fix/cache",
    additions: null,
    deletions: null,
  });
  assert.deepEqual(line({ doing: false, branch: false }), {
    kind: "branch",
    name: null,
    additions: 42,
    deletions: null,
  });
  assert.equal(line({ doing: false, branch: false, diff: false }), null);
  assert.deepEqual(
    line({ doing: false, branch: false, diff: false, model: true }),
    {
      kind: "model",
      model: "local-coder",
    },
  );
  assert.deepEqual(line({ doing: true, model: true }, null), {
    kind: "branch",
    name: "fix/cache",
    additions: 42,
    deletions: null,
  });
  assert.equal(line({}, "Building", { density: "compact" }), null);
  // An unknown branch or zero lines never show.
  assert.equal(
    find(
      sections([chat("z")], {
        git: {
          z: { branch: null, additions: 0, deletions: null, worktree: false },
        },
      }),
      "z",
    ).secondLine,
    null,
  );
});

test("grouped by project: one group per folder, chats without one under Chats", () => {
  const list = sections([
    chat("a", "/work/studio"),
    chat("b", "/work/zoo/"),
    chat("c", null),
    chat("d", "/work/studio"),
  ]);
  assert.deepEqual(
    list.map((section) => section.kind),
    ["projects", "chats"],
  );
  const projects = list[0].kind === "projects" ? list[0].projects : [];
  assert.deepEqual(
    projects.map((project) => [
      project.name,
      project.path,
      project.count,
      project.chats.map((row) => row.id),
    ]),
    [
      ["studio", "/work/studio", 2, ["a", "d"]],
      ["zoo", "/work/zoo/", 1, ["b"]],
    ],
  );
  assert.deepEqual(
    list[1].kind === "chats" && list[1].chats.map((row) => row.id),
    ["c"],
  );
  assert.deepEqual(
    sections([chat("c", null)]).map((section) => section.kind),
    ["chats"],
  );
  const named = (cwd: string) => {
    const [section] = sections([chat("w", cwd)]);
    return section.kind === "projects" ? section.projects[0].name : null;
  };
  assert.equal(named("C:\\work\\repo\\"), "repo");
  assert.equal(named("/"), "/");
});

test("a chat in a worktree sits in the group of its repository's project", () => {
  const worktree = {
    ...chat("w", "/work/.studio.mimir-worktrees/v2-goal"),
    project: "/work/studio",
  };
  const [section] = sections([chat("a", "/work/studio"), worktree]);
  assert.ok(section.kind === "projects");
  assert.deepEqual(
    section.projects.map((project) => [
      project.name,
      project.chats.map((row) => [row.id, row.cwd]),
    ]),
    [
      [
        "studio",
        [
          ["a", "/work/studio"],
          ["w", "/work/.studio.mimir-worktrees/v2-goal"],
        ],
      ],
    ],
  );
});

test("grouped by status: needs you, running, finished, idle, leaving out empty groups", () => {
  const list = sections(
    [
      chat("idle"),
      chat("unread", "/w", { unread: true }),
      chat("busy"),
      chat("ask"),
    ],
    {
      prefs: { groupBy: "status" },
      activity: {
        busy: activity({ running: true }),
        ask: activity({
          waits: [{ kind: "question", from: "main", requestId: "u" }],
        }),
      },
    },
  );
  assert.deepEqual(
    list.map(
      (section) =>
        section.kind === "status" && [
          section.status,
          section.chats.map((row) => row.id),
        ],
    ),
    [
      ["needs_you", ["ask"]],
      ["running", ["busy"]],
      ["finished", ["unread"]],
      ["idle", ["idle"]],
    ],
  );
  assert.deepEqual(
    sections([chat("idle")], { prefs: { groupBy: "status" } }).map(
      (section) => section.kind === "status" && section.status,
    ),
    ["idle"],
  );
});

test("not grouped: one list of every chat", () => {
  const list = sections([chat("a", "/one"), chat("b", null)], {
    prefs: { groupBy: "none" },
  });
  assert.deepEqual(
    list.map((section) => section.kind),
    ["chats"],
  );
  assert.deepEqual(order(list), ["a", "b"]);
  assert.deepEqual(sections([], { prefs: { groupBy: "none" } }), []);
});

test("pinned chats lead, then chats that need you when asked, then last activity or title", () => {
  const conversations = [
    chat("new", null, {}, "beta"),
    chat("asks", null, {}, "Delta"),
    chat("pinned", null, { pinned: true }, "zeta"),
    chat("old", null, {}, "Alpha"),
  ];
  const asks = { asks: activity({ waits: [{ kind: "plan", from: "main" }] }) };
  assert.deepEqual(order(sections(conversations, { activity: asks })), [
    "pinned",
    "asks",
    "new",
    "old",
  ]);
  assert.deepEqual(
    order(
      sections(conversations, {
        activity: asks,
        prefs: { needsYouFirst: false },
      }),
    ),
    ["pinned", "new", "asks", "old"],
  );
  assert.deepEqual(
    order(
      sections(conversations, {
        prefs: { orderBy: "title", needsYouFirst: false },
      }),
    ),
    ["pinned", "old", "new", "asks"],
  );
  // A known last-activity time orders newest first.
  const timed = [
    { ...chat("x", null), updated_at: 10 },
    { ...chat("y", null), updated_at: 30 },
  ];
  assert.deepEqual(order(sections(timed)), ["y", "x"]);
  // Projects follow their first chat; by title they go by name.
  const projects = (orderBy: DisplayPrefs["orderBy"]) =>
    sections([chat("a", "/zoo"), chat("b", "/apps")], {
      prefs: { orderBy },
    }).flatMap((section) =>
      section.kind === "projects"
        ? section.projects.map((project) => project.name)
        : [],
    );
  assert.deepEqual(projects("activity"), ["zoo", "apps"]);
  assert.deepEqual(projects("title"), ["apps", "zoo"]);
});

test("archived chats show only when asked; a renamed chat shows its new name", () => {
  const conversations = [
    chat("kept", null, { title: "Mine" }),
    chat("archived", null, { archived: true }),
    chat("untitled", null, {}, null),
  ];
  assert.deepEqual(order(sections(conversations)), ["kept", "untitled"]);
  const shown = sections(conversations, { prefs: { showArchived: true } });
  assert.deepEqual(order(shown), ["kept", "archived", "untitled"]);
  assert.equal(find(shown, "archived").archived, true);
  assert.equal(find(shown, "kept").title, "Mine");
  assert.equal(find(shown, "untitled").title, "Untitled chat");
});

test("subagent rows hang under their chat; finished ones fold into one row; the toggle hides them", () => {
  const busy = {
    a: activity({
      running: true,
      subagents: [subagent("one", "running"), subagent("two", "done")],
    }),
  };
  const rows = sections([chat("a"), chat("b")], { activity: busy }).flatMap(
    sectionRows,
  );
  assert.deepEqual(
    rows.map((row) => [
      row.kind,
      row.kind === "subagent"
        ? row.last
        : row.kind === "chat"
          ? row.threaded
          : null,
    ]),
    [
      ["project", null],
      ["chat", true],
      ["subagent", false],
      ["finished", null],
      ["chat", false],
    ],
  );
  const hidden = sections([chat("a")], {
    activity: busy,
    prefs: { subagents: false },
  });
  assert.deepEqual(
    sectionRows(hidden[0]).map((row) => row.kind),
    ["project", "chat"],
  );
  const collapsed = sections([chat("a")], {
    activity: busy,
    collapsed: new Set(["/work/studio"]),
  });
  assert.deepEqual(
    sectionRows(collapsed[0]).map((row) => row.kind),
    ["project"],
  );
  assert.equal(
    collapsed[0].kind === "projects" && collapsed[0].projects[0].collapsed,
    true,
  );
});

test("a turn that ends after the user last looked is unread, unless they are looking now", () => {
  const meta: CodingChatMeta = {
    title: null,
    pinned: false,
    archived: false,
    unread: false,
    seen_at: 1000,
  };
  assert.equal(chatUnread(meta, 2000, false), true);
  assert.equal(chatUnread(meta, 2000, true), false);
  assert.equal(chatUnread(meta, 500, false), false);
  assert.equal(chatUnread(meta, null, false), false);
  assert.equal(chatUnread({ ...meta, seen_at: null }, 500, false), true);
  assert.equal(chatUnread({ ...meta, unread: true }, null, true), true);
  const list = sections([chat("left", null, { seen_at: 1000 })], {
    activity: { left: activity({ turnEndedAt: 2000 }) },
  });
  assert.equal(find(list, "left").status.kind, "done_unread");
});

test("the open chat reports its plan step or current task while it runs", () => {
  const tasks = todoList([
    ["completed", "Find it"],
    ["in_progress", "Fix the retry"],
    ["pending", "Test it"],
    ["pending", "Ship it"],
  ]);
  const running = {
    active_request: "r1",
    requests: [{ id: "r1", status: "running" as const, submission_key: null }],
  };
  const report = (
    todos: ReturnType<typeof todoList>[],
    native: Parameters<typeof runState>[1] = running,
  ) => {
    const run = runState({}, { todos: todos[0] ?? null, ...native });
    return openChatActivity(
      deriveWorkspace({
        conversationId: "chat",
        run,
        children: [],
        git: null,
        finishedUnread: false,
      }),
      run,
    );
  };
  const building = report([tasks], {
    ...running,
    plan: {
      id: "p",
      name: "Retry plan",
      path: "/p.md",
      markdown: "",
      status: "implementing",
      revision: "1",
      clipped: false,
      action_disabled_reason: null,
    },
  });
  assert.equal(building.doing, "Building · step 2 of 4");
  assert.equal(building.running, true);
  assert.equal(building.model, "model");
  assert.equal(report([tasks]).doing, "Fix the retry");
  assert.equal(report([]).doing, null);
  const idle = report([tasks], {});
  assert.equal(idle.running, false);
  assert.equal(idle.doing, null);
  const asking = report([], {
    ...running,
    user_requests: [
      {
        id: "u",
        questions: [],
        approval: {
          tool: "bash",
          cwd: "/",
          reason: "",
          input: { command: "ls" },
        },
        source: { kind: "main" },
      },
    ],
  });
  assert.deepEqual(asking.waits, [
    { kind: "approval", from: "main", requestId: "u" },
  ]);
  assert.equal(asking.turnEndedAt, null);
});

test("branch summaries are read once per chat within a minute and again when its work stops", async () => {
  const reads: string[] = [];
  let clock = 0;
  let release = () => {};
  const cache = createChatGitCache(
    (id) =>
      new Promise((resolve) => {
        reads.push(id);
        release = () =>
          resolve({
            branch: `${id}-branch`,
            additions: null,
            deletions: null,
            worktree: false,
          });
      }),
    () => clock,
  );
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  cache.want("a", true);
  cache.want("a", true);
  assert.deepEqual(reads, ["a"], "one request in flight per chat");
  release();
  await settle();
  assert.equal(cache.getSnapshot().a?.branch, "a-branch");
  clock = 59_000;
  cache.want("a", true);
  assert.deepEqual(reads, ["a"], "reused within a minute");
  cache.want("a", false);
  assert.deepEqual(reads, ["a", "a"], "read again when it stops running");
  release();
  await settle();
  clock = 200_000;
  cache.want("a", false);
  assert.deepEqual(reads, ["a", "a", "a"], "read again once stale");
  // Stopping while a read is out reads once more after it.
  cache.want("b", true);
  cache.want("b", false);
  assert.deepEqual(reads.slice(3), ["b"]);
  release();
  await settle();
  assert.deepEqual(reads.slice(3), ["b", "b"]);
});

test("the open chat's report reaches the list once per change and leaves with the chat", () => {
  let changes = 0;
  const stop = useLiveChats.subscribe(() => changes++);
  const report = { activity: activity({ running: true }), git: null };
  reportChat("a", report);
  reportChat("a", { ...report, activity: activity({ running: true }) });
  assert.equal(changes, 1, "an equal report changes nothing");
  assert.equal(useLiveChats.getState().activity.a?.running, true);
  reportChat("a", null);
  reportChat("a", null);
  assert.equal(changes, 2);
  assert.equal(useLiveChats.getState().activity.a, undefined);
  stop();
});

test("a subagent's pending approval in the open chat waits on its row and bubbles up to the chat", () => {
  const run = runState(
    {},
    {
      user_requests: [
        {
          id: "u",
          questions: [],
          approval: { tool: "shell", cwd: "/", reason: "", input: { command: "pytest" } },
          source: { kind: "child", handle: "runner", attempt: 1 },
        },
      ],
    },
  );
  const reported = openChatActivity(
    deriveWorkspace({
      conversationId: "a",
      run,
      children: [childAttempt("runner", { profile: "Test runner" })],
      git: null,
      finishedUnread: false,
    }),
    run,
  );
  const row = find(sections([chat("a")], { activity: { a: reported } }), "a");
  assert.equal(row.status.kind, "waiting");
  assert.deepEqual(row.secondLine, {
    kind: "needs_you",
    text: "Test runner needs approval",
  });
  assert.deepEqual(
    row.subagents.map((agent) => [agent.name, agent.status, agent.wait]),
    [["Test runner", "waiting", "approval"]],
  );
});

const summary = (
  id: string,
  fields: Partial<ConversationSummary> = {},
): ConversationSummary => ({
  conversation_id: id,
  updated_at: "1970-01-01T00:00:02Z",
  running: false,
  waiting: [],
  todos: null,
  children: [],
  ...fields,
});

test("chats that are not open take their status from the summary stream", () => {
  const known = applySummaryEvent(
    {},
    {
      type: "reset",
      summaries: [
        summary("asks", {
          running: true,
          waiting: [
            {
              kind: "approval",
              source: { kind: "child", handle: "agent-1", attempt: 1 },
              request_id: "u1",
            },
          ],
          children: [
            {
              handle: "agent-1",
              attempt: 1,
              label: "Check the export",
              profile: "test-runner",
              activity: "Read: export.py",
            },
          ],
        }),
        summary("works", {
          updated_at: "1970-01-01T00:00:03Z",
          running: true,
          todos: { in_progress: "Writing tests" },
        }),
        summary("ended"),
        summary("seen", { updated_at: "1970-01-01T00:00:00.500Z" }),
        { conversation_id: "broken" },
      ],
    },
  );
  assert.deepEqual(Object.keys(known), ["asks", "works", "ended", "seen"]);
  const list = sections(
    ["asks", "works", "ended", "seen", "open"].map((id) =>
      chat(id, null, { seen_at: 1000 }),
    ),
    { activity: { ...known, open: activity({ running: true }) }, openId: "open" },
  );
  assert.deepEqual(find(list, "asks").status.kind, "waiting");
  assert.deepEqual(find(list, "asks").secondLine, {
    kind: "needs_you",
    text: "Test runner needs approval",
  });
  assert.equal(find(list, "asks").subagents[0].status, "waiting");
  assert.equal(find(list, "works").status.kind, "running");
  assert.deepEqual(find(list, "works").secondLine, {
    kind: "doing",
    text: "Writing tests",
  });
  assert.equal(find(list, "ended").status.kind, "done_unread", "it finished after it was last seen");
  assert.equal(find(list, "seen").status.kind, "idle");
  assert.equal(find(list, "open").status.kind, "running");
  assert.deepEqual(
    order(list),
    ["asks", "works", "ended", "seen", "open"],
    "needs you first, then the newest saved entry",
  );
});

test("a summary replaces that chat's, a closed one drops it, and a reset starts over", () => {
  let known = applySummaryEvent({}, { type: "summary", summary: summary("a", { running: true }) });
  known = applySummaryEvent(known, { type: "summary", summary: summary("b") });
  assert.equal(known.a.running, true);
  known = applySummaryEvent(known, { type: "summary", summary: summary("a") });
  assert.equal(known.a.running, false);
  assert.equal(known.a.turnEndedAt, 2000);
  known = applySummaryEvent(known, { type: "summary_closed", conversation_id: "a" });
  assert.deepEqual(Object.keys(known), ["b"]);
  assert.equal(applySummaryEvent(known, { type: "other" }), known);
  assert.deepEqual(applySummaryEvent(known, { type: "reset", summaries: [] }), {});
});

test("a goal the harness paused needs the person in the list and in the open chat alike; one they paused does not", () => {
  const known = applySummaryEvent(
    {},
    {
      type: "summary",
      summary: summary("a", {
        waiting: [
          { kind: "plan_review", source: { kind: "main" }, request_id: null },
          { kind: "goal_paused", source: { kind: "main" }, request_id: null },
          { kind: "goal_blocked", source: { kind: "main" }, request_id: null },
        ],
      }),
    },
  );
  assert.deepEqual(
    known.a.waits.map((wait) => wait.kind),
    ["plan", "goal_paused", "goal_blocked"],
  );
  const paused = (cause: string) =>
    deriveWorkspace({
      conversationId: "open",
      run: runState({}, {
        goal: {
          id: "g", revision: 1, objective: "Ship it", done_when: [], phase: "paused", cause,
          reason: null, review_gap: null, rounds: 50, max_rounds: 50, started_at: "1970-01-01T00:00:00Z",
          completion: null, alternative: null, accepted_alternatives: [],
        },
      }),
      children: [],
      git: null,
      finishedUnread: false,
    }).status;
  assert.deepEqual(paused("round_limit"), { kind: "waiting", reasons: [{ kind: "goal_paused", from: "main" }] });
  assert.deepEqual(paused("user_input"), { kind: "waiting", reasons: [{ kind: "goal_paused", from: "main" }] });
  assert.equal(paused("user_paused").kind, "idle");
  assert.equal(paused("manual").kind, "idle");
  const turnLimit = applySummaryEvent({}, {
    type: "summary",
    summary: summary("b", { waiting: [{ kind: "goal_paused", source: { kind: "main" }, request_id: null }] }),
  });
  const row = find(sections([chat("b", null)], { activity: turnLimit }), "b");
  assert.equal(row.status.kind, "waiting");
  assert.deepEqual(row.secondLine, { kind: "needs_you", text: "Goal paused" });
});

test("the open chat orders by the time its own state carries", () => {
  const state = runState({}, {
    info: { id: "open", cwd: null, updated_at: "1970-01-01T00:00:05Z" },
  });
  const view = deriveWorkspace({
    conversationId: "open",
    run: state,
    children: [],
    git: null,
    finishedUnread: false,
  });
  const list = sections([{ ...chat("open", null), updated_at: 1000 }, { ...chat("other", null), updated_at: 3000 }], {
    activity: { open: openChatActivity(view, state) },
    openId: "open",
  });
  assert.equal(find(list, "open").updatedAt, 5000);
  assert.deepEqual(order(list), ["open", "other"]);
});
