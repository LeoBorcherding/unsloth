// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  lineDiff,
  parsePlan,
  planHistory,
  planProgress,
  stageLabel,
  stageStatuses,
} from "../src/features/coding/plan-model.ts";
import type { NativePlan } from "../src/features/coding/plan-types.ts";
import type { CodingRow } from "../src/features/coding/run-types.ts";
import type { TodoSnapshot } from "../src/features/coding/todos.ts";

const harnessPlan = `# GGUF export
## Summary
Merge, then convert.

## Delivery Plan
### 1. Merge the adapter
Write \`export/merge.py\` and keep \`q4_k_m\` as the default.

### 2. Run the converter in \`export/gguf.py\`
Calls the converter, see \`export/merge.py\`.

\`\`\`md
### 3. not a stage
\`\`\`

### 3. Round-trip test
No files.

## Risks and Assumptions
None.`;

test("stages are the Delivery Plan headings, titled as the harness seeds them, with the file each names", () => {
  const plan = parsePlan(harnessPlan);
  assert.deepEqual(
    plan.stages?.map(({ title, file }) => [title, file]),
    [
      ["Merge the adapter", "export/merge.py"],
      ["Run the converter in `export/gguf.py`", "export/gguf.py"],
      ["Round-trip test", null],
    ],
  );
  assert.match(plan.stages?.[1].detail ?? "", /### 3\. not a stage/);
  assert.equal(plan.files, 2);
  assert.deepEqual(
    plan.parts.map((part) => (part.kind === "steps" ? "steps" : part.title)),
    ["Summary", "steps", "Risks and Assumptions"],
  );
});

test("a numbered Delivery Plan list is a stage list too", () => {
  const plan = parsePlan(
    "# Fix\n## Delivery\n1. **Patch `src/a.rs`**\n   then rebuild\n2) Test\n\nnot a stage\n- item",
  );
  assert.deepEqual(
    plan.stages?.map(({ title, detail, file }) => ({ title, detail, file })),
    [
      { title: "Patch `src/a.rs`", detail: "then rebuild", file: "src/a.rs" },
      { title: "Test", detail: "not a stage\n- item", file: null },
    ],
  );
});

test("text above the first Delivery Plan stage stays with the steps", () => {
  const intro = (markdown: string) =>
    parsePlan(markdown).parts.find((part) => part.kind === "steps");
  assert.deepEqual(
    intro(
      "# Ship\n## Delivery Plan\nRun these against staging only.\n### 1. Deploy\nGo.\n",
    ),
    { kind: "steps", intro: "Run these against staging only." },
  );
  assert.deepEqual(
    intro(
      "# Ship\n## Delivery\nRun these against staging only.\n\n1. Deploy\n2. Verify\n",
    ),
    { kind: "steps", intro: "Run these against staging only." },
  );
  assert.deepEqual(intro("# Ship\n## Delivery\n1. Deploy\n"), {
    kind: "steps",
    intro: "",
  });
});

test("a step's label drops a trailing file chip only with the dash or colon that leads into it", () => {
  const plan = parsePlan(
    "# CLI\n## Delivery\n1. **Entry point** — `textkit/__main__.py`\n2. Tests: `tests/test_cli.py`\n3. Read `a.py` and `b.py` first\n4. Add unit tests in `tests/test_cli.py`\n5. `setup.py`",
  );
  assert.deepEqual(plan.stages?.map(stageLabel), [
    "Entry point",
    "Tests",
    "Read `a.py` and `b.py` first",
    "Add unit tests in `tests/test_cli.py`",
    "`setup.py`",
  ]);
});

test("a plan without stages has no steps and keeps every section", () => {
  const sections = parsePlan(
    "# Idea\n## Summary\nJust thoughts.\n## Notes\n1. one\n",
  );
  assert.equal(sections.stages, null);
  assert.equal(sections.files, 0);
  assert.deepEqual(
    sections.parts.map((part) => part.kind === "section" && part.title),
    ["Summary", "Notes"],
  );
  const bare = parsePlan("---\nkind: plan\n---\nJust do the thing.");
  assert.equal(bare.stages, null);
  assert.deepEqual(bare.parts, [
    { kind: "section", title: null, markdown: "Just do the thing." },
  ]);
  assert.deepEqual(parsePlan("   ").parts, []);
});

test("a file chip needs a folder or a source file extension", () => {
  const files = (code: string) =>
    parsePlan(`# P\n## Delivery Plan\n### Step \`${code}\`\n`).stages?.[0].file;
  for (const path of ["ExportDialog.tsx", "test_gguf.py", "a/b", "docs/README"])
    assert.equal(files(path), path);
  for (const other of [
    "q4_k_m",
    "os.path",
    "1.2.3",
    "pytest -x",
    "--out/x",
    "v2",
  ])
    assert.equal(files(other), null, other);
});

const plan = (
  markdown: string,
  status: NativePlan["status"] = "review_pending",
): NativePlan => ({
  id: "p1",
  name: "Plan",
  path: "",
  markdown,
  status,
  revision: `${status}:${markdown.length}`,
});
const user = (id: string, text: string): CodingRow => ({
  id,
  kind: "user",
  text,
});
const answer = (id: string, text: string): CodingRow => ({
  id,
  kind: "user",
  text,
  answer: {
    request_id: "r",
    user_request_id: id,
    answers: [{ question_id: id, selected_options: [text], freeform_text: null }],
    questions: [{ id, prompt: `Question ${id}?`, allow_multiple: false, options: [{ label: text, description: "" }] }],
  },
});
const planRow = (id: string, record: NativePlan): CodingRow => ({
  id,
  kind: "plan",
  text: "",
  plan: record,
});

test("revisions are distinct text in order, each caused by the user's message before it", () => {
  const rows: CodingRow[] = [
    user("u0", "Earlier chat"),
    answer("a0", "unrelated"),
    user("u1", "Plan GGUF export"),
    answer("a1", "q4_k_m"),
    planRow("v1", plan("# A")),
    user("u2", "Use the llama.cpp converter"),
    answer("a2", "keep the queue"),
    { ...answer("a4", "saved before questions"), answer: { request_id: "r", user_request_id: "a4", answers: [], questions: null } },
    planRow("v2", plan("# B")),
    planRow("accepted", plan("# B", "accepted")),
    answer("a3", "after the plan"),
    planRow("other", { ...plan("# C"), id: "p2" }),
  ];
  const history = planHistory(rows, "p1");
  assert.deepEqual(
    history?.revisions.map(({ feedback, plan }) => [feedback, plan.status]),
    [
      [null, "review_pending"],
      ["Use the llama.cpp converter", "accepted"],
    ],
  );
  assert.deepEqual(history?.decisions, [
    { prompt: "Question a1?", choices: ["q4_k_m"], text: null },
    { prompt: "Question a2?", choices: ["keep the queue"], text: null },
  ]);
  assert.equal(planHistory(rows, "missing"), null);
});

test("each revision carries when it was proposed, the feedback's time and when it was approved; live rows have none", () => {
  const at = (row: CodingRow, time: string | null): CodingRow => ({
    ...row,
    at: time && `2026-12-01T${time}:00.000Z`,
  });
  const history = planHistory(
    [
      at(planRow("v1", plan("# A")), "10:12"),
      at(user("u2", "Use the converter"), "10:20"),
      at(planRow("v2", plan("# B")), "10:21"),
      at(planRow("accepted", plan("# B", "accepted")), "10:24"),
      at(planRow("implementing", plan("# B", "implementing")), "10:25"),
    ],
    "p1",
  );
  assert.deepEqual(
    history?.revisions.map(({ at, feedbackAt, approvedAt }) => [
      at,
      feedbackAt,
      approvedAt,
    ]),
    [
      ["2026-12-01T10:12:00.000Z", null, null],
      [
        "2026-12-01T10:21:00.000Z",
        "2026-12-01T10:20:00.000Z",
        "2026-12-01T10:24:00.000Z",
      ],
    ],
    "approval is the first accepting record, not a later one",
  );
  const live = planHistory(
    [
      at(planRow("v1", plan("# A")), null),
      at(planRow("accepted", plan("# A", "accepted")), null),
    ],
    "p1",
  );
  assert.deepEqual(
    [live?.revisions[0].at, live?.revisions[0].approvedAt],
    [null, null],
  );
});

test("a lifecycle record without text keeps the revision's text", () => {
  const history = planHistory(
    [planRow("v1", plan("# A")), planRow("saved", plan("", "saved_stopped"))],
    "p1",
  );
  assert.equal(history?.revisions.length, 1);
  assert.equal(history?.revisions[0].plan.markdown, "# A");
  assert.equal(history?.revisions[0].plan.status, "saved_stopped");
});

const stages = parsePlan(harnessPlan).stages ?? [];
const todos = (
  ...items: [string, TodoSnapshot["items"][number]["status"]][]
): TodoSnapshot => ({
  items: items.map(([step, status], index) => ({
    number: index + 1,
    step,
    label: step,
    status,
    blockedBy: [],
  })),
  nextStep: null,
});

test("step progress comes from the task list seeded with the stage titles", () => {
  const statuses = stageStatuses(
    stages,
    todos(
      ["Merge the adapter", "completed"],
      ["Run the converter in `export/gguf.py`", "in_progress"],
      ["Round-trip test", "pending"],
    ),
  );
  assert.deepEqual(statuses, ["done", "active", "pending"]);
  assert.deepEqual(planProgress(statuses ?? []), {
    total: 3,
    done: 1,
    active: 1,
    step: 2,
  });
  assert.deepEqual(planProgress(["done", "done", "pending"]), {
    total: 3,
    done: 2,
    active: null,
    step: 3,
  });
  assert.equal(planProgress(["done", "done"]).step, 2);
});

test("a task list that is not the plan's gives no step progress", () => {
  assert.equal(stageStatuses(stages, null), null);
  assert.equal(
    stageStatuses(stages, todos(["Merge the adapter", "completed"])),
    null,
  );
  assert.equal(
    stageStatuses(
      stages,
      todos(
        ["Something else", "completed"],
        ["Two", "pending"],
        ["Three", "pending"],
      ),
    ),
    null,
  );
  assert.equal(
    stageStatuses(
      stages,
      todos(
        ["Merge the adapter", "completed"],
        ["Something else", "in_progress"],
        ["Round-trip test", "pending"],
      ),
    ),
    null,
    "an item in progress matches its stage too",
  );
});

test("comparing revisions marks removed and added lines", () => {
  assert.deepEqual(lineDiff("a\nb\nc\n", "a\nx\nc"), [
    { kind: "same", text: "a" },
    { kind: "removed", text: "b" },
    { kind: "added", text: "x" },
    { kind: "same", text: "c" },
  ]);
});
