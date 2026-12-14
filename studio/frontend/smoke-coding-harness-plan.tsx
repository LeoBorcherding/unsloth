// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// /plan surfaces for smoke-coding-harness.html: the real transcript, decision, strips and panel
// over fixture rows and run state. Copy here is fixture content.

import { SidebarProvider } from "@/components/ui/sidebar";
import { CodingWorkspace } from "@/features/coding/coding-workspace";
import { stripViews } from "@/features/coding/dock-strips";
import {
  type PanelTarget,
  useCodingPanel,
} from "@/features/coding/panel-controller";
import { PlanCard } from "@/features/coding/plan-card";
import type { NativePlan } from "@/features/coding/plan-types";
import type { CodingRun, CodingRunState } from "@/features/coding/run-session";
import type { CodingRow, ToolOutcome } from "@/features/coding/run-types";
import { TranscriptBlocks } from "@/features/coding/transcript";
import {
  latestWindow,
  projectTranscript,
} from "@/features/coding/transcript-model";
import { dockStrips } from "@/features/coding/workspace-model";
import { useEffect, useState } from "react";
import { Composer } from "./smoke-coding-harness-approvals";
import type { SmokeSection } from "./smoke-coding-harness-main";
import { runState, todoList } from "./tests/helpers/coding-fixtures";

const draft = `# GGUF export for merged LoRA checkpoints
## Approach
Write our own GGUF writer for the merged weights.
## Delivery Plan
### 1. Merge the adapter and save a temp checkpoint \`export/merge.py\`
### 2. Write GGUF tensors \`export/gguf.py\`
`;
const revised = `# GGUF export for merged LoRA checkpoints
## Approach
Merge the adapter into the base weights in memory, write a temporary checkpoint, then hand it to the llama.cpp converter and quantize. Reuse the existing export queue so progress shows in Library.
## Delivery Plan
### 1. Merge the adapter and save a temp checkpoint \`export/merge.py\`
### 2. Run the converter with the chosen quant \`export/gguf.py\`
### 3. Add GGUF to the export dialog \`ExportDialog.tsx\`
### 4. Round-trip test on a tiny Llama \`test_gguf.py\`
`;

/** A plan as the harness asks for it: sections, and stages with bodies. */
const harnessShaped = `# Resume interrupted downloads
## Summary
Keep the partial file and its ETag, and resume with a Range request instead of starting over.
## Design
\`download.py\` streams into a temporary file and deletes it on any socket error. Keep it, record the ETag beside it, and send \`Range\` with \`If-Range\` on the next attempt.
## Delivery Plan
### 1. Keep partial downloads \`hub/workers/download.py\`
Stop deleting the temporary file on error; write \`.etag\` next to it. Done when a killed download leaves both files.
### 2. Resume with a Range request
Send \`Range\` and \`If-Range\` when both files exist; fall back to a full download on 200.
### 3. Cover it with a dropped-connection test \`hub/tests/test_resume.py\`
Drop the fixture server mid-stream and assert the second attempt asks for the remaining bytes.
## Verification
Run \`pytest hub/tests -q\`.
`;

const plan = (
  markdown: string,
  status: NativePlan["status"],
  id = "gguf",
): NativePlan => ({
  id,
  name: "GGUF export for merged LoRA checkpoints",
  path: "/home/me/unsloth-studio/.mimir/plans/gguf-export.md",
  markdown,
  status,
  revision: `${status}:${markdown.length}`,
  clipped: false,
  action_disabled_reason: null,
});

let rowId = 0;
const read = (path: string): CodingRow => {
  const id = `read-${++rowId}`;
  return {
    id,
    kind: "tool",
    request_id: "plan-request",
    tool: {
      invocation_id: id,
      call_id: id,
      request_id: "plan-request",
      name: "read_file",
      title: `Read ${path}`,
      status: "completed",
      output: "",
      clipped: false,
      quiet: false,
      row_group: null,
      display_kind: "file_read",
    },
  };
};
const heldWrite: CodingRow = {
  id: "write",
  kind: "tool",
  request_id: "plan-request",
  tool: {
    invocation_id: "write",
    call_id: "write",
    request_id: "plan-request",
    name: "write_file",
    title: "Write export/gguf.py",
    status: "failed",
    output:
      "Plan mode is read-only: 'write_file' cannot change files until the user approves the plan.",
    outcome: { kind: "failed", reason: null },
    clipped: false,
    quiet: false,
    row_group: null,
    display_kind: "file_change",
  },
};
const at = (time: string) => `2026-12-01T${time}:00.000Z`;
const planRow = (
  id: string,
  record: NativePlan,
  time: string | null = null,
): CodingRow => ({
  id,
  kind: "plan",
  text: "",
  at: time && at(time),
  plan: record,
});

const rows: CodingRow[] = [
  {
    id: "ask",
    kind: "user",
    request_id: "first",
    at: at("10:11"),
    text: "Add GGUF export for merged LoRA checkpoints",
  },
  {
    id: "quant",
    kind: "user",
    request_id: "first",
    at: at("10:11"),
    text: "q4_k_m",
    answer: {
      request_id: "first",
      user_request_id: "quant",
      answers: [
        {
          question_id: "quant",
          selected_options: ["q4_k_m"],
          freeform_text: null,
        },
      ],
      questions: [
        {
          id: "quant",
          prompt: "Which quantization should the export default to?",
          allow_multiple: false,
          options: [
            { label: "q4_k_m", description: "Smaller" },
            { label: "q8_0", description: "Closer to full precision" },
          ],
        },
      ],
    },
  },
  planRow("v1", plan(draft, "review_pending"), "10:12"),
  {
    id: "feedback",
    kind: "user",
    request_id: "plan-request",
    at: at("10:20"),
    text: "Use the llama.cpp converter instead of writing our own",
  },
  ...[
    "export/merge.py",
    "export/queue.py",
    "export/dialog.py",
    "ExportDialog.tsx",
    "library/jobs.py",
    "tests/test_export.py",
    "convert.py",
    "README.md",
    "pyproject.toml",
  ].map(read),
  heldWrite,
  planRow("v2", plan(revised, "review_pending"), "10:21"),
];

export const planning = (status: NativePlan["status"]) =>
  runState(
    {
      rows:
        status === "review_pending"
          ? rows
          : [...rows, planRow("accepted", plan(revised, status), "10:24")],
    },
    {
      configuration: {
        provider: "local",
        model: "model",
        reasoning: null,
        mode: status === "review_pending" ? "plan" : "build",
      },
      plan: { ...plan(revised, status), version: 2 },
      todos:
        status === "review_pending"
          ? null
          : todoList([
              [
                "completed",
                "Merge the adapter and save a temp checkpoint `export/merge.py`",
              ],
              [
                "in_progress",
                "Run the converter with the chosen quant `export/gguf.py`",
                "Running the converter",
              ],
              ["pending", "Add GGUF to the export dialog `ExportDialog.tsx`"],
              ["pending", "Round-trip test on a tiny Llama `test_gguf.py`"],
            ]),
    },
  );

function Transcript() {
  const state = planning("review_pending");
  return (
    <div className="flex flex-col gap-3.5">
      <TranscriptBlocks
        blocks={projectTranscript(rows, latestWindow(null))}
        run={null}
        currentPlan={state.native?.plan}
      />
    </div>
  );
}

const command = (
  id: string,
  argument: string,
  outcome: ToolOutcome,
  output: string,
): CodingRow => ({
  id,
  kind: "tool",
  request_id: "denials",
  tool: {
    invocation_id: id,
    call_id: id,
    request_id: "denials",
    name: "shell",
    title: argument,
    argument,
    status: "failed",
    output,
    outcome,
    clipped: false,
    quiet: false,
    row_group: null,
    display_kind: "shell",
  },
});
const denialRows: CodingRow[] = [
  {
    id: "denials-ask",
    kind: "user",
    request_id: "denials",
    text: "Clean the build and rerun the tests",
  },
  command(
    "d1",
    "rm -rf build",
    { kind: "denied", reason: "keep the build folder" },
    "The user denied this tool call and said: keep the build folder",
  ),
  command(
    "d2",
    "cp dist/app ~/bin/app",
    { kind: "refused", reason: "Writes outside the project are off." },
    "Tool execution denied: Writes outside the project are off.",
  ),
  command(
    "d3",
    "pytest -q",
    { kind: "failed", reason: null },
    "1 failed, 12 passed",
  ),
  command(
    "d5",
    "npm run dev",
    { kind: "cancelled", reason: null },
    "VITE ready in 412 ms",
  ),
  {
    id: "denials-reply",
    kind: "assistant",
    request_id: "denials",
    text: "I left the build folder in place.",
  },
  command(
    "d4",
    "rm -rf build/cache",
    { kind: "denied", reason: null },
    "The user denied this tool call.",
  ),
];

function Denials() {
  return (
    <div className="flex flex-col gap-3.5">
      <TranscriptBlocks
        blocks={projectTranscript(denialRows, latestWindow(null))}
        run={null}
        currentPlan={null}
      />
    </div>
  );
}

function fixtureRun(state: CodingRunState): CodingRun {
  return {
    subscribe: () => () => {},
    getSnapshot: () => state,
    decidePlan: async () => {},
  } as unknown as CodingRun;
}

/** The strips as the dock shows them, in the model's order. */
function Strips({ state }: { state: CodingRunState }) {
  const run = fixtureRun(state);
  return (
    <>
      {dockStrips(state).map((strip) => {
        if (strip.kind !== "plan") return null;
        const View = stripViews.plan;
        return <View key={strip.kind} strip={strip} state={state} run={run} />;
      })}
    </>
  );
}

function Opens({ targets }: { targets: PanelTarget[] }) {
  const panel = useCodingPanel();
  // biome-ignore lint/correctness/useExhaustiveDependencies: Opens once, after layout, like a person clicking.
  useEffect(() => {
    const timer = setTimeout(() => {
      for (const target of targets) panel.open(target);
    }, 200);
    return () => clearTimeout(timer);
  }, []);
  return null;
}

function Panel({ state }: { state: CodingRunState }) {
  const [run] = useState(() => fixtureRun(state));
  return (
    <SidebarProvider className="min-h-0">
      <div className="flex h-[700px] w-[1000px] overflow-hidden rounded-2xl border border-coding-border">
        <CodingWorkspace run={run} project={null} conversation={null}>
          <div className="flex-1 bg-background" />
          <Opens targets={[{ kind: "plan" }]} />
        </CodingWorkspace>
      </div>
    </SidebarProvider>
  );
}

const stripPlan = (status: NativePlan["status"]) => {
  const state = planning(status);
  // A plan whose card is not on this page, as when it has scrolled away.
  const native = state.native?.plan;
  return native
    ? {
        ...state,
        rows: state.rows.map((row) =>
          row.plan ? { ...row, plan: { ...row.plan, id: "strip" } } : row,
        ),
        native: state.native && {
          ...state.native,
          plan: { ...native, id: "strip" },
        },
      }
    : state;
};

const resumePlan = {
  ...plan(harnessShaped, "review_pending", "resume"),
  name: "Resume interrupted downloads",
};

export const planSections: SmokeSection[] = [
  {
    id: "plan-card-folded",
    title: "A long plan folds with a fade",
    width: 732,
    render: () => (
      <TranscriptBlocks
        blocks={projectTranscript(
          [planRow("long", resumePlan)],
          latestWindow(null),
        )}
        run={null}
        currentPlan={resumePlan}
      />
    ),
  },
  {
    id: "plan-transcript",
    title: "Plan in the transcript",
    width: 732,
    render: () => <Transcript />,
  },
  {
    id: "plan-implemented-elsewhere",
    title: "Plan handed to a fresh chat, as the source chat shows it",
    width: 732,
    render: () => (
      <PlanCard
        plan={{
          ...plan(revised, "saved_stopped"),
          implemented_in: "fresh-chat",
        }}
        version={2}
        current={true}
      />
    ),
  },
  {
    id: "transcript-denials",
    title: "Denied, refused and failed commands",
    width: 732,
    render: () => <Denials />,
  },
  {
    id: "plan-decision",
    title: "Plan decision, Plan mode chip",
    width: 732,
    render: () => <Composer initial={planning("review_pending")} />,
  },
  {
    id: "plan-panel",
    title: "Plan in the side panel, building",
    width: 1040,
    render: () => <Panel state={planning("implementing")} />,
  },
  {
    id: "plan-strips",
    title: "Plan ready after scrolling past the card; building",
    width: 732,
    render: () => (
      <div className="flex flex-col gap-3">
        <Strips state={stripPlan("review_pending")} />
        <Strips state={stripPlan("implementing")} />
      </div>
    ),
  },
];
