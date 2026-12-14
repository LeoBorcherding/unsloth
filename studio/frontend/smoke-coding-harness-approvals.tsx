// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Composer decisions for smoke-coding-harness.html: the real decision views inside a composer
// shell, over fixture run state. Copy here is fixture content.

import { createChildView } from "@/features/coding/child-view";
import { ComposerFooter } from "@/features/coding/composer-footer";
import { composerToolbarChips } from "@/features/coding/composer-toolbar";
import {
  ComposerDecisionHost,
  decisionOwnsInput,
} from "@/features/coding/composer-decisions";
import type { CodingRun, CodingRunState } from "@/features/coding/run-session";
import type {
  AnswerTarget,
  NativeAnswer,
  NativeState,
  NativeUserRequest,
} from "@/features/coding/run-types";
import { TerminalPermissionMenu } from "@/features/coding/terminal-permission-pill";
import {
  type ComposerDecision,
  composerDecision,
  composerPlaceholder,
} from "@/features/coding/workspace-model";
import { Paperclip, Square } from "lucide-react";
import { useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";
import { childAttempt, runState } from "./tests/helpers/coding-fixtures";

// The edit approval reads its file through the Files route to number its lines.
const downloadPy = `${"# download worker\n".repeat(42)}    hdrs = {}\n    r = http.get(url, stream=True)\n    return r\n`;
const pageFetch = window.fetch.bind(window);
window.fetch = (input, init) =>
  String(input).includes("/api/coding/project/file")
    ? Promise.resolve(
        Response.json({
          kind: "text",
          path: "hub/workers/download.py",
          size: downloadPy.length,
          revision: "smoke",
          offset: 0,
          next_offset: null,
          text: downloadPy,
        }),
      )
    : pageFetch(input, init);

const approvalQuestion = {
  id: "approve_tool_execution",
  prompt: "Allow?",
  allow_multiple: false,
  options: [
    { label: "Approve", description: "" },
    { label: "Deny", description: "" },
  ],
};

/** Run state with these requests pending, oldest first, each with an empty draft. */
function pending(
  requests: NativeUserRequest[],
  native: Partial<NativeState> = {},
): CodingRunState {
  const targets = requests.map((request) => ({
    subscription: "s",
    user_request_id: request.id,
  }));
  return runState(
    {
      answerTargets: targets,
      answerForms: requests.map((request, index) => ({
        target: targets[index],
        question: request,
        answers: request.questions.map((question) => ({
          question_id: question.id,
          selected_options: [],
          freeform_text: null,
        })),
        status: "waiting",
        error: null,
      })),
      terminalPermissions: {
        kind: "ready",
        permissions: {
          terminal: "ask",
          edits: "ask",
          allowEditsUntilGoalEnds: false,
        },
      },
    },
    { active_request: "r1", user_requests: requests, ...native },
  );
}

const waiting = (
  request: Omit<NativeUserRequest, "id" | "source">,
  native: Partial<NativeState> = {},
) => pending([{ id: "u1", source: { kind: "main" }, ...request }], native);

const runner = childAttempt("runner", {
  presentation: {
    agent_id: "runner",
    attempt: 1,
    agent: "Test runner",
    description: "Run the slow hub tests",
    status: "running",
  },
});

/** A run whose answers stay on the page, so typing and paging can be tried by hand. */
function useFixtureRun(initial: CodingRunState) {
  const [state, setState] = useState(initial);
  const [run] = useState(() => {
    const never = () => new Promise<never>(() => {});
    const view = createChildView("chat", {
      readEntries: never,
      readPublicEntry: never,
      readChild: never,
    });
    view.capture([runner], []);
    view.setConnected(true);
    return {
      childView: view,
      editAnswer: (target: AnswerTarget, answers: NativeAnswer[]) =>
        setState((prior) => ({
          ...prior,
          answerForms: prior.answerForms.map((form) =>
            form.target.user_request_id === target.user_request_id
              ? { ...form, answers }
              : form,
          ),
        })),
      showRequest: (id: string) =>
        setState((prior) => ({ ...prior, shownRequest: id })),
      answer: async () => {},
      changePermissions: async () => {},
      decidePlan: async () => {},
      setMode: async () => {},
    } as unknown as CodingRun;
  });
  return { state, run };
}

/** The composer shell as the Coding composer lays it out, with its input and action slots,
 * or the plain prompt when nothing is decided. */
export function Composer({ initial }: { initial: CodingRunState }) {
  const { state, run } = useFixtureRun(initial);
  const [input, setInput] = useState<HTMLElement | null>(null);
  const [action, setAction] = useState<HTMLElement | null>(null);
  const decision = composerDecision(state);
  return (
    <div
      className="unsloth-composer-surface"
      data-testid="coding-composer-surface"
    >
      {decision && (
        <ComposerDecisionHost<ComposerDecision["kind"]>
          decision={decision}
          state={state}
          run={run}
          slots={{ input, action }}
          focusOnArrival={false}
          onReleaseFocus={() => {}}
        />
      )}
      <div className="unsloth-composer-line" data-expanded="true">
        <div ref={setInput} className="contents" />
        {!decisionOwnsInput(decision) && (
          <div className="coding-prompt-editor">
            <textarea
              rows={1}
              aria-label="Coding prompt"
              placeholder={composerPlaceholder(state, decision)}
              className="aui-composer-input unsloth-composer-input"
            />
          </div>
        )}
        <div className="unsloth-composer-left">
          <button
            type="button"
            aria-label="Attach images"
            className="flex size-8 items-center justify-center rounded-full text-muted-foreground"
          >
            <Paperclip className="size-4.5" aria-hidden="true" />
          </button>
          {composerToolbarChips.map(({ id, Chip }) => (
            <Chip key={id} state={state} run={run} />
          ))}
        </div>
        <div className="aui-composer-action-wrapper flex min-w-0 shrink items-center gap-1">
          <span className="px-2.5 font-heading text-ui-13p5 font-medium">
            Qwen3.6-35B-A3B{" "}
            <span className="font-normal text-muted-foreground">High</span>
          </span>
          {state.native?.active_request && (
            <button
              type="button"
              aria-label="Stop"
              className="ml-1 grid size-8 place-items-center rounded-full bg-secondary"
            >
              <Square className="size-2.5 fill-current" aria-hidden="true" />
            </button>
          )}
          <span ref={setAction} className="contents" />
        </div>
      </div>
    </div>
  );
}

const shellRequest = (
  id: string,
  source: NativeUserRequest["source"],
  command: string,
  reason: string,
  policy: NonNullable<NativeUserRequest["approval"]>["policy"],
): NativeUserRequest => ({
  id,
  source,
  approval: {
    tool: "shell",
    cwd: "/home/me/code/unsloth-studio",
    reason,
    input: { command },
    policy,
  },
  questions: [approvalQuestion],
});
const gitStatus = shellRequest(
  "u1",
  { kind: "main" },
  "git status --short",
  "To check the working tree for uncommitted changes before editing.",
  { effect: "read_only", outside_project: false, always_allow: "git status" },
);
const slowTests = shellRequest(
  "u2",
  { kind: "child", handle: runner.handle, attempt: runner.attempt },
  "pytest hub/tests -x --runslow",
  "The slow tests cover resuming over a real socket.",
  { effect: "runs_tests", outside_project: false, always_allow: "pytest" },
);

export const approvalSections: SmokeSection[] = [
  {
    id: "approval-command",
    title: "Approval: command (Ask mode, always-allow offered)",
    width: 712,
    render: () => <Composer initial={pending([gitStatus])} />,
  },
  {
    id: "approval-queue",
    title: "Approval: two pending, 1 of 2 with the pager",
    width: 712,
    render: () => <Composer initial={pending([gitStatus, slowTests])} />,
  },
  {
    id: "approval-subagent",
    title: "Approval: asked by a subagent",
    width: 712,
    render: () => <Composer initial={pending([slowTests])} />,
  },
  {
    id: "approval-destructive",
    title: "Approval: destructive and outside the project",
    width: 712,
    render: () => (
      <Composer
        initial={waiting({
          approval: {
            tool: "shell",
            cwd: "/home/me",
            reason:
              "The cached test model looks corrupt; deleting it forces a clean download.",
            input: {
              command: "rm -rf ~/.cache/huggingface/hub/models--tiny-llama",
            },
            policy: {
              effect: "deletes",
              outside_project: true,
              always_allow: null,
            },
          },
          questions: [approvalQuestion],
        })}
      />
    ),
  },
  {
    id: "approval-edit",
    title: "Approval: file edit while a goal is active",
    width: 712,
    render: () => (
      <Composer
        initial={waiting(
          {
            approval: {
              tool: "edit_file",
              cwd: "/home/me/code/unsloth-studio",
              reason:
                "Ask before edits is on, so the user decides on each file edit.",
              input: {
                path: "hub/workers/download.py",
                old_string: "    hdrs = {}\n    r = http.get(url, stream=True)",
                new_string:
                  '    hdrs = {}\n    if state and state.etag:\n        hdrs["Range"] = f"bytes={state.size}-"\n        hdrs["If-Range"] = state.etag\n    r = http.get(url, headers=hdrs, stream=True)',
                replace_all: false,
              },
            },
            questions: [approvalQuestion],
          },
          { goal: { phase: "active" } as NativeState["goal"] },
        )}
      />
    ),
  },
  {
    id: "question",
    title: "Question",
    width: 712,
    render: () => (
      <Composer
        initial={waiting({
          questions: [
            {
              id: "quant",
              prompt: "Which quant should the export default to?",
              allow_multiple: false,
              options: [
                { label: "q4_k_m", description: "Smallest that keeps quality" },
                { label: "q8_0", description: "Near lossless, twice the size" },
              ],
            },
            {
              id: "notes",
              prompt: "Anything else to keep in mind?",
              allow_multiple: false,
              options: [],
            },
          ],
        })}
      />
    ),
  },
  {
    id: "question-beside-request",
    title: "Question pages beside the request pager",
    width: 712,
    render: () => (
      <Composer
        initial={pending([
          {
            id: "u0",
            source: { kind: "main" },
            questions: [
              {
                id: "quant",
                prompt: "Which quant should the export default to?",
                allow_multiple: false,
                options: [
                  {
                    label: "q4_k_m",
                    description: "Smallest that keeps quality",
                  },
                  {
                    label: "q8_0",
                    description: "Near lossless, twice the size",
                  },
                ],
              },
              {
                id: "notes",
                prompt: "Anything else to keep in mind?",
                allow_multiple: false,
                options: [],
              },
            ],
          },
          gitStatus,
        ])}
      />
    ),
  },
  {
    id: "permissions-footer",
    title: "Composer footer permissions: asking before edits, then commands only",
    width: 420,
    render: () => (
      <div>
        {(["ask", "allow"] as const).map((edits) => (
          <ComposerFooter
            key={edits}
            cwd="/home/me/unsloth-studio"
            draftPermissions={
              <TerminalPermissionMenu
                mode="auto"
                edits={edits}
                onChange={() => {}}
                onEditsChange={() => {}}
              />
            }
            conversationId={null}
            state={null}
            run={null}
          />
        ))}
      </div>
    ),
  },
];
