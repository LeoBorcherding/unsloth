// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type {
  ChildAttempt,
  ChildEnd,
  ChildStatus,
} from "../src/features/coding/child-types.ts";
import {
  agentIcon,
  agentInput,
  agentLine,
  agentTitle,
  canDirect,
  endedAgents,
} from "../src/features/coding/subagent.ts";
import {
  summarySubagents,
  toSubagent,
  toSubagents,
} from "../src/features/coding/workspace-model.ts";
import { childAttempt } from "./helpers/coding-fixtures.ts";

const agent = (status: ChildStatus, extra = {}) =>
  toSubagent(childAttempt("agent-1", { status, ...extra }));

test("Stop and the message composer are offered only while the agent can act on them", () => {
  for (const status of ["queued", "running"] as const)
    assert.equal(canDirect(agent(status), true), true, status);
  for (const status of [
    "completed",
    "failed",
    "deadline",
    "stopped",
    "interrupted",
  ] as const)
    assert.equal(canDirect(agent(status), true), false, status);
  assert.equal(
    canDirect({ ...agent("running"), status: "waiting" }, true),
    true,
    "an agent waiting on the user can still be stopped or told something",
  );
  assert.equal(
    canDirect(agent("running", { historical: true }), true),
    false,
    "an attempt never observed live",
  );
  assert.equal(canDirect(agent("running"), false), false, "while disconnected");
});

test("a row shows what the agent is doing before its task, and a failure over both", () => {
  const task = { description: "Run the hub tests" };
  assert.equal(
    agentLine(agent("running", { ...task, activity: "Read: server.py" })),
    "Read: server.py",
  );
  assert.equal(
    agentLine(agent("running", { ...task, activity: "thinking" })),
    "Thinking",
  );
  assert.equal(agentLine(agent("running", task)), "Run the hub tests");
  assert.equal(
    agentLine(
      agent("completed", { ...task, activity: "No other retry paths" }),
    ),
    "No other retry paths",
  );
  assert.equal(
    agentLine(agent("failed", { ...task, activity: "provider error" })),
    "Failed · Run the hub tests",
  );
  assert.equal(
    agentLine(
      agent("running", { ...task, activity: "stale", historical: true }),
    ),
    "Run the hub tests",
  );
});

test("an agent that did not complete says who or what ended it", () => {
  const task = { description: "Run the hub tests", activity: "Stopped" };
  const ended = (
    status: ChildStatus,
    kind: ChildEnd["kind"],
    message: string | null = null,
  ) => agent(status, { ...task, ended_by: { kind, message } });
  assert.deepEqual(
    [
      ended("stopped", "user"),
      ended("stopped", "parent"),
      ended("stopped", "conversation"),
      ended("stopped", "goal"),
      ended("failed", "failure", "Provider returned 500\n  retrying `chat`"),
      ended("failed", "failure"),
      ended("deadline", "deadline"),
      ended("interrupted", "restart"),
    ].map(agentLine),
    [
      "You stopped this agent",
      "Stopped by its parent agent",
      "Stopped along with the chat",
      "Stopped when its goal paused or ended",
      "Failed: Provider returned 500 retrying chat",
      "Failed",
      "Ran out of time",
      "Interrupted by a restart",
    ],
  );
  assert.equal(
    agentLine({ ...ended("stopped", "user"), label: "Fix the parser" }),
    "Fix the parser · You stopped this agent",
  );
  // An end the harness did not record reads as before.
  assert.equal(agentLine(agent("stopped", task)), "Stopped");
  assert.equal(agentLine(agent("failed", task)), "Failed · Run the hub tests");
});

test("ended agents count as finished, stopped or failed by how they ended", () => {
  const counts = (attempts: ChildAttempt[]) =>
    endedAgents(toSubagents(attempts, []))
      .map(({ count, word }) => `${count} ${word}`)
      .join(" · ");
  const end = (kind: ChildEnd["kind"], message: string | null = null) => ({
    ended_by: { kind, message },
  });
  assert.equal(
    counts([
      childAttempt("a", { status: "completed" }),
      childAttempt("b", { status: "stopped", ...end("user") }),
      childAttempt("c", { status: "failed", ...end("failure", "boom") }),
      childAttempt("d", { status: "running" }),
    ]),
    "1 finished · 1 stopped · 1 failed",
  );
  assert.equal(
    counts([
      childAttempt("a", { status: "stopped", ...end("goal") }),
      childAttempt("b", { status: "interrupted", ...end("restart") }),
      childAttempt("c", { status: "deadline", ...end("deadline") }),
    ]),
    "2 stopped · 1 failed",
    "a restart interrupts an agent, it does not fail it",
  );
  assert.equal(
    counts([childAttempt("a", { status: "interrupted" })]),
    "1 failed",
    "with no recorded end, the status decides",
  );
});

test("a row's line is one line of plain text, whatever Markdown the agent wrote", () => {
  assert.equal(
    agentLine(
      agent("completed", {
        description: "Run the tests",
        activity:
          "**Test run result:** `python3 -m pytest -q tests`\n\n- *1 failed*, 2 passed in [tests](tests/)",
      }),
    ),
    "Test run result: python3 -m pytest -q tests 1 failed, 2 passed in tests",
  );
  assert.equal(
    agentLine(agent("running", { description: "## Read `textkit/__init__.py`" })),
    "Read textkit/__init__.py",
  );
});

test("a stopped agent ended without finishing its task, so it never shows a check", () => {
  const stopped = agent("stopped", { activity: "Stopped" });
  assert.equal(stopped.status, "stopped");
  assert.notEqual(agentIcon[stopped.status], agentIcon.done);
});

test("an agent's own transcript names who each input came from", () => {
  assert.deepEqual(
    agentInput(
      "<user_guidance>\nThe user, not your parent agent, sent you this message:\nCheck the fixture.\nThen report.\n</user_guidance>",
    ),
    { from: "you", text: "Check the fixture.\nThen report." },
  );
  const brief =
    "<delegated_task>\n## Objective\nRun `pytest hub/tests`.\nReport each failure.\n\n## Scope\nNo edits\n</delegated_task>";
  assert.deepEqual(agentInput(brief), {
    from: "parent",
    kind: "task",
    text: "Run `pytest hub/tests`.\nReport each failure.",
    full: brief,
  });
  assert.deepEqual(agentInput("Look at workers too."), {
    from: "parent",
    kind: "message",
    text: "Look at workers too.",
    full: null,
  });
});

test("subagents of one profile are told apart by the task the parent gave each, never by a raw id", () => {
  const attempts = [
    childAttempt("a", { profile: "general-purpose", description: "Fix the parser", activity: "Read: core.py" }),
    childAttempt("b", { profile: "general-purpose", description: "Update the README" }),
    childAttempt("c", { profile: "explore", description: "Map the CLI" }),
    childAttempt("c", { attempt: 2, profile: "explore", description: "Map the CLI" }),
  ];
  const agents = toSubagents(attempts, []);
  assert.deepEqual(
    agents.map((agent) => [agentTitle(agent), agentLine(agent)]),
    [
      ["General purpose · Fix the parser", "Fix the parser · Read: core.py"],
      ["General purpose · Update the README", "Update the README"],
      ["Explore", "Map the CLI"],
      ["Explore", "Map the CLI"],
    ],
    "a retry of one subagent is not a second one",
  );
  // A view of one attempt is named against the whole chat.
  assert.equal(
    agentTitle(toSubagents([attempts[1]], [], attempts)[0]),
    "General purpose · Update the README",
  );
  assert.equal(agentTitle(toSubagents([attempts[1]], [])[0]), "General purpose");
  const listed = summarySubagents({
    children: [
      { handle: "a", attempt: 1, profile: "general-purpose", label: "Fix the parser", activity: null },
      { handle: "b", attempt: 1, profile: "general-purpose", label: "Update the README", activity: null },
    ],
    waiting: [],
  } as unknown as Parameters<typeof summarySubagents>[0]);
  assert.deepEqual(listed.map(agentTitle), [
    "General purpose · Fix the parser",
    "General purpose · Update the README",
  ]);
});

test("a subagent whose time and tokens were never measured shows neither, not zero", () => {
  const restored = toSubagent(
    childAttempt("a", {
      status: "completed",
      presentation: { agent_id: "a", attempt: 1, agent: "Explore", description: "Map the CLI", status: "completed", tokens: 0, elapsed_ms: 0 },
    } as Parameters<typeof childAttempt>[1]),
  );
  assert.deepEqual([restored.elapsedMs, restored.tokens], [null, null]);
  const measured = toSubagent(
    childAttempt("b", {
      presentation: { agent_id: "b", attempt: 1, agent: "Explore", description: "Map the CLI", status: "running", tokens: 1200, elapsed_ms: 4000 },
    } as Parameters<typeof childAttempt>[1]),
  );
  assert.deepEqual([measured.elapsedMs, measured.tokens], [4000, 1200]);
});
