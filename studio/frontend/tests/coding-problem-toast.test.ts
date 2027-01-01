// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import type * as ProblemToast from "../src/features/coding/problem-toast.ts";
import { failureShownBelow } from "../src/features/coding/transcript-model.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Options = {
  id: string;
  description?: string;
  action?: { label: string; onClick: () => void };
  onDismiss?: () => void;
  onAutoClose?: () => void;
};
type Call = { kind: string; id?: string; title?: string; options?: Options };

function load() {
  const calls: Call[] = [];
  let refs: { current: unknown }[] = [];
  let effects: { deps: unknown[] }[] = [];
  let ref = 0;
  let effect = 0;
  const failure = loadWithStubs(new URL("../src/features/chat/utils/reply-interrupted-toast.ts", import.meta.url), {
    "@/lib/toast": {
      toast: { error: (title: string, options: Options) => calls.push({ kind: "error", title, options }) },
    },
  });
  const toasts = loadWithStubs<typeof ProblemToast>(
    new URL("../src/features/coding/problem-toast.ts", import.meta.url),
    {
      react: {
        useRef: (current: unknown) => {
          refs[ref] ??= { current };
          return refs[ref++];
        },
        useEffect: (run: () => void, deps: unknown[]) => {
          const before = effects[effect];
          effects[effect++] = { deps };
          if (!before || deps.some((value, at) => !Object.is(value, before.deps[at]))) run();
        },
      },
      "@/features/chat": failure,
      "@/lib/toast": {
        toast: {
          error: (title: string, options: Options) => calls.push({ kind: "error", title, options }),
          dismiss: (id: string) => calls.push({ kind: "dismiss", id }),
        },
      },
    },
  );
  return {
    ...toasts,
    /** A chat switch: the hooks start over, the module doesn't. */
    remount() {
      refs = [];
      effects = [];
    },
    /** One render, and the toasts it made. */
    render(hook: (module: typeof ProblemToast) => void) {
      ref = 0;
      effect = 0;
      hook(toasts);
      return calls.splice(0);
    },
  };
}

test("a problem's first sentence is the toast's title and the rest goes under it", () => {
  const { problemToastParts } = load();
  assert.deepEqual(
    problemToastParts("Submission storage unavailable. No prompt was sent. Quota exceeded"),
    { title: "Submission storage unavailable", description: "No prompt was sent. Quota exceeded" },
  );
  assert.deepEqual(problemToastParts("a.bin is too large\nb.bin is empty"), {
    title: "a.bin is too large",
    description: "b.bin is empty",
  });
  for (const one of ["Choose a model before sending.", "Unknown error", "Can't open v1.2 of app.py"])
    assert.deepEqual(problemToastParts(one), { title: one, description: undefined });
});

test("one problem is one toast: a redraw never repeats it, a new one replaces it, its end takes it down", () => {
  const view = load();
  const show = (message: string | null | undefined) =>
    view.render((toasts) => toasts.useProblemToast("code-run", message));
  assert.deepEqual(show(null), [], "nothing to take down yet");
  const [first] = show("Stop failed.");
  assert.equal(first.options?.id, "code-run");
  assert.deepEqual(show("Stop failed."), []);
  assert.deepEqual(show(undefined), [], "reading again says nothing");
  assert.deepEqual(show("Stop failed."), [], "and the same answer is not news");
  assert.equal(show("Model change rejected.")[0].options?.id, "code-run");
  assert.deepEqual(show(null), [{ kind: "dismiss", id: "code-run" }]);
  assert.equal(show("Stop failed.").length, 1, "failing again is news");
});

test("a problem every chat finds again is told once until it is over", () => {
  const view = load();
  const show = (message: string | null) =>
    view.render((toasts) => toasts.useProblemToast("code-storage", message, { shared: true }));
  assert.equal(show("Storage is full.").length, 1);
  view.remount();
  assert.deepEqual(show(null), []);
  assert.deepEqual(show("Storage is full."), [], "switching chats does not repeat it");
  show(null);
  assert.equal(show("Storage is full.").length, 1);
});

test("closing a toast clears its own problem, and Retry clears it before retrying", () => {
  const view = load();
  const events: string[] = [];
  const show = (message: string) =>
    view.render((toasts) =>
      toasts.useProblemToast("code-model", message, {
        clear: () => events.push("clear"),
        retry: () => events.push("retry"),
      }))[0].options!;
  const old = show("Out of memory.");
  const now = show("Unload refused.");
  old.onDismiss?.();
  assert.deepEqual(events, [], "a replaced toast leaves the newer problem alone");
  assert.equal(now.action?.label, "Retry");
  now.action?.onClick();
  assert.deepEqual(events.splice(0), ["clear", "retry"]);
  now.onAutoClose?.();
  assert.deepEqual(events, ["clear"]);
});

test("a failed reply is Chat's toast when it happens, and quiet when its chat is opened later", () => {
  const view = load();
  const failed = { request_id: "one", error: "The provider refused it." };
  const show = (live: boolean, completion: typeof failed | null, saidElsewhere = false) =>
    view.render((toasts) => toasts.useFailedReplyToast(live, completion, saidElsewhere));
  show(false, null);
  assert.deepEqual(show(true, failed), [], "an earlier failure has only its block");
  const [toast] = show(true, { ...failed, request_id: "two" });
  assert.deepEqual([toast.title, toast.options], [
    "Response interrupted",
    { id: "code-reply", description: "The provider refused it.", duration: 8000 },
  ]);
  assert.deepEqual(show(true, { ...failed, request_id: "two" }), []);
  assert.deepEqual(show(true, { ...failed, request_id: "three" }, true), [], "a refused model says it");
  assert.deepEqual(show(true, { ...failed, request_id: "three" }), [], "and does not say it late");
});

test("the transcript's own failure line gives way to the block under the latest turn", () => {
  const row = { id: "n", entry_id: "n", kind: "notice" as const, request_id: "one", text: "The request failed. Studio's runtime diagnostics have the details." };
  const state = (requests: string[], error: string | null = "Refused") => ({
    stopping: null,
    completion: { request_id: "one", stop_reason: "error", error },
    native: { active_request: null, requests: requests.map((id) => ({ id, status: "failed" })) },
  }) as unknown as Parameters<typeof failureShownBelow>[1];
  assert.equal(failureShownBelow(row, state(["one"])), true);
  assert.equal(failureShownBelow(row, state(["one", "two"])), false, "an older turn keeps its line");
  assert.equal(failureShownBelow(row, state(["one"], null)), false, "without a block the line stays");
  assert.equal(failureShownBelow({ ...row, text: "Compacted" }, state(["one"])), false);
  const saved = { ...row, request_id: null, text: "The request failed." };
  const ask = { id: "u", entry_id: "u", kind: "user" as const, text: "Again" };
  const withRows = (rows: object[], more = {}) => ({ ...state(["one"]), rows, ...more }) as Parameters<typeof failureShownBelow>[1];
  assert.equal(failureShownBelow(saved, withRows([ask, saved])), true, "saved rows don't name their turn");
  assert.equal(failureShownBelow(saved, withRows([saved, ask])), false);
  assert.equal(failureShownBelow(saved, withRows([ask, saved], { acceptedSubmission: {} })), false);
});
