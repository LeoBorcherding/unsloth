// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  createProjectFolderBrowser,
  displayedDirectory,
  folderCrumbs,
  isDriveRoot,
  typedFolder,
} from "../src/features/coding/project-folder-browser.ts";
import type { CodingProjectDirectory } from "../src/features/coding/types.ts";

const directory = (path: string, filter = ""): CodingProjectDirectory => ({
  path,
  parent: "/",
  entries: [],
  truncated: false,
  filter,
  is_git: false,
});
const settle = () => new Promise<void>((resolve) => setImmediate(resolve));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

test("late replies and errors cannot replace a newer typed path", async () => {
  const old = deferred<CodingProjectDirectory>();
  const current = deferred<CodingProjectDirectory>();
  const signals: AbortSignal[] = [];
  const browser = createProjectFolderBrowser((path, signal) => {
    signals.push(signal);
    return path === "/old" ? old.promise : current.promise;
  });
  browser.browse("/old");
  browser.browse("/new");
  assert.equal(signals[0].aborted, true);
  current.resolve(directory("/canonical/new"));
  await settle();
  old.reject(new Error("old request failed"));
  await settle();
  assert.deepEqual(browser.getSnapshot(), {
    status: "ready",
    query: "/new",
    hidden: false,
    directory: directory("/canonical/new"),
  });
  browser.close();
});

test("editing immediately invalidates selection but retains the previous listing while loading", async () => {
  const browser = createProjectFolderBrowser(async (path) => directory(path));
  browser.browse("/first");
  await settle();
  browser.browse("/second", { debounce: true });
  assert.equal(browser.getSnapshot().status, "loading");
  assert.equal(displayedDirectory(browser.getSnapshot())?.path, "/first");
  browser.close();
});

test("rapid typing sends only the final query and closing cancels a scheduled lookup", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const requests: string[] = [];
  const browser = createProjectFolderBrowser(async (path) => {
    requests.push(path);
    return directory("/parent", "partial");
  });
  browser.browse("/pa", { debounce: true });
  browser.browse("/parent/par", { debounce: true });
  t.mock.timers.tick(120);
  await settle();
  assert.deepEqual(requests, ["/parent/par"]);
  assert.equal(browser.getSnapshot().query, "/parent/par");
  assert.equal(displayedDirectory(browser.getSnapshot())?.filter, "partial");
  browser.browse("/never", { debounce: true });
  browser.close();
  t.mock.timers.tick(120);
  await settle();
  assert.deepEqual(requests, ["/parent/par"]);
  assert.equal(browser.getSnapshot().status, "idle");
});

test("closing aborts active reads and ignores a late successful reply", async () => {
  const read = deferred<CodingProjectDirectory>();
  let signal: AbortSignal | undefined;
  const browser = createProjectFolderBrowser((_path, current) => {
    signal = current;
    return read.promise;
  });
  browser.browse("/host");
  browser.close();
  assert.equal(signal?.aborted, true);
  read.resolve(directory("/late"));
  await settle();
  assert.equal(browser.getSnapshot().status, "idle");
});

test("hidden-folder preferences follow subsequent navigation and errors allow retry", async () => {
  const requests: boolean[] = [];
  const browser = createProjectFolderBrowser(async (_path, _signal, hidden) => {
    requests.push(Boolean(hidden));
    if (requests.length === 1) throw new Error("Permission denied");
    return directory("/home");
  });
  browser.browse("/denied", { hidden: true });
  await settle();
  assert.equal(browser.getSnapshot().status, "error");
  browser.browse("~");
  await settle();
  assert.deepEqual(requests, [true, true]);
  assert.equal(browser.getSnapshot().status, "ready");
  browser.close();
});

test("typed names look inside the open folder and full paths stand alone", () => {
  assert.equal(typedFolder("/home/sam/code", "app"), "/home/sam/code/app");
  assert.equal(typedFolder("~", "code/app"), "~/code/app");
  assert.equal(typedFolder("/home/sam", " ~/code "), "~/code");
  assert.equal(typedFolder("/home/sam", "/srv/app"), "/srv/app");
  assert.equal(typedFolder("C:\\code", "D:\\app"), "D:\\app");
  assert.equal(typedFolder("C:\\code", "\\\\nas\\share"), "\\\\nas\\share");
  assert.equal(typedFolder("/home/sam", '"/srv/my app"'), "/srv/my app");
  assert.equal(typedFolder("/home/sam", "  "), "/home/sam");
});

test("breadcrumbs reach the root and fold the start of a long path", () => {
  const values = (path?: string) => {
    const { hidden, shown } = folderCrumbs(path);
    return [hidden, shown].map((part) => part.map((crumb) => crumb.value));
  };
  assert.deepEqual(values("/srv/app"), [[], ["/", "/srv", "/srv/app"]]);
  assert.deepEqual(values("/a/b/c/d"), [
    ["/", "/a"],
    ["/a/b", "/a/b/c", "/a/b/c/d"],
  ]);
  assert.deepEqual(values("/"), [[], ["/"]]);
  assert.deepEqual(values("C:\\code\\app"), [
    [],
    ["C:/", "C:/code", "C:/code/app"],
  ]);
  assert.deepEqual(values(undefined), [[], []]);
});

test("the drive crumb leads to the other drives and each one opens", async () => {
  const requests: string[] = [];
  const row = (name: string) => ({ name, path: name, is_git: false });
  const browser = createProjectFolderBrowser(async (path) => {
    requests.push(path);
    const drive = path.replace("/", "\\");
    return {
      ...directory(drive),
      parent: null,
      entries: [row(drive === "C:\\" ? "D:\\" : "C:\\")],
    };
  });
  const [drive] = folderCrumbs("C:\\code\\app").shown;
  browser.browse(drive.value);
  await settle();
  const other = displayedDirectory(browser.getSnapshot())?.entries[0];
  assert.equal(other?.path, "D:\\");
  assert.ok(isDriveRoot(other.path));
  browser.browse(other.path);
  await settle();
  const opened = displayedDirectory(browser.getSnapshot())?.path;
  assert.equal(opened, "D:\\");
  assert.deepEqual(folderCrumbs(opened), {
    hidden: [],
    shown: [{ label: "D:", value: "D:/" }],
  });
  assert.equal(typedFolder("D:\\", "app"), "D:\\app");
  assert.deepEqual(requests, ["C:/", "D:\\"]);
  assert.ok(!isDriveRoot("C:\\code") && !isDriveRoot("/"));
  browser.close();
});
