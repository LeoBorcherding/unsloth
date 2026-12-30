// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const tags = new Proxy({}, { get: (_, name) => String(name) });

async function folderRows(project: string | null) {
  const { ProjectPicker } = loadWithStubs<{ ProjectPicker: Parameters<typeof open>[0] }>(
    new URL("../src/features/coding/project-picker.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "lucide-react": tags,
      "@/components/ui/command": tags,
      "@/components/ui/dropdown-menu": tags,
      "@/components/ui/non-modal-dropdown-menu": tags,
      "@/lib/utils": { cn: (...names: unknown[]) => names.filter(Boolean).join(" ") },
      "./api": { codingRequest: async () => ({ json: async () => [] }) },
      "./project-name": { projectName: (path: string) => path.split("/").pop() },
    },
  );
  let browsed = 0;
  const view = open(ProjectPicker, () => ({
    triggerRef: { current: {} },
    project,
    onSelect() {},
    onBrowse: () => browsed++,
    disabled: false,
  }));
  await view.settle();
  for (const row of view.find("DropdownMenuItem")) row.props.onSelect();
  view.close();
  return browsed;
}

test("the project menu has one row that opens the folder box, with or without a project", async () => {
  assert.equal(await folderRows(null), 1);
  assert.equal(await folderRows("/home/sam/code/calculator"), 1);
});
