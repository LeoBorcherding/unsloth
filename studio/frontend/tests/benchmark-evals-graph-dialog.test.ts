// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const dialog = readFileSync(
  new URL(
    "../src/features/benchmark/components/benchmark-graph-dialog.tsx",
    import.meta.url,
  ),
  "utf8",
);

test("run order is derived during render, not set from inside useMemo", () => {
  assert.doesNotMatch(dialog, /useMemo\(\(\) => \{\s*setOrderedIds/);
  assert.match(
    dialog,
    /const runIds = useMemo\(\s*\(\) => reconcileOrder\(orderedIds, selectedRuns\)/,
  );
});

test("each generated chart's object URL is revoked when replaced or on close", () => {
  assert.match(
    dialog,
    /useEffect\(\s*\(\) => \{\s*if \(!preview\) return;\s*return \(\) => URL\.revokeObjectURL\(preview\.url\);\s*\},\s*\[preview\],?\s*\)/,
  );
});
