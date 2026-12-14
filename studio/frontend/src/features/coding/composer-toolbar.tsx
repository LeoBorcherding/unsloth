// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ComponentType } from "react";
import { planModeChip } from "./plan-mode-chip";
import { goalDraftChip } from "./goal-draft";
import type { CodingRun, CodingRunState } from "./run-session";

/** A chip in the composer toolbar, after attach and the terminal pill. It
 * renders null when it has nothing to show. */
export interface ToolbarChip {
  id: string;
  Chip: ComponentType<{ state: CodingRunState; run: CodingRun }>;
}

export const composerToolbarChips: readonly ToolbarChip[] = [
  planModeChip,
  goalDraftChip,
];
