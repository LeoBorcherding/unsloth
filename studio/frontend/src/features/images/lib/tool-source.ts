// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WorkflowId } from "../workflows";

export const toolTakesStage = ({
  next,
  open,
  stageId,
  source,
}: {
  next: WorkflowId;
  open: WorkflowId;
  stageId: string | null;
  source: { id: string | null; onStage: boolean } | null;
}): boolean =>
  next !== "create" &&
  stageId !== null &&
  !(source && (source.onStage || next === open || source.id === stageId));

// Reference draws a new image, and an upload is not in the strip to pick again, so there a pick in the strip only shows
// the picture; the source changes on an explicit use.
export const stripPickShowsOnly = (workflow: WorkflowId, uploaded = false): boolean =>
  workflow === "reference" || uploaded;

// During a run too where the strip only shows pictures, as this is how to pick one for the queue.
export const offersStagePicture = ({
  workflow,
  hasSource,
  uploaded = false,
  sourceOnStage,
  generating,
}: {
  workflow: WorkflowId;
  hasSource: boolean;
  uploaded?: boolean;
  sourceOnStage: boolean;
  generating: boolean;
}): boolean => !sourceOnStage && (stripPickShowsOnly(workflow, uploaded) || (hasSource && !generating));
