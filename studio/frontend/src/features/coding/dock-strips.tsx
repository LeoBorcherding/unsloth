// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ComponentType } from "react";
import { goalStrip } from "./goal-strip";
import { planStrip } from "./plan-strip";
import type { CodingRun, CodingRunState } from "./run-session";
import { type DockStrip, dockStrips } from "./workspace-model";

type StripKind = DockStrip["kind"];
export interface StripProps<K extends StripKind> {
  strip: Extract<DockStrip, { kind: K }>;
  state: CodingRunState;
  run: CodingRun;
}
export type StripView<K extends StripKind> = ComponentType<StripProps<K>>;

/** One view per strip kind. A view lives in its feature's file. */
export const stripViews: { [K in StripKind]: StripView<K> } = {
  goal: goalStrip,
  plan: planStrip,
};

function StripHost<K extends StripKind>(props: StripProps<K>) {
  const View = stripViews[props.strip.kind] as StripView<K>;
  return <View {...props} />;
}

/** The strips above the composer, in the model's order. */
export function DockStrips({
  state,
  run,
}: {
  state: CodingRunState;
  run: CodingRun;
}) {
  return dockStrips(state).map((strip) => (
    <StripHost key={strip.kind} strip={strip} state={state} run={run} />
  ));
}
