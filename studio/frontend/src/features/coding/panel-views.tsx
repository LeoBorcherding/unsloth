// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SquareTerminal } from "lucide-react";
import { agentPanel } from "./child-inspector";
import { changesPanel } from "./git-review-panel";
import { agentsPanel } from "./panel-agents";
import { browserPanel } from "./panel-browser";
import type { PanelView } from "./panel-controller";
import { PanelEmpty } from "./panel-empty";
import { newTabPanel } from "./panel-new-tab";
import { planPanel } from "./panel-plan";
import { filePanel } from "./project-files-panel";
import type { PanelTabKind } from "./workspace-model";

/** One view per tab kind. A view lives in its feature's file. */
export const panelViews: { [K in PanelTabKind]: PanelView<K> } = {
  new: newTabPanel,
  file: filePanel,
  changes: changesPanel,
  agent: agentPanel,
  agents: agentsPanel,
  plan: planPanel,
  browser: browserPanel,
  terminal: {
    title: () => "Terminal",
    icon: () => (
      <SquareTerminal className="size-3.5 shrink-0" strokeWidth={1.75} />
    ),
    Body: () => (
      <PanelEmpty
        icon={SquareTerminal}
        title="A project terminal isn't available yet"
        detail="The agent's own commands show in the chat."
      />
    ),
  },
};
