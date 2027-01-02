// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LoaderCircle, Map as MapIcon, X } from "lucide-react";
import type { ToolbarChip } from "./composer-toolbar";
import { codingModeControlReason } from "./run-session";

/** "Plan mode ×" while the next request plans; × goes back to Build when it can. */
export const planModeChip: ToolbarChip = {
  id: "plan-mode",
  Chip: ({ state, run }) => {
    if (state.native?.configuration.mode !== "plan") return null;
    const leaving = state.planControl?.kind === "mode";
    const removable = !codingModeControlReason(state);
    return (
      <span
        className="coding-glass coding-glass-edge flex h-7 shrink-0 items-center gap-1.5 rounded-full bg-secondary pr-1.5 pl-2.5 font-heading text-ui-12p5 font-medium whitespace-nowrap text-nav-fg"
        data-testid="coding-plan-mode"
      >
        <MapIcon aria-hidden="true" className="size-3.25" strokeWidth={1.75} />
        Plan mode
        {leaving ? (
          <LoaderCircle
            aria-label="Leaving plan mode"
            className="size-3 animate-spin text-muted-foreground"
          />
        ) : (
          removable && (
            <button
              type="button"
              aria-label="Leave plan mode"
              className="grid size-5 place-items-center rounded-full text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:size-8"
              onClick={() => void run.setMode("build")}
            >
              <X aria-hidden="true" className="size-3" strokeWidth={2} />
            </button>
          )
        )}
      </span>
    );
  },
};
