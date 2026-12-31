// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RemoteToolsPausedNotice, useToolCallsPausedRefresh } from "@/features/chat";

/** Chat's notice. The agent always works through tools, so it needs no tool switched on. */
export function ToolsPausedNotice() {
  useToolCallsPausedRefresh(true);
  return (
    // The column's gap already spaces it from the composer.
    <div className="shrink-0 empty:hidden [&>*]:mb-0">
      <RemoteToolsPausedNotice />
    </div>
  );
}
