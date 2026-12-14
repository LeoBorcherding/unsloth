// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Browser tab fixtures for smoke-coding-harness.html. Pages need the backend or the desktop app,
// so only the tab before its first address is here.

import type { SmokeSection } from "./smoke-coding-harness-main";
import { Shell } from "./smoke-coding-harness-panel";

export const browserSections: SmokeSection[] = [
  {
    id: "panel-browser-empty",
    title: "Side panel · Browser before an address",
    width: 1120,
    render: () => <Shell targets={[{ kind: "new" }, { kind: "browser" }]} />,
  },
];
