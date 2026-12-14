// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Globe } from "lucide-react";
import { Suspense, lazy } from "react";
import { pageLabel } from "./browser-address";
import type { PanelView } from "./panel-controller";

// The browser's code loads with the first Browser tab, not with the Coding page.
const BrowserPage = lazy(() =>
  import("./browser-page").then((module) => ({ default: module.BrowserPage })),
);

export const browserPanel: PanelView<"browser"> = {
  title: (tab) => (tab.url ? pageLabel(tab.url) : "Browser"),
  icon: () => <Globe className="size-3.5 shrink-0" strokeWidth={1.75} />,
  keepMounted: true,
  Body: (props) => (
    <Suspense fallback={null}>
      <BrowserPage {...props} />
    </Suspense>
  ),
};
