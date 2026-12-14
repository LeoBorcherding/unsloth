// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Harness for tests/studio/playwright_coding_harness.mjs: every Coding harness fixture section,
// light by default and dark with ?theme=dark. App tokens such as --foreground resolve once on
// <html>, so a nested .dark wrapper would mix themes; each theme is its own page load instead.

import "./src/index.css";

import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { agentSections } from "./smoke-coding-harness-agents";
import { approvalSections } from "./smoke-coding-harness-approvals";
import { browserSections } from "./smoke-coding-harness-browser";
import { filesSections } from "./smoke-coding-harness-files";
import { goalSections } from "./smoke-coding-harness-goal";
import { panelSections } from "./smoke-coding-harness-panel";
import { planSections } from "./smoke-coding-harness-plan";
import { primitiveSections } from "./smoke-coding-harness-primitives";
import { chatListSections } from "./smoke-coding-harness-sidebar";
import { statusSections } from "./smoke-coding-harness-status";

/** One screenshot each, in light and dark. A surface adds its own array below. */
export type SmokeSection = {
  id: string;
  title: string;
  width?: number;
  render: () => ReactNode;
};

const sections: SmokeSection[] = [
  ...primitiveSections,
  ...panelSections,
  ...filesSections,
  ...statusSections,
  ...approvalSections,
  ...chatListSections,
  ...browserSections,
  ...agentSections,
  ...planSections,
  ...goalSections,
];

if (new URLSearchParams(location.search).get("theme") === "dark") {
  document.documentElement.classList.add("dark");
}

function Page() {
  return (
    <main className="flex flex-col items-start gap-10 p-10">
      {sections.map((section) => (
        <section
          key={section.id}
          data-smoke-section={section.id}
          style={{ width: section.width ?? 640 }}
          className="flex flex-col gap-3 bg-background p-4"
        >
          <h2 className="font-heading text-ui-12 font-medium text-muted-foreground">
            {section.title}
          </h2>
          {section.render()}
        </section>
      ))}
    </main>
  );
}

const root = document.getElementById("root");
if (root) createRoot(root).render(<Page />);
