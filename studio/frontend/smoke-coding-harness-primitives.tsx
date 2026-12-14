// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Primitive fixtures for smoke-coding-harness.html.

import { IconButton, PillButton } from "@/features/coding/ui";
import { Chip } from "@/features/coding/ui";
import { DiffCount } from "@/features/coding/ui";
import { ProgressSegments } from "@/features/coding/ui";
import { SegmentedToggle } from "@/features/coding/ui";
import { StatusIcon, type StatusKind } from "@/features/coding/ui";
import { Strip } from "@/features/coding/ui";
import {
  ChevronUp,
  LoaderCircle,
  Map as MapIcon,
  PanelRight,
  Pause,
  ShieldCheck,
  Target,
  TriangleAlert,
} from "lucide-react";
import { useState } from "react";
import type { SmokeSection } from "./smoke-coding-harness-main";

const statusRows: [StatusKind, string][] = [
  ["running", "Working"],
  ["waiting", "Needs you: approval, question or plan"],
  ["done", "Finished, not opened yet"],
  ["idle", "Idle"],
];

function Toggles() {
  const [view, setView] = useState<"file" | "diff">("file");
  const [which, setWhich] = useState<"all" | "changed">("changed");
  const [group, setGroup] = useState<"project" | "status" | "none">("project");
  const [density, setDensity] = useState<"comfortable" | "compact">("compact");
  return (
    <div className="flex flex-col items-start gap-4">
      <SegmentedToggle
        size="sm"
        label="View"
        value={view}
        onChange={setView}
        options={[
          { value: "file", label: "File" },
          { value: "diff", label: "Diff" },
        ]}
      />
      <div className="w-60">
        <SegmentedToggle
          label="Which files"
          value={which}
          onChange={setWhich}
          options={[
            { value: "all", label: "All" },
            { value: "changed", label: "Changed · 6" },
          ]}
        />
      </div>
      <div className="flex w-62.5 flex-col gap-4">
        <SegmentedToggle
          size="lg"
          label="Group by"
          value={group}
          onChange={setGroup}
          options={[
            { value: "project", label: "Project" },
            { value: "status", label: "Status" },
            { value: "none", label: "None" },
          ]}
        />
        <SegmentedToggle
          size="lg"
          label="Density"
          value={density}
          onChange={setDensity}
          options={[
            { value: "comfortable", label: "Comfortable" },
            { value: "compact", label: "Compact" },
          ]}
        />
      </div>
    </div>
  );
}

export const primitiveSections: SmokeSection[] = [
  {
    id: "status-icons",
    title: "StatusIcon",
    width: 360,
    render: () => (
      <div className="flex flex-col">
        {statusRows.map(([kind, text]) => (
          <div
            key={kind}
            className="flex min-h-7 items-center gap-2.5 font-heading text-ui-12p5 text-nav-fg"
          >
            <StatusIcon kind={kind} />
            {text}
          </div>
        ))}
      </div>
    ),
  },
  {
    id: "strips",
    title: "Strip",
    width: 620,
    render: () => (
      <div className="flex flex-col gap-3">
        <Strip
          tone="neutral"
          icon={<LoaderCircle className="animate-spin" strokeWidth={2.25} />}
          label="Goal"
          body="Make model downloads resume after a dropped connection"
          trailing={
            <>
              <ProgressSegments
                total={4}
                done={1}
                active={true}
                label="1 of 4 checks met"
              />
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground tabular-nums">
                1/4 · turn 3
              </span>
              <PillButton variant="secondary">
                <Pause
                  className="size-2.75"
                  fill="currentColor"
                  strokeWidth={0}
                />
                Pause
              </PillButton>
              <IconButton label="Show goal checks and controls">
                <ChevronUp strokeWidth={2} />
              </IconButton>
            </>
          }
        />
        <Strip
          tone="amber"
          icon={<TriangleAlert strokeWidth={2} />}
          label="Goal blocked"
          body="Needs an HF token"
          trailing={
            <>
              <PillButton variant="primary">Resume</PillButton>
              <IconButton label="Show goal details">
                <ChevronUp strokeWidth={2} />
              </IconButton>
            </>
          }
        />
        <Strip
          tone="neutral"
          icon={<ShieldCheck className="text-primary" strokeWidth={2.25} />}
          label="Goal verified"
          body="Make model downloads resume after a dropped connection"
          trailing={
            <>
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground">
                6 turns
              </span>
              <IconButton label="Show goal evidence">
                <ChevronUp strokeWidth={2} />
              </IconButton>
            </>
          }
        />
        <Strip
          tone="neutral"
          icon={<MapIcon strokeWidth={1.75} />}
          label="Plan ready"
          body="GGUF export for merged LoRA"
          trailing={
            <>
              <span className="shrink-0 whitespace-nowrap text-ui-12 text-muted-foreground">
                4 steps
              </span>
              <PillButton variant="primary">Implement</PillButton>
              <IconButton label="Show plan">
                <ChevronUp strokeWidth={2} />
              </IconButton>
            </>
          }
        />
        <Strip
          tone="neutral"
          icon={<LoaderCircle className="animate-spin" strokeWidth={2.25} />}
          label="Building"
          body="Run the converter with the chosen quant"
          trailing={
            <>
              <ProgressSegments
                total={4}
                done={1}
                active={true}
                label="Step 2 of 4"
              />
              <span className="shrink-0 text-ui-12 text-muted-foreground tabular-nums">
                2/4
              </span>
              <IconButton label="Open the plan in the side panel">
                <PanelRight strokeWidth={1.75} />
              </IconButton>
            </>
          }
        />
      </div>
    ),
  },
  {
    id: "chips",
    title: "Chip",
    width: 560,
    render: () => (
      <div className="flex flex-col items-start gap-4">
        <div className="max-w-135 rounded-[18px] bg-secondary px-4 py-2.5 font-sans text-ui-14p5 leading-[22px]">
          <Chip variant="tag" icon={<Target strokeWidth={2} />}>
            goal
          </Chip>{" "}
          Make model downloads resume after a dropped connection.
        </div>
        <div className="font-sans text-ui-15 leading-6">
          <Chip variant="tag" icon={<MapIcon strokeWidth={2} />}>
            plan
          </Chip>{" "}
          Add GGUF export for merged LoRA checkpoints
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Chip
            variant="meta"
            icon={<LoaderCircle className="animate-spin" strokeWidth={2.5} />}
          >
            Running · 1m 12s
          </Chip>
          <Chip variant="meta">Qwen3.6-35B-A3B</Chip>
          <Chip variant="meta">Read-only</Chip>
          <Chip variant="meta">18.2k tokens</Chip>
        </div>
      </div>
    ),
  },
  {
    id: "progress-and-diff",
    title: "ProgressSegments and DiffCount",
    width: 420,
    render: () => (
      <div className="flex flex-col gap-4 font-heading text-ui-12p5 text-muted-foreground">
        <div className="flex items-center gap-2.5">
          <ProgressSegments
            total={4}
            done={1}
            active={true}
            label="1 of 4 checks met"
          />
          1/4 · turn 3
        </div>
        <div className="flex items-center gap-2.5">
          <ProgressSegments
            total={4}
            done={1}
            active={true}
            label="Step 2 of 4"
            wide={true}
          />
          Step 2 of 4
        </div>
        <div className="flex items-center gap-3">
          <DiffCount added={184} removed={37} />
          <DiffCount added={41} removed={0} />
          <DiffCount added={null} removed={4} />
          <DiffCount added={42} removed={8} className="text-ui-11" />
        </div>
      </div>
    ),
  },
  {
    id: "toggles",
    title: "SegmentedToggle",
    width: 440,
    render: () => <Toggles />,
  },
  {
    id: "buttons",
    title: "PillButton and IconButton",
    width: 440,
    render: () => (
      <div className="flex flex-col gap-3">
        <div className="flex items-center gap-1.5">
          <PillButton variant="secondary" size="sm">
            Review
          </PillButton>
          <PillButton variant="secondary">
            <Pause className="size-2.75" fill="currentColor" strokeWidth={0} />
            Pause
          </PillButton>
          <PillButton variant="primary" size="lg">
            Resume
          </PillButton>
          <PillButton variant="secondary" size="lg">
            Edit goal
          </PillButton>
        </div>
        <div className="flex items-center gap-1.5">
          <IconButton label="Collapse" size="sm">
            <ChevronUp strokeWidth={2} />
          </IconButton>
          <IconButton label="Open in side panel">
            <PanelRight strokeWidth={1.75} />
          </IconButton>
          <IconButton label="Open in side panel" size="lg">
            <PanelRight strokeWidth={1.75} />
          </IconButton>
        </div>
      </div>
    ),
  },
];
