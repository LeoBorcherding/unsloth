// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LucideIcon } from "lucide-react";

export function PanelEmpty({
  icon: Icon,
  title,
  detail,
}: {
  icon: LucideIcon;
  title: string;
  detail?: string;
}) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-2 p-8 text-center font-heading">
      <Icon
        className="size-5 text-muted-foreground"
        strokeWidth={1.75}
        aria-hidden={true}
      />
      <p className="text-sm font-medium">{title}</p>
      {detail && (
        <p className="max-w-64 text-xs text-muted-foreground">{detail}</p>
      )}
    </div>
  );
}
