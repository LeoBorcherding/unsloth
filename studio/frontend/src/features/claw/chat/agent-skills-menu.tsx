// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PowerIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { toast } from "sonner";

import { DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator } from "@/components/ui/dropdown-menu";
import { setSkillEnabled, useSkillsCatalog } from "@/features/chat/api/skills-api";
import { openAppsPage } from "@/features/connectors";
import { useT } from "@/i18n";
import { MenuTickIcon } from "@/lib/tick-icon";
import { useClawStore } from "../store";

/** A skill key opens it in the skills dialog; with none, the Apps & Skills page. */
export function openAgentSkills(skillKey?: string | null): void {
  if (skillKey) useClawStore.setState({ skillsOpen: true, skillKey });
  else openAppsPage({ tab: "skills" });
}

/** The Agent's own Skills switch, apart from the chat composer's. */
export function AgentSkillsMenuBody({
  on,
  setOn,
  onManage,
}: {
  on: boolean;
  setOn: (on: boolean) => void;
  onManage: () => void;
}): ReactElement {
  const t = useT();
  const { skills } = useSkillsCatalog();
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set());
  const usable = skills.filter((skill) => skill.valid && !skill.shadowed);

  async function toggle(name: string, enabled: boolean) {
    if (pending.has(name)) return;
    setPending((current) => new Set(current).add(name));
    try {
      await setSkillEnabled(name, enabled);
      if (enabled && !on) setOn(true);
    } catch (cause) {
      toast.error(t("skills.updateError"), {
        description: cause instanceof Error ? cause.message : String(cause),
      });
    } finally {
      setPending((current) => {
        const next = new Set(current);
        next.delete(name);
        return next;
      });
    }
  }

  return (
    <>
      {/* The Agent's master switch; a tick means skills load when relevant. */}
      <DropdownMenuItem
        className={on ? "text-primary font-medium" : undefined}
        onSelect={(event) => {
          event.preventDefault();
          setOn(!on);
        }}
      >
        <HugeiconsIcon icon={PowerIcon} strokeWidth={2} />
        <span className="truncate">{t("skills.title")}</span>
        {on ? <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" /> : null}
      </DropdownMenuItem>
      <DropdownMenuSeparator />
      {usable.length === 0 ? (
        <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">{t("skills.none")}</DropdownMenuLabel>
      ) : (
        <div className="max-h-[calc(280px*var(--ui-space-scale,1))] overflow-y-auto">
          {usable.map((skill) => (
            <DropdownMenuItem
              key={`${skill.source}:${skill.name}`}
              disabled={pending.has(skill.name)}
              onSelect={(event) => {
                event.preventDefault();
                void toggle(skill.name, !skill.enabled);
              }}
              aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", { name: skill.name })}
              className={skill.enabled ? "text-primary font-medium" : undefined}
            >
              <span className="truncate">{skill.name}</span>
              {skill.enabled ? <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" /> : null}
            </DropdownMenuItem>
          ))}
        </div>
      )}
      <DropdownMenuSeparator />
      <DropdownMenuItem onSelect={onManage}>
        <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
        {t("settings.connectors.manageApps")}
      </DropdownMenuItem>
    </>
  );
}
