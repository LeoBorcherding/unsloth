// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import {
  type ToolHookAction,
  type ToolHookRule,
  loadToolHooks,
  newToolHookRule,
  sameToolHookRules,
  updateToolHooks,
} from "../api/tool-hooks";

const ACTIONS: ToolHookAction[] = ["allow", "ask", "deny"];

function forSkill(rule: ToolHookRule, skill: string): boolean {
  return rule.scope === "skill" && rule.scope_value.trim().toLowerCase() === skill.toLowerCase();
}

/** The tool rules scoped to one skill; the full list stays in Settings, Security, Tool rules. */
export function SkillToolRules({ skill }: { skill: string }) {
  const t = useT();
  const [saved, setSaved] = useState<ToolHookRule[] | null>(null);
  const [draft, setDraft] = useState<ToolHookRule[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [absent, setAbsent] = useState(false);
  const [saving, setSaving] = useState(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    let live = true;
    setSaved(null);
    loadToolHooks(t("settings.sandbox.toolRules.loadError"))
      .then((rules) => {
        if (!live) return;
        const mine = rules.filter((rule) => forSkill(rule, skill));
        setSaved(mine);
        setDraft(mine);
        setError(null);
      })
      .catch((loadError) => {
        if (!live) return;
        if (isSettingsRouteAbsent(loadError)) {
          setAbsent(true);
          return;
        }
        setError(loadError instanceof Error ? loadError.message : String(loadError));
      });
    return () => {
      live = false;
    };
  }, [skill, t]);

  if (absent || (saved === null && error === null)) return null;
  const locked = saved === null || saving;
  const dirty = saved !== null && !sameToolHookRules(saved, draft);

  const update = (index: number, patch: Partial<ToolHookRule>) => {
    setDraft((rows) => rows.map((row, i) => (i === index ? { ...row, ...patch } : row)));
    if (error) setError(null);
  };

  const save = async () => {
    if (locked || !dirty) return;
    setSaving(true);
    try {
      // Re-read first so rules edited elsewhere since this panel opened are kept.
      const current = await loadToolHooks(t("settings.sandbox.toolRules.loadError"));
      const others = current.filter((rule) => !forSkill(rule, skill));
      const rules = await updateToolHooks(
        [...others, ...draft],
        t("settings.sandbox.toolRules.saveError"),
      );
      if (!mounted.current) return;
      const mine = rules.filter((rule) => forSkill(rule, skill));
      setSaved(mine);
      setDraft(mine);
      setError(null);
    } catch (saveError) {
      if (mounted.current) {
        setError(saveError instanceof Error ? saveError.message : String(saveError));
      }
    } finally {
      if (mounted.current) setSaving(false);
    }
  };

  return (
    <section className="mt-5 flex flex-col gap-2" data-testid="skill-tool-rules">
      <h3 className="text-sm font-medium">{t("settings.sandbox.toolRules.title")}</h3>
      <p className="text-xs text-muted-foreground">
        {t("settings.sandbox.toolRules.skillDescription")}
      </p>
      {draft.map((rule, index) => (
        <div key={rule.id ?? `new-${index}`} className="flex items-center gap-2">
          <Select
            value={rule.action}
            disabled={locked}
            onValueChange={(action) => update(index, { action: action as ToolHookAction })}
          >
            <SelectTrigger
              size="sm"
              className="w-24 shrink-0"
              aria-label={t("settings.sandbox.toolRules.actionLabel")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ACTIONS.map((action) => (
                <SelectItem key={action} value={action}>
                  {t(`settings.sandbox.toolRules.actions.${action}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Input
            value={rule.tool}
            disabled={locked}
            placeholder={t("settings.sandbox.toolRules.toolPlaceholder")}
            aria-label={t("settings.sandbox.toolRules.toolLabel")}
            autoCapitalize="none"
            spellCheck={false}
            onChange={(event) => update(index, { tool: event.target.value })}
            className="h-control w-28 shrink-0 font-mono text-xs md:text-xs"
          />
          <Input
            value={rule.pattern}
            disabled={locked}
            placeholder={t("settings.sandbox.toolRules.patternPlaceholder")}
            aria-label={t("settings.sandbox.toolRules.patternLabel")}
            autoCapitalize="none"
            spellCheck={false}
            onChange={(event) => update(index, { pattern: event.target.value })}
            className="h-control min-w-0 flex-1 font-mono text-xs md:text-xs"
          />
          <Switch
            checked={rule.enabled}
            disabled={locked}
            aria-label={t("settings.sandbox.toolRules.enabledLabel")}
            onCheckedChange={(enabled) => update(index, { enabled })}
          />
          <Button
            variant="ghost"
            size="icon"
            className="size-control shrink-0 rounded-full text-muted-foreground hover:text-foreground"
            aria-label={t("settings.sandbox.toolRules.removeLabel")}
            disabled={locked}
            onClick={() => setDraft((rows) => rows.filter((_, i) => i !== index))}
          >
            <HugeiconsIcon icon={TrashIcon} className="size-4" />
          </Button>
        </div>
      ))}
      <div className="flex items-center justify-between gap-2">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={locked}
          onClick={() =>
            setDraft((rows) => [
              ...rows,
              // One click and Save: this skill's terminal commands run without asking.
              { ...newToolHookRule(), action: "allow", scope: "skill", scope_value: skill },
            ])
          }
          data-testid="skill-tool-rules-add"
        >
          <HugeiconsIcon icon={PlusSignIcon} className="mr-1.5 size-3.5" />
          {t("settings.sandbox.toolRules.add")}
        </Button>
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={locked || !dirty}
          onClick={() => void save()}
          data-testid="skill-tool-rules-save"
        >
          {saving ? t("common.saving") : t("common.save")}
        </Button>
      </div>
      {error ? (
        <p role="alert" className="break-words text-xs text-destructive">
          {error}
        </p>
      ) : null}
    </section>
  );
}
