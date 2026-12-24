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
import {
  isSubagentName,
  shownAdapterMode,
  readSubagentProfiles,
  saveSubagentProfiles,
  subagentAdapterChoices,
  subagentRows,
  withAdapterMode,
  withAdapterScale,
  withAdapterToggled,
  type AdapterMode,
  type SubagentProfiles,
} from "@/features/coding";
import { useCachedLoraAdapters } from "@/features/hub";
import { ScaleInput } from "@/features/model-picker/components/lora-manager";
import { useModelLorasStore } from "@/features/model-picker/model-config/model-loras-store";
import { useT } from "@/i18n";
import { useEffect, useMemo, useState } from "react";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";

/** One LoRA set per subagent on the chat's model, written to Mimir's settings for new chats. */
export function SubagentAdaptersSection() {
  const t = useT();
  const byModel = useModelLorasStore((s) => s.byModel);
  const downloaded = useCachedLoraAdapters();
  const choices = useMemo(() => subagentAdapterChoices(byModel, downloaded), [byModel, downloaded]);
  const [profiles, setProfiles] = useState<SubagentProfiles>();
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");
  // Rows switched to "Choose adapters" that have no adapter on yet: nothing is saved for them until one is.
  const [editing, setEditing] = useState<ReadonlySet<string>>(new Set());
  const setEditingRow = (name: string, on: boolean) =>
    setEditing((current) => {
      const next = new Set(current);
      if (on) next.add(name);
      else next.delete(name);
      return next;
    });

  useEffect(() => {
    const abort = new AbortController();
    readSubagentProfiles(abort.signal).then(
      (saved) => !abort.signal.aborted && setProfiles(saved),
      (reason: unknown) => !abort.signal.aborted && setError(reason instanceof Error ? reason.message : ""),
    );
    return () => abort.abort();
  }, []);

  async function save(next: SubagentProfiles) {
    if (saving) return;
    setSaving(true);
    setError(null);
    setProfiles(next);
    try {
      setProfiles(await saveSubagentProfiles(next));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "");
      setProfiles(await readSubagentProfiles().catch(() => profiles));
    } finally {
      setSaving(false);
    }
  }

  const rows = profiles
    ? subagentRows({ ...Object.fromEntries([...editing].map((name) => [name, {}])), ...profiles })
    : [];
  const nameOk = isSubagentName(draftName) && !rows.includes(draftName);

  return (
    <SettingsSection
      title={t("settings.codingAgent.subagents.section")}
      description={t("settings.codingAgent.subagents.description")}
    >
      {rows.map((name) => {
        const profile = profiles?.[name];
        const mode = shownAdapterMode(profile, editing.has(name));
        const active = new Map((profile?.adapters ?? []).map((a) => [a.name, a.scale]));
        // A saved adapter that no model lists any more still shows, so it can be turned off.
        const listed = [...new Set([...choices, ...active.keys()])];
        return (
          <div key={name} data-subagent-row={name}>
            <SettingsRow
              label={name}
              disclosure={mode === "custom" ? { open: open === name, onToggle: () => setOpen(open === name ? null : name) } : undefined}
            >
              <Select
                value={mode}
                disabled={saving || !profiles}
                onValueChange={(value) => {
                  setEditingRow(name, value === "custom");
                  void save(withAdapterMode(profiles ?? {}, name, value as AdapterMode));
                  if (value === "custom") setOpen(name);
                }}
              >
                <SelectTrigger size="sm" aria-label={`${name}: ${t("settings.codingAgent.subagents.adapters")}`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end">
                  <SelectItem value="inherit">{t("settings.codingAgent.subagents.inherit")}</SelectItem>
                  <SelectItem value="base">{t("settings.codingAgent.subagents.base")}</SelectItem>
                  <SelectItem value="custom">
                    {mode === "custom"
                      ? t("settings.codingAgent.subagents.customCount", { count: active.size })
                      : t("settings.codingAgent.subagents.custom")}
                  </SelectItem>
                </SelectContent>
              </Select>
            </SettingsRow>
            {mode === "custom" && open === name ? (
              <div className="space-y-1 pb-2 pl-4">
                {listed.length === 0 ? (
                  <p className="text-xs text-muted-foreground">{t("settings.codingAgent.subagents.noAdapters")}</p>
                ) : (
                  listed.map((adapter) => (
                    <div key={adapter} className="flex min-h-8 items-center justify-between gap-3">
                      <label className="flex min-w-0 items-center gap-2 text-ui-13">
                        <Switch
                          checked={active.has(adapter)}
                          disabled={saving}
                          aria-label={`${name}: ${adapter}`}
                          onCheckedChange={(on) => void save(withAdapterToggled(profiles ?? {}, name, adapter, on))}
                        />
                        <span className="truncate" title={adapter}>{adapter}</span>
                      </label>
                      {active.has(adapter) ? (
                        <ScaleInput
                          value={active.get(adapter) ?? 1}
                          label={t("settings.codingAgent.subagents.scale", { adapter })}
                          onCommit={(scale) => void save(withAdapterScale(profiles ?? {}, name, adapter, scale))}
                        />
                      ) : null}
                    </div>
                  ))
                )}
              </div>
            ) : null}
          </div>
        );
      })}
      <SettingsRow label={t("settings.codingAgent.subagents.add")} description={t("settings.codingAgent.subagents.addHint")}>
        <div className="flex items-center gap-1.5">
          <Input
            value={draftName}
            placeholder="math"
            spellCheck={false}
            aria-label={t("settings.codingAgent.subagents.add")}
            onChange={(event) => setDraftName(event.target.value.trim().toLowerCase())}
            className="h-control w-36"
          />
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={!nameOk || saving || !profiles}
            onClick={() => {
              setEditingRow(draftName, true);
              setOpen(draftName);
              setDraftName("");
            }}
          >
            {t("settings.codingAgent.subagents.addButton")}
          </Button>
        </div>
      </SettingsRow>
      {error !== null ? (
        <p role="alert" className="text-xs text-destructive">
          {t("settings.codingAgent.subagents.unsaved")} {error}
        </p>
      ) : null}
    </SettingsSection>
  );
}
