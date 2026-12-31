// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type SyntheticEvent, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useIsAccountOwner, useLoginMode } from "@/features/auth";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { fetchSuggestedOwnerName, setOwnerLoginAlias } from "../api/accounts";

/** Moves an owner who still signs in as unsloth to a name of their own. unsloth works until they save. */
export function OwnerNamePrompt() {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const shared = useLoginMode() === "multi";
  const needed = isOwner && shared;
  const [name, setName] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!needed) return;
    let canceled = false;
    // Asked again on the next visit if this fails.
    void fetchSuggestedOwnerName()
      .then((suggested) => {
        if (!canceled) setName(suggested);
      })
      .catch(() => undefined);
    return () => {
      canceled = true;
      setName(null);
    };
  }, [needed]);

  async function save(event: SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !name?.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const saved = await setOwnerLoginAlias(name, true);
      setName(null);
      // Another tab or device may have saved a different name first.
      toast.success(t("settings.accounts.signsInAs", { username: saved }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("settings.accounts.failed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={needed && name !== null}
      onOpenChange={(open) => {
        // Closing would leave unsloth on, so only a failed save lets them past.
        if (!open && error) setName(null);
      }}
    >
      <DialogContent showCloseButton={error !== null} className="sm:max-w-md">
        <form onSubmit={(event) => void save(event)} className="space-y-6">
          <DialogHeader>
            <DialogTitle>{t("settings.accounts.signInName")}</DialogTitle>
            <DialogDescription>{t("settings.accounts.signInNameNew")}</DialogDescription>
          </DialogHeader>
          <Input
            value={name ?? ""}
            onChange={(event) => setName(event.target.value)}
            aria-label={t("settings.accounts.signInName")}
            autoCapitalize="none"
            autoComplete="off"
            spellCheck={false}
            readOnly={busy}
            required
          />
          {error && (
            <p role="alert" className="break-words text-xs text-destructive">
              {error}
            </p>
          )}
          <DialogFooter>
            <Button type="submit" variant="dark" disabled={busy || !name?.trim()}>
              {t("settings.accounts.signInNameSave")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
