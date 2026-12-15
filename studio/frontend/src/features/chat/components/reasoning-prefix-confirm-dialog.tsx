// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useT } from "@/i18n";
import { useReasoningPrefixGuardStore } from "../lib/reasoning-prefix-guard";

export function ReasoningPrefixConfirmDialog() {
  const pending = useReasoningPrefixGuardStore((s) => s.pending);
  const close = () => useReasoningPrefixGuardStore.setState({ pending: null });
  const t = useT();

  return (
    <AlertDialog open={pending !== null} onOpenChange={(open) => !open && close()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("context.rereadTitle")}</AlertDialogTitle>
          <AlertDialogDescription className="text-pretty leading-relaxed">
            {t("context.rereadBody", {
              tokens: (pending?.tokens ?? 0).toLocaleString(),
            })}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel variant="muted">
            {t("context.rereadKeep")}
          </AlertDialogCancel>
          <AlertDialogAction
            onClick={() => {
              pending?.apply();
              close();
            }}
          >
            {t("context.rereadChange")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
