// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { type ReactNode, useState } from "react";
import { ColabLaunchDialog } from "./colab-launch-dialog";
import {
  type ColabSession,
  colabStageLabel,
  unlistedColabVms,
} from "./colab-vms";
import type { ColabVms } from "./use-colab-vms";

function VmLine({ children, action }: { children: ReactNode; action: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 py-1.5">
      <span className="flex min-w-0 items-center gap-2 text-xs text-muted-foreground">
        {children}
      </span>
      {action}
    </div>
  );
}

function StopButton({ vm, colab }: { vm: ColabSession; colab: ColabVms }) {
  return (
    <Button
      type="button"
      size="sm"
      variant="outline"
      className="h-7 shrink-0 px-2 text-xs text-destructive hover:text-destructive"
      onClick={() => colab.setStopTarget(vm)}
    >
      Stop Colab VM
    </Button>
  );
}

/** Under a connection that runs on a Colab VM. */
export function ColabVmFooter({ vm, colab }: { vm: ColabSession; colab: ColabVms }) {
  return (
    <div className="col-span-full pl-7.5">
      <VmLine action={<StopButton vm={vm} colab={colab} />}>
        Colab {vm.gpu}, billing until you stop it
      </VmLine>
    </div>
  );
}

export function ColabSection({
  colab,
  providerIds,
}: {
  colab: ColabVms;
  providerIds: ReadonlySet<string>;
}) {
  const [open, setOpen] = useState(false);
  const { job, stopTarget } = colab;
  const running = job?.state === "running";
  return (
    <SettingsSection
      title="Google Colab"
      description="Run Unsloth on a GPU rented with your Colab compute units, and chat with it here."
      actionAlign="center"
      action={
        <Button
          type="button"
          variant="outline"
          className="h-control shrink-0 rounded-full"
          onClick={() => setOpen(true)}
        >
          {running ? "View launch" : "Launch Colab GPU"}
        </Button>
      }
    >
      {running ? (
        <p className="flex min-w-0 items-center gap-2 py-1.5 text-xs text-muted-foreground">
          <Spinner className="size-3.5 shrink-0" />
          <span className="truncate">
            Launching {job.name} on a Colab {job.gpu}: {colabStageLabel(job.stage)}
          </span>
        </p>
      ) : job?.state === "failed" ? (
        <p className="py-1.5 text-xs text-destructive" role="alert">
          {job.name} did not launch. {job.error}
        </p>
      ) : null}
      {unlistedColabVms(colab.sessions, providerIds, job).map((vm) => (
        <VmLine
          key={vm.session}
          action={<StopButton vm={vm} colab={colab} />}
        >
          <span className="truncate text-amber-700 dark:text-amber-400">
            Colab VM {vm.session} ({vm.gpu}) may still be running and billing.
          </span>
        </VmLine>
      ))}
      <ColabLaunchDialog
        open={open}
        onOpenChange={setOpen}
        job={job}
        onJobChange={colab.setJob}
      />
      <AlertDialog
        open={stopTarget !== null}
        onOpenChange={(next) => {
          if (!next && !colab.stopping) colab.setStopTarget(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Stop {stopTarget?.name}?</AlertDialogTitle>
            <AlertDialogDescription>
              The Colab VM shuts down and stops billing, and its connection is
              removed. Anything saved on the VM is lost.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={colab.stopping}>Cancel</AlertDialogCancel>
            {/* Not AlertDialogAction: it would close before the stop is known to have worked. */}
            <Button
              type="button"
              variant="destructive"
              disabled={colab.stopping}
              onClick={() => void colab.stop()}
            >
              {colab.stopping ? "Stopping" : "Stop Colab VM"}
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SettingsSection>
  );
}
