// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  engineSettingsAction,
  modelMemorySettingsAction,
} from "@/features/settings/lib/model-memory-action";
import {
  failureLogPath,
  loadFailureLogFamily,
  managedEngineFailureLogsAction,
  viewLogsAction,
} from "@/features/settings/lib/view-logs-action";
import { LoadModelError } from "@/lib/inference-response";
import {
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import {
  isMultiModelRefusal,
  MULTI_MODEL_REFUSAL_TITLE,
  refusalHeadersOf,
} from "@/lib/multi-model-refusal";
import { toast } from "@/lib/toast";
import { loadFailureToastParts } from "./load-failure-message";

type ToastAction = { label: string; onClick: () => void };

/** Says why a model didn't load. Chat and Code both report through this. */
export function showLoadFailure(
  error: unknown,
  {
    isGguf,
    isDiffusion,
    toastId,
    fallbackAction,
  }: {
    isGguf: boolean | undefined;
    isDiffusion?: boolean | undefined;
    /** Replaces this toast; left out, the failure gets its own. */
    toastId?: string | number;
    /** The button when the message names no log or setting to open. */
    fallbackAction?: ToastAction;
  },
): void {
  const message =
    error instanceof Error ? error.message : "Failed to load model";
  const { summary, detail } = loadFailureToastParts(message);
  const managedLogsAction =
    error instanceof LoadModelError
      ? managedEngineFailureLogsAction(error.detail)
      : undefined;
  const runnerLogPath = failureLogPath(message);
  const logsAction = runnerLogPath
    ? viewLogsAction(
        loadFailureLogFamily(isGguf, isDiffusion, runnerLogPath),
        runnerLogPath,
      )
    : undefined;
  const refusal = isMultiModelRefusal(null, refusalHeadersOf(error), message);
  const title = refusal ? MULTI_MODEL_REFUSAL_TITLE : summary;
  const description = refusal ? message : detail || undefined;
  const action = refusal
    ? modelMemorySettingsAction()
    : (managedLogsAction ?? engineSettingsAction(message) ?? logsAction);
  const button = action ?? fallbackAction;
  if (toastId === undefined) {
    trackLoadFailureToast(toast.error(title, {
      description,
      action: button,
      duration: LOAD_FAILURE_TOAST_DURATION,
    }));
  } else {
    trackLoadFailureToast(toast.error(title, {
      id: toastId,
      description,
      action: button,
      cancel: undefined,
      classNames: undefined,
      closeButton: true,
      duration: LOAD_FAILURE_TOAST_DURATION,
      onDismiss: undefined,
    }));
  }
}
