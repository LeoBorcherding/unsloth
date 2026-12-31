// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

/** A reply the server stopped with an error, in Chat and in Code. */
export function showReplyInterrupted(message: string, id?: string): void {
  toast.error("Response interrupted", {
    ...(id && { id }),
    description: message || "The Unsloth backend stopped during generation.",
    duration: 8000,
  });
}
