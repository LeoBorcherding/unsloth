// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The address names the open chat as `/coding?chat=<id>`, so reload, Back and a pasted link reopen it. */
export const CHAT_PARAM = "chat";

export type AddressStep =
  | { kind: "open"; id: string }
  | { kind: "new" }
  | { kind: "record"; id: string | null };

/**
 * One step that keeps the address and the open chat in agreement. `agreed` is the
 * chat both last named. An address that moved (reload, Back, Forward, a link) is
 * followed; otherwise a chat that moved (the sidebar, New, a create) is recorded.
 */
export function addressStep(
  address: string | null,
  open: string | null,
  agreed: string | null,
): AddressStep | null {
  if (address !== agreed)
    return address
      ? address === open
        ? { kind: "record", id: open }
        : { kind: "open", id: address }
      : { kind: "new" };
  return open !== agreed ? { kind: "record", id: open } : null;
}

/** Before the first step: an address that names a chat leads; a bare one takes the open chat. */
export const firstAgreed = (address: string | null, open: string | null) =>
  address ? open : null;
