// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  SEARCH_ENGINES,
  isLoopbackUrl,
  isWebUrl,
  resolveAddress,
} from "../browser/address.ts";

const SEARCH = SEARCH_ENGINES.duckduckgo.searchUrl("");

/** The page a go-to query names, or null for a search. `sure` is false for a
 * bare dotted name such as "download.py", which may be a file. */
export function typedAddress(
  input: string,
): { url: string; sure: boolean } | null {
  const text = input.trim();
  const port = /^:(\d{1,5})([/?#]\S*)?$/.exec(text);
  if (port)
    return { url: `http://localhost:${port[1]}${port[2] ?? ""}`, sure: true };
  const url = resolveAddress(text, "duckduckgo");
  if (!url || url.startsWith(SEARCH) || !isWebUrl(url)) return null;
  return { url, sure: url !== `https://${text}` };
}

/** A tab label: ":5173" for a local dev server, the site otherwise. */
export function pageLabel(url: string): string {
  try {
    const { hostname, port } = new URL(url);
    if (isLoopbackUrl(url) && port) return `:${port}`;
    return hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}
