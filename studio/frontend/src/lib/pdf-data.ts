// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "./api-base.ts";
import { PDF_DATA_DIR } from "./pdf-data-dir";

/** The desktop build ships no cmaps or JPEG 2000 decoder (see vite-plugin-pdf-data.ts): CJK text
 * without embedded cmaps and JPEG 2000 images degrade as before rather than fetch a missing file. */
export function pdfDataOptions(desktop = isTauri) {
  if (desktop) return { useWasm: false };
  const base = new URL(`/${PDF_DATA_DIR}/`, globalThis.location?.href ?? "http://localhost").href;
  return { cMapUrl: `${base}cmaps/`, cMapPacked: true, wasmUrl: `${base}wasm/`, useWasm: false };
}
