// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Scene, type Shape, sceneById } from "../lib/session-images.ts";

type Ctx = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export function drawScene(ctx: Ctx, scene: Scene): void {
  ctx.fillStyle = scene.background;
  ctx.fillRect(0, 0, scene.width, scene.height);
  for (const s of scene.shapes as Shape[]) {
    ctx.fillStyle = s.fill;
    if (s.kind === "rect") ctx.fillRect(s.x, s.y, s.w, s.h);
    else if (s.kind === "circle") {
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fill();
    } else if (s.kind === "poly") {
      ctx.beginPath();
      s.points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.font = `${s.bold ? "700 " : ""}${s.size}px system-ui, sans-serif`;
      ctx.textAlign = s.align ?? "left";
      ctx.fillText(s.text, s.x, s.y);
    }
  }
}

async function render(scene: Scene): Promise<string> {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(scene.width, scene.height);
    const ctx = canvas.getContext("2d");
    if (ctx) {
      drawScene(ctx, scene);
      const blob = await canvas.convertToBlob({ type: "image/png" });
      return await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
      });
    }
  }
  const canvas = document.createElement("canvas");
  canvas.width = scene.width;
  canvas.height = scene.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser can't draw the session's pictures");
  drawScene(ctx, scene);
  return canvas.toDataURL("image/png");
}

const cache = new Map<string, Promise<string>>();

/** A scene as a PNG data URL, drawn once per page load. */
export function sceneDataUrl(id: string): Promise<string> {
  const scene = sceneById(id);
  if (!scene) return Promise.reject(new Error(`No picture named ${id}`));
  let url = cache.get(id);
  if (!url) {
    url = render(scene);
    // A failed draw is retried next time rather than cached.
    url.catch(() => cache.delete(id));
    cache.set(id, url);
  }
  return url;
}
