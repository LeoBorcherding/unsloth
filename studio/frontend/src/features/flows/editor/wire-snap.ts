// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Point = { x: number; y: number };

/** The point on a path of length `length` nearest `p`: a coarse walk, then a fine one around the best sample. */
export function nearestOnPath(
  length: number,
  at: (distance: number) => Point,
  p: Point,
): Point {
  return at(nearestLength(length, at, p));
}

function nearestLength(
  length: number,
  at: (distance: number) => Point,
  p: Point,
): number {
  // A zero-length path makes the fine step 0, so the walk below would never advance.
  if (!(length > 0)) return 0;
  const dist = (q: Point) => (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
  const coarse = Math.max(8, Math.ceil(length / 8));
  let best = 0;
  let bestD = Number.POSITIVE_INFINITY;
  for (let i = 0; i <= coarse; i++) {
    const d = dist(at((length * i) / coarse));
    if (d < bestD) [best, bestD] = [(length * i) / coarse, d];
  }
  const step = length / coarse;
  for (
    let s = Math.max(0, best - step);
    s <= Math.min(length, best + step);
    s += step / 16
  ) {
    const d = dist(at(s));
    if (d < bestD) [best, bestD] = [s, d];
  }
  return best;
}

export function wireUnder(
  x: number,
  y: number,
  ignore?: string,
): string | null {
  for (const element of document.elementsFromPoint(x, y)) {
    const id = element.closest(".react-flow__edge")?.getAttribute("data-id");
    if (id && id !== ignore) return id;
  }
  return null;
}

export function snapToWire(
  id: string,
  p: Point,
): (Point & { tangent: Point }) | null {
  const path = document.querySelector<SVGPathElement>(
    `.react-flow__edge[data-id="${CSS.escape(id)}"] path.react-flow__edge-path`,
  );
  if (!path) return null;
  const length = path.getTotalLength();
  const at = (d: number) => path.getPointAtLength(d);
  const l = nearestLength(length, at, p);
  const point = at(l);
  const before = at(Math.max(0, l - 4));
  const after = at(Math.min(length, l + 4));
  return {
    x: point.x,
    y: point.y,
    tangent: { x: after.x - before.x, y: after.y - before.y },
  };
}
