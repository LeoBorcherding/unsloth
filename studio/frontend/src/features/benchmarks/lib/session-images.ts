// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The pictures the image chat session attaches, drawn on the page from these specs (api/session-images.ts)
// so the bundle carries no image files and every machine sends the same pixels at the same size.

export type Shape =
  | { kind: "rect"; x: number; y: number; w: number; h: number; fill: string }
  | { kind: "circle"; x: number; y: number; r: number; fill: string }
  | { kind: "poly"; points: readonly (readonly [number, number])[]; fill: string }
  | {
      kind: "text";
      x: number;
      y: number;
      text: string;
      size: number;
      fill: string;
      align?: "left" | "center" | "right";
      bold?: boolean;
    };

export interface Scene {
  id: string;
  width: number;
  height: number;
  background: string;
  shapes: readonly Shape[];
}

export const SCENE_WIDTH = 640;
export const SCENE_HEIGHT = 480;

const INK = "#1f2937";

/** A labelled bar chart, bars scaled to the largest value. */
export function barChart(
  id: string,
  title: string,
  bars: readonly (readonly [string, number])[],
): Scene {
  const left = 70;
  const bottom = SCENE_HEIGHT - 60;
  const top = 90;
  const slot = (SCENE_WIDTH - left - 30) / bars.length;
  const max = Math.max(...bars.map(([, v]) => v));
  const shapes: Shape[] = [
    { kind: "text", x: SCENE_WIDTH / 2, y: 45, text: title, size: 28, fill: INK, align: "center", bold: true },
    { kind: "rect", x: left, y: bottom, w: SCENE_WIDTH - left - 30, h: 2, fill: INK },
  ];
  bars.forEach(([label, value], i) => {
    const h = ((bottom - top) * value) / max;
    const x = left + i * slot + slot * 0.15;
    const w = slot * 0.7;
    shapes.push(
      { kind: "rect", x, y: bottom - h, w, h, fill: "#2563eb" },
      { kind: "text", x: x + w / 2, y: bottom - h - 10, text: String(value), size: 20, fill: INK, align: "center" },
      { kind: "text", x: x + w / 2, y: bottom + 30, text: label, size: 20, fill: INK, align: "center" },
    );
  });
  return { id, width: SCENE_WIDTH, height: SCENE_HEIGHT, background: "#ffffff", shapes };
}

function bed(x: number, y: number, w: number, h: number, fill: string, label: string): Shape[] {
  return [
    { kind: "rect", x, y, w, h, fill },
    { kind: "text", x: x + w / 2, y: y + h / 2 + 9, text: label, size: 24, fill: "#ffffff", align: "center", bold: true },
  ];
}

function triangle(x: number, y: number, size: number, fill: string): Shape {
  return {
    kind: "poly",
    points: [
      [x, y - size],
      [x + size, y + size * 0.8],
      [x - size, y + size * 0.8],
    ],
    fill,
  };
}

export const LAST_WEEK_ORDERS = [
  ["Mon", 42],
  ["Tue", 35],
  ["Wed", 51],
  ["Thu", 48],
  ["Fri", 76],
  ["Sat", 93],
] as const;

export const THIS_WEEK_ORDERS = [
  ["Mon", 47],
  ["Tue", 58],
  ["Wed", 55],
  ["Thu", 61],
  ["Fri", 72],
  ["Sat", 88],
] as const;

/** Counted by a test, so the questions about them have one right answer. */
export const SHAPE_COUNTS = { circle: 3, square: 2, triangle: 4 } as const;

export const SCENES: readonly Scene[] = [
  barChart("orders-last-week", "Orders per day, last week", LAST_WEEK_ORDERS),
  barChart("orders-this-week", "Orders per day, this week", THIS_WEEK_ORDERS),
  {
    id: "garden-plan",
    width: SCENE_WIDTH,
    height: SCENE_HEIGHT,
    background: "#f5efe0",
    shapes: [
      { kind: "text", x: SCENE_WIDTH / 2, y: 40, text: "Garden plot, 3 m x 4 m", size: 26, fill: INK, align: "center", bold: true },
      ...bed(40, 70, 260, 170, "#dc2626", "TOMATOES"),
      ...bed(340, 70, 260, 170, "#16a34a", "BEANS"),
      ...bed(40, 280, 260, 170, "#65a30d", "LETTUCE"),
      ...bed(340, 280, 260, 170, "#7c3aed", "HERBS"),
      { kind: "circle", x: 610, y: 28, r: 20, fill: "#facc15" },
      { kind: "text", x: 580, y: 36, text: "SUN", size: 20, fill: INK, align: "right", bold: true },
    ],
  },
  {
    id: "shapes",
    width: SCENE_WIDTH,
    height: SCENE_HEIGHT,
    background: "#ffffff",
    shapes: [
      { kind: "circle", x: 90, y: 90, r: 45, fill: "#dc2626" },
      { kind: "circle", x: 330, y: 250, r: 45, fill: "#dc2626" },
      { kind: "circle", x: 540, y: 400, r: 45, fill: "#dc2626" },
      { kind: "rect", x: 430, y: 50, w: 90, h: 90, fill: "#2563eb" },
      { kind: "rect", x: 60, y: 330, w: 90, h: 90, fill: "#2563eb" },
      triangle(230, 110, 50, "#16a34a"),
      triangle(560, 230, 50, "#16a34a"),
      triangle(130, 230, 50, "#16a34a"),
      triangle(330, 400, 50, "#16a34a"),
    ],
  },
  {
    id: "poster",
    width: SCENE_WIDTH,
    height: SCENE_HEIGHT,
    background: "#0ea5e9",
    shapes: [
      { kind: "text", x: SCENE_WIDTH / 2, y: 80, text: "UNSLOTH MOTORS", size: 52, fill: "#ffffff", align: "center", bold: true },
      { kind: "text", x: SCENE_WIDTH / 2, y: 125, text: "BUILT FOR THE OPEN ROAD", size: 26, fill: "#fef3c7", align: "center" },
      { kind: "rect", x: 0, y: 380, w: SCENE_WIDTH, h: 100, fill: "#374151" },
      { kind: "rect", x: 0, y: 425, w: SCENE_WIDTH, h: 6, fill: "#fde047" },
      { kind: "rect", x: 160, y: 290, w: 320, h: 70, fill: "#ef4444" },
      { kind: "poly", points: [[220, 290], [270, 240], [390, 240], [430, 290]], fill: "#ef4444" },
      { kind: "circle", x: 225, y: 365, r: 28, fill: "#111827" },
      { kind: "circle", x: 415, y: 365, r: 28, fill: "#111827" },
    ],
  },
];

export function sceneById(id: string): Scene | undefined {
  return SCENES.find((s) => s.id === id);
}

/** One user turn of a session; `image` names a scene attached to it. */
export interface SessionTurnSpec {
  text: string;
  image?: string;
}

/** Image conversations: a later turn asks about an earlier picture again, so the history replays it. */
export const SESSION_IMAGE_THREADS: readonly (readonly SessionTurnSpec[])[] = [
  [
    { text: "Here's a chart of last week's orders at my bakery. What does it tell you?", image: "orders-last-week" },
    { text: "Which day was busiest, and how many more orders did it get than the quietest day?" },
    { text: "And here's this week's chart. What changed compared with last week?", image: "orders-this-week" },
    {
      text: "If you can run code, plot both weeks as two lines on one chart, save it as orders.png and open it with view_image to check it reads well. If you can't, describe the chart I should make.",
    },
  ],
  [
    { text: "This is the plan for my vegetable plot. Walk me through what's planted where.", image: "garden-plan" },
    { text: "The sun is in the top right of the drawing. Will any bed shade its neighbours?" },
    { text: "How should I water each of those beds through a hot, dry July?" },
    { text: "Turn the plan into a short checklist I can pin up in the shed." },
  ],
  [
    { text: "How many of each shape are in this picture, and what colour is each kind?", image: "shapes" },
    { text: "Which shape is nearest the top-left corner, and which is nearest the bottom-right?" },
    { text: "Suggest a way to rearrange them into tidy rows by colour." },
    { text: "Write that arrangement as a small table." },
  ],
  [
    { text: "What does this poster say, word for word?", image: "poster" },
    { text: "Who do you think it's aimed at, and why?" },
    { text: "Suggest three other taglines in the same tone." },
    { text: "Write a short radio ad that uses the best one." },
  ],
];
