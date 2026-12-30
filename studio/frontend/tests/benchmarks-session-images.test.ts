// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  chatFeatures,
  chatFeaturesText,
  isSessionSet,
  PROMPT_SETS,
  promptsFor,
  SESSION_IMAGE_PROMPT_ID,
  SESSION_PROMPT_ID,
  SESSION_THREADS,
  SESSION_TURNS,
  sessionThreadsFor,
} from "../src/features/benchmarks/lib/bench-math.ts";
import {
  LARGE_SCENE_HEIGHT,
  LARGE_SCENE_WIDTH,
  LAST_WEEK_ORDERS,
  PRICE_BOARD,
  SCENE_HEIGHT,
  SCENE_WIDTH,
  SCENES,
  SESSION_IMAGE_THREADS,
  SHAPE_COUNTS,
  sceneById,
} from "../src/features/benchmarks/lib/session-images.ts";
import { loadSceneFont } from "../src/features/benchmarks/api/session-images.ts";
import { targetChatState } from "../src/features/benchmarks/lib/session-target.ts";
import {
  reasoningEnabledOnLoad,
  statusCapabilities,
} from "../src/features/chat/lib/status-capabilities.ts";

test("only the two chat-session sets replay conversations", () => {
  assert.equal(isSessionSet(SESSION_PROMPT_ID), true);
  assert.equal(isSessionSet(SESSION_IMAGE_PROMPT_ID), true);
  assert.equal(isSessionSet("chat"), false);
  assert.equal(sessionThreadsFor("code"), null);
  assert.deepEqual(
    sessionThreadsFor(SESSION_PROMPT_ID),
    SESSION_THREADS.map((t) => t.map((text) => ({ text }))),
  );
});

test("the image session opens every thread with a picture that exists, and replays it after", () => {
  const threads = sessionThreadsFor(SESSION_IMAGE_PROMPT_ID);
  assert.ok(threads);
  assert.equal(threads, SESSION_IMAGE_THREADS);
  for (const thread of threads) {
    assert.ok(thread.length >= SESSION_TURNS);
    assert.ok(thread[0].image, "the first turn attaches a picture");
    for (const turn of thread) if (turn.image) assert.ok(sceneById(turn.image), turn.image);
    // At least one later turn carries no picture of its own, so the earlier one goes out as history.
    assert.ok(thread.slice(1).some((t) => !t.image));
  }
  // One thread attaches a second picture, so a request carries two.
  assert.ok(threads.some((t) => t.filter((x) => x.image).length > 1));
  // The view_image turn names the tool, so chat's code tools have something to open.
  assert.ok(threads.flat().some((t) => t.text.includes("view_image")));
  const set = PROMPT_SETS.find((s) => s.id === SESSION_IMAGE_PROMPT_ID);
  assert.ok(set);
  assert.deepEqual(promptsFor(SESSION_IMAGE_PROMPT_ID, ""), threads.map((t) => t[0].text));
});

test("every scene fits its canvas, and only the price board is the large size", () => {
  assert.deepEqual(
    SCENES.filter((s) => s.width === LARGE_SCENE_WIDTH).map((s) => s.id),
    ["price-board"],
  );
  for (const scene of SCENES) {
    const big = scene.width === LARGE_SCENE_WIDTH;
    assert.equal(scene.width, big ? LARGE_SCENE_WIDTH : SCENE_WIDTH);
    assert.equal(scene.height, big ? LARGE_SCENE_HEIGHT : SCENE_HEIGHT);
    for (const s of scene.shapes) {
      const pts: [number, number][] =
        s.kind === "rect"
          ? [[s.x, s.y], [s.x + s.w, s.y + s.h]]
          : s.kind === "circle"
            ? [[s.x - s.r, s.y - s.r], [s.x + s.r, s.y + s.r]]
            : s.kind === "poly"
              ? s.points.map(([x, y]) => [x, y] as [number, number])
              : [[s.x, s.y]];
      for (const [x, y] of pts) {
        assert.ok(x >= 0 && x <= scene.width, `${scene.id} x ${x}`);
        assert.ok(y >= 0 && y <= scene.height, `${scene.id} y ${y}`);
      }
    }
  }
});

test("the shapes picture holds exactly the counts its question has one answer for", () => {
  const shapes = sceneById("shapes")?.shapes ?? [];
  assert.equal(shapes.filter((s) => s.kind === "circle").length, SHAPE_COUNTS.circle);
  assert.equal(shapes.filter((s) => s.kind === "rect").length, SHAPE_COUNTS.square);
  assert.equal(shapes.filter((s) => s.kind === "poly").length, SHAPE_COUNTS.triangle);
});

test("the price board shows every item and price, and its questions have one answer", () => {
  const texts = (sceneById("price-board")?.shapes ?? []).flatMap((s) => (s.kind === "text" ? [s.text] : []));
  for (const [name, price] of PRICE_BOARD) {
    assert.ok(texts.includes(name), name);
    assert.ok(texts.includes(`$${price.toFixed(2)}`), name);
  }
  const prices = PRICE_BOARD.map(([, p]) => p as number);
  const top = Math.max(...prices);
  assert.equal(prices.filter((p) => p === top).length, 1);
  assert.equal(PRICE_BOARD.find(([, p]) => p === top)?.[0], "Sourdough");
  // Nothing sits on the $3 line, so "under $3" has one count.
  assert.ok(prices.every((p) => p !== 3));
  assert.equal(prices.filter((p) => p < 3).length, 8);
});

test("the orders chart draws each day's value, bars to scale", () => {
  const scene = sceneById("orders-last-week");
  assert.ok(scene);
  const texts = scene.shapes.filter((s) => s.kind === "text").map((s) => s.text);
  const bars = scene.shapes.filter((s) => s.kind === "rect" && s.fill === "#2563eb");
  assert.equal(bars.length, LAST_WEEK_ORDERS.length);
  for (const [day, value] of LAST_WEEK_ORDERS) {
    assert.ok(texts.includes(day));
    assert.ok(texts.includes(String(value)));
  }
  const heights = bars.map((b) => (b.kind === "rect" ? b.h : 0));
  const [, sat] = LAST_WEEK_ORDERS[5];
  const [, tue] = LAST_WEEK_ORDERS[1];
  assert.ok(Math.abs(heights[1] / heights[5] - tue / sat) < 1e-9);
});

test("a status maps to chat's capabilities the way chat adopts it", () => {
  assert.deepEqual(statusCapabilities({}), {
    supportsReasoning: false,
    reasoningAlwaysOn: false,
    reasoningStyle: "enable_thinking",
    supportsReasoningOff: true,
    reasoningEffortLevels: ["low", "medium", "high"],
    reasoningEffortDefault: null,
    supportsPreserveThinking: false,
    supportsTools: false,
  });
  const caps = statusCapabilities({
    supports_reasoning: true,
    reasoning_style: "reasoning_effort",
    reasoning_effort_levels: ["low", "high"],
    supports_tools: true,
  });
  assert.equal(caps.supportsReasoningOff, false);
  assert.deepEqual(caps.reasoningEffortLevels, ["low", "high"]);
  assert.equal(caps.supportsTools, true);
});

test("the thinking switch on load matches chat's own rule", () => {
  // The expression chat's status adoption used before it moved to reasoningEnabledOnLoad.
  const before = (
    supportsReasoning: boolean,
    style: string,
    hydrating: boolean,
    pinned: boolean | null,
    current: boolean,
  ) =>
    supportsReasoning
      ? style === "reasoning_effort"
        ? true
        : hydrating && pinned !== null
          ? pinned
          : current
      : true;
  for (const supportsReasoning of [true, false])
    for (const style of ["enable_thinking", "reasoning_effort", "enable_thinking_effort"] as const)
      for (const hydrating of [true, false])
        for (const pinned of [true, false, null])
          for (const current of [true, false])
            assert.equal(
              reasoningEnabledOnLoad(
                { supportsReasoning, reasoningStyle: style },
                hydrating ? pinned : null,
                current,
              ),
              before(supportsReasoning, style, hydrating, pinned, current),
            );
});

const textOnlyChat = {
  models: [{ id: "chat/text-only", isVision: false, isGguf: true }],
  params: { checkpoint: "chat/text-only", systemPrompt: "Be brief." },
  // What chat holds for a model with no tools and no reasoning.
  supportsTools: false,
  toolsEnabled: false,
  codeToolsEnabled: false,
  deepResearchEnabled: false,
  supportsReasoning: false,
  reasoningEnabled: true,
  reasoningEffort: "medium",
  preserveThinking: false,
  mcpEnabledForChat: true,
  loadedIsMultimodal: false,
  loadedIsGguf: true,
  activeGgufVariant: "Q8_0",
};

const visionToolStatus = {
  active_model: "unsloth/vision-reasoner-GGUF",
  gguf_variant: "UD-Q4_K_XL",
  is_gguf: true,
  is_vision: true,
  supports_tools: true,
  supports_reasoning: true,
  reasoning_style: "enable_thinking" as const,
};

const onLoad = {
  tools: { toolsEnabled: true, codeToolsEnabled: true, deepResearchEnabled: false },
  pinnedThinking: null,
  reasoningEffort: "high",
  preserveThinking: true,
};

test("another model's turns get its capabilities and chat's on-load switches, not chat's model's", () => {
  const before = structuredClone(textOnlyChat);
  const s = targetChatState(textOnlyChat, visionToolStatus, onLoad);
  assert.deepEqual(textOnlyChat, before, "chat's own state is untouched");
  const stale = { ...textOnlyChat, residentCheckpoint: "x/previous-GGUF" };
  assert.equal(
    targetChatState(stale, visionToolStatus, onLoad).residentCheckpoint,
    visionToolStatus.active_model,
  );
  assert.equal(s.supportsTools, true);
  assert.equal(s.toolsEnabled, true);
  assert.equal(s.codeToolsEnabled, true);
  assert.equal(s.supportsReasoning, true);
  assert.equal(s.reasoningEnabled, true);
  assert.equal(s.reasoningEffort, "high");
  assert.equal(s.preserveThinking, true);
  assert.equal(s.params.checkpoint, visionToolStatus.active_model);
  assert.equal(s.activeGgufVariant, "UD-Q4_K_XL");
  assert.equal(s.loadedIsMultimodal, true);
  const row = s.models.find((m) => m.id === visionToolStatus.active_model);
  assert.equal(row?.isVision, true);
  assert.equal(row?.isGguf, true);
  // Chat's own choices that no model gates stay chat's.
  assert.equal(s.params.systemPrompt, "Be brief.");
  assert.equal(s.mcpEnabledForChat, true);
});

test("a remembered thinking switch for the target wins, as on a chat load", () => {
  const s = targetChatState(textOnlyChat, visionToolStatus, { ...onLoad, pinnedThinking: false });
  assert.equal(s.reasoningEnabled, false);
});

test("with no pin the target thinks by its own default, not chat's switch", () => {
  const thinkingOff = { ...textOnlyChat, reasoningEnabled: false };
  // A model that thinks by default thinks, even with chat's switch off.
  assert.equal(targetChatState(thinkingOff, visionToolStatus, onLoad).reasoningEnabled, true);
  // A small Qwen3.5 starts with thinking off, even with chat's switch on.
  const small = { ...visionToolStatus, active_model: "unsloth/Qwen3.5-4B-GGUF" };
  assert.equal(targetChatState(textOnlyChat, small, onLoad).reasoningEnabled, false);
  // An always-on model thinks whatever its pin says.
  const alwaysOn = { ...small, reasoning_always_on: true };
  assert.equal(
    targetChatState(textOnlyChat, alwaysOn, { ...onLoad, pinnedThinking: false }).reasoningEnabled,
    true,
  );
});

test("a target without tools turns chat's tool pills off for its turns", () => {
  const toolChat = { ...textOnlyChat, supportsTools: true, toolsEnabled: true };
  const s = targetChatState(
    toolChat,
    { active_model: "x/plain-GGUF", is_gguf: true },
    { ...onLoad, tools: { toolsEnabled: false, codeToolsEnabled: false, deepResearchEnabled: false } },
  );
  assert.equal(s.supportsTools, false);
  assert.equal(s.toolsEnabled, false);
  assert.equal(s.loadedIsMultimodal, false);
  assert.equal(s.models.find((m) => m.id === "x/plain-GGUF")?.isVision, false);
});

test("the run's chat line says how many pictures went out", () => {
  const base = { tools: [], mcp: false, rag: false, reasoning: null, systemPrompt: false, permissionMode: null };
  assert.match(chatFeaturesText({ ...base, images: 1 }), /1 image attached/);
  assert.match(chatFeaturesText({ ...base, images: 2 }), /2 images attached/);
  assert.doesNotMatch(chatFeaturesText(base), /image/);
});

test("the chat line counts the pictures a request carries, as chat's replay sends them", () => {
  const png = { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } };
  const fields = {
    messages: [
      { role: "system", content: "Be brief." },
      { role: "user", content: [{ type: "text", text: "What does this show?" }, png] },
      { role: "assistant", content: "A chart." },
      { role: "user", content: [{ type: "text", text: "And this one?" }, png] },
    ],
  };
  assert.equal(chatFeatures(fields, true).images, 2);
  assert.equal(chatFeatures({ messages: [{ role: "user", content: "hi" }] }, false).images, 0);
  assert.equal(chatFeatures({}, false).images, 0);
});

test("the Benchmarks README shows a preview of every picture", async () => {
  const { existsSync, readFileSync } = await import("node:fs");
  const dir = new URL("../src/features/benchmarks/", import.meta.url);
  const readme = readFileSync(new URL("README.md", dir), "utf8");
  for (const scene of SCENES) {
    const preview = `docs/session-images/${scene.id}.png`;
    assert.ok(readme.includes(`(${preview})`), scene.id);
    assert.ok(existsSync(new URL(preview, dir)), preview);
  }
});

test("a picture waits for the app's own font, and isn't drawn with another one", async () => {
  const { readFileSync } = await import("node:fs");
  const scene = SCENES.find((s) => s.id === "poster");
  assert.ok(scene);
  const asked: [string, string | undefined][] = [];
  const load = (faces: unknown[]) => ({
    load: async (font: string, text?: string) => {
      asked.push([font, text]);
      return faces as FontFace[];
    },
  });
  await loadSceneFont(scene, load([{}]));
  const texts = scene.shapes.filter((s) => s.kind === "text");
  assert.deepEqual(
    asked.map(([, text]) => text),
    texts.map((s) => s.text),
  );
  assert.ok(asked.every(([font]) => /^(700 )?\d+px "Inter Variable"$/.test(font)), String(asked));
  assert.ok(asked.some(([font]) => font.startsWith("700 ")));
  await assert.rejects(loadSceneFont(scene, load([])), /didn't load/);
  // The face comes from the stylesheet the whole app uses.
  const css = readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
  assert.match(css, /@import "@fontsource-variable\/inter"/);
});
