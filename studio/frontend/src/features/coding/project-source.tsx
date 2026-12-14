// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { FenceLine } from "@/components/assistant-ui/code-fence-defer";
import { requestFullHighlight } from "@/components/assistant-ui/use-reasoning-highlight";
import { cn } from "@/lib/utils";
import type { HighlightResult } from "@streamdown/code";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useMemo, useRef, useState } from "react";
import { SelectionToolbar, isAddToChatKey } from "./ui";

const MAX_LINE_LENGTH = 8192;
const ROW = 20;
const TOP = 4;

/** Selected file lines, as numbers in the file. `anchor` is where Shift extends from. */
export type SourceSelection = { start: number; end: number; anchor: number };

const span = (anchor: number, line: number): SourceSelection => ({
  start: Math.min(anchor, line),
  end: Math.max(anchor, line),
  anchor,
});
const lineOf = (node: Node | null) =>
  (node instanceof Element ? node : node?.parentElement)?.closest<HTMLElement>(
    "[data-source-line]",
  )?.dataset.sourceLine;

export function ProjectSource({
  text,
  language,
  firstLine,
  changed,
  selection,
  onSelect,
  reveal,
  onReference,
}: {
  text: string;
  language: string | null;
  firstLine: number;
  /** File line numbers the diff adds or rewrites. */
  changed: ReadonlySet<number>;
  selection: SourceSelection | null;
  onSelect: (selection: SourceSelection | null) => void;
  /** A line to scroll to once. */
  reveal: number | null;
  /** Null hides the selection toolbar. */
  onReference: ((selection: SourceSelection, ask: boolean) => void) | null;
}) {
  const source = useMemo(() => {
    const lines = text.split("\n");
    const shortened = lines.some((line) => line.length > MAX_LINE_LENGTH);
    const visible = lines.map((line) =>
      line.length > MAX_LINE_LENGTH
        ? `${line.slice(0, MAX_LINE_LENGTH)}…`
        : line,
    );
    return { lines: visible, text: visible.join("\n"), shortened };
  }, [text]);
  const [highlight, setHighlight] = useState<{
    source: string;
    language: string | null;
    tokens: HighlightResult;
  } | null>(null);
  useEffect(
    () =>
      requestFullHighlight(source.text, language, (tokens) => {
        if (tokens) setHighlight({ source: source.text, language, tokens });
      }) ?? undefined,
    [source.text, language],
  );
  const tokens =
    highlight?.source === source.text && highlight.language === language
      ? highlight.tokens.tokens
      : null;
  const viewport = useRef<HTMLDivElement>(null);
  const virtual = useVirtualizer({
    count: source.lines.length,
    getScrollElement: () => viewport.current,
    estimateSize: () => ROW,
    paddingStart: TOP,
    overscan: 12,
  });
  const width = useMemo(
    () =>
      source.lines.reduce((width, line) => Math.max(width, line.length), 40),
    [source.lines],
  );
  const lastLine = firstLine + source.lines.length - 1;
  const revealed = useRef<number | null>(null);
  useEffect(() => {
    if (reveal === revealed.current) return;
    if (reveal === null || reveal < firstLine || reveal > lastLine) return;
    revealed.current = reveal;
    virtual.scrollToIndex(reveal - firstLine, { align: "center" });
  });
  const refer = (ask: boolean) => {
    if (selection && onReference) onReference(selection, ask);
  };
  const startIndex = selection ? selection.start - firstLine : 0;
  const toolbarTop =
    startIndex >= 2
      ? TOP + startIndex * ROW - 30
      : TOP + (selection ? selection.end - firstLine + 1 : 0) * ROW + 4;
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="project-source">
      {source.shortened && (
        <p className="shrink-0 px-3.5 py-1 text-ui-12 text-muted-foreground">
          Long lines are shortened in this preview.
        </p>
      )}
      <div
        ref={viewport}
        className="min-h-0 flex-1 overflow-auto font-mono text-ui-11 leading-5 outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring"
        tabIndex={0}
        aria-label="File source. Shift with the arrow keys selects lines."
        onKeyDown={(event) => {
          if (event.key === "Escape" && selection) {
            event.stopPropagation();
            onSelect(null);
          } else if (isAddToChatKey(event) && selection && onReference) {
            event.preventDefault();
            refer(false);
          } else if (
            event.shiftKey &&
            (event.key === "ArrowDown" || event.key === "ArrowUp")
          ) {
            event.preventDefault();
            const step = event.key === "ArrowDown" ? 1 : -1;
            const top = firstLine + (virtual.getVirtualItems()[0]?.index ?? 0);
            const head = selection
              ? selection.anchor === selection.start
                ? selection.end
                : selection.start
              : top - step;
            const line = Math.min(lastLine, Math.max(firstLine, head + step));
            onSelect(span(selection?.anchor ?? line, line));
            virtual.scrollToIndex(line - firstLine);
          }
        }}
        onMouseUp={(event) => {
          const picked = window.getSelection();
          if (!picked || picked.isCollapsed) return;
          const from = lineOf(picked.anchorNode);
          const to = lineOf(picked.focusNode);
          if (from && to && event.currentTarget.contains(picked.anchorNode))
            onSelect(span(Number(from), Number(to)));
        }}
      >
        <div
          className="relative min-w-full"
          style={{ height: virtual.getTotalSize(), width: `${width + 12}ch` }}
        >
          {virtual.getVirtualItems().map((row) => {
            const line = firstLine + row.index;
            const marked =
              selection && line >= selection.start && line <= selection.end;
            return (
              <div
                key={row.index}
                className={cn(
                  "absolute left-0 flex h-5 w-full whitespace-pre",
                  marked && "bg-[#ececeb] dark:bg-white/10",
                )}
                style={{ transform: `translateY(${row.start}px)` }}
                data-source-line={line}
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "sticky left-0 z-10 flex shrink-0 cursor-pointer select-none",
                    marked
                      ? "bg-[#ececeb] text-nav-fg dark:bg-[#303030]"
                      : "bg-coding-panel text-coding-progress-active",
                  )}
                  onMouseDown={(event) => {
                    event.preventDefault();
                    onSelect(
                      span(
                        event.shiftKey && selection ? selection.anchor : line,
                        line,
                      ),
                    );
                  }}
                >
                  <span
                    className={cn("w-0.75", changed.has(line) && "bg-primary")}
                  />
                  <span className="w-9 pr-2.5 text-right">{line}</span>
                </span>
                <span className="pr-5 text-foreground">
                  {tokens?.[row.index] ? (
                    <FenceLine line={tokens[row.index]} windowed inline />
                  ) : (
                    source.lines[row.index]
                  )}
                </span>
              </div>
            );
          })}
          {selection && onReference && (
            <SelectionToolbar
              onAdd={() => refer(false)}
              onAsk={() => refer(true)}
              style={{ top: toolbarTop, left: 168 }}
            />
          )}
        </div>
      </div>
    </div>
  );
}
