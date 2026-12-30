// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { FenceLine } from "@/components/assistant-ui/code-fence-defer";
import { requestFullHighlight } from "@/components/assistant-ui/use-reasoning-highlight";
import { attachmentTextLanguage } from "@/features/chat/attachment-content";
import { cn } from "@/lib/utils";
import type { HighlightResult } from "@streamdown/code";
import { useEffect, useMemo, useState } from "react";
import { lineReference, patchRows, selectDiffLines } from "./git-review-lines";
import { SelectionToolbar, isAddToChatKey } from "./ui";

function usePatchTokens(source: string, language: string | null) {
  const [highlight, setHighlight] = useState<{
    source: string;
    language: string;
    tokens: HighlightResult["tokens"];
  } | null>(null);
  useEffect(() => {
    if (!language || !source.trim()) return;
    return (
      requestFullHighlight(source, language, (result) => {
        if (result) setHighlight({ source, language, tokens: result.tokens });
      }) ?? undefined
    );
  }, [source, language]);
  return highlight?.source === source && highlight.language === language
    ? highlight.tokens
    : null;
}

const LINES_PER_PAGE = 200;

/** Finds the diff row holding a DOM selection end. */
const rowOf = (node: Node | null) =>
  (node instanceof Element ? node : node?.parentElement)?.closest<HTMLElement>(
    "[data-review-line]",
  );

/** A unified diff. Picking lines (gutter, Shift with arrows or a text drag) offers Add to chat and Ask. */
export function GitReviewDiff({
  text,
  path,
  onReference,
  className,
}: {
  text: string;
  path: string;
  /** Null hides the selection toolbar. */
  onReference: ((reference: string, ask: boolean) => void) | null;
  className?: string;
}) {
  const rows = useMemo(() => patchRows(text), [text]);
  const language = attachmentTextLanguage(path, null);
  const before = useMemo(
    () =>
      rows
        .map((r) => (r.before === undefined ? "" : r.raw.slice(1)))
        .join("\n"),
    [rows],
  );
  const after = useMemo(
    () =>
      rows.map((r) => (r.after === undefined ? "" : r.raw.slice(1))).join("\n"),
    [rows],
  );
  const oldTokens = usePatchTokens(before, language);
  const newTokens = usePatchTokens(after, language);
  const displayed = useMemo(
    () => (rows.some((r) => r.hunk) ? rows.filter((r) => r.inHunk) : rows),
    [rows],
  );
  const [lineLimit, setLineLimit] = useState(LINES_PER_PAGE);
  const visible = displayed.slice(0, lineLimit);
  const lastVisible = visible.at(-1)?.index ?? -1;
  const [focusRow, setFocusRow] = useState(
    () =>
      rows.find((r) => r.after !== undefined || r.before !== undefined)?.index,
  );
  const [selection, setSelection] =
    useState<ReturnType<typeof selectDiffLines>>(null);
  const select = (index: number, anchor = index) =>
    setSelection(selectDiffLines(rows, index, anchor));
  const refer = (ask: boolean) => {
    if (selection && onReference)
      onReference(lineReference(path, selection.range), ask);
  };
  const toolbarRow =
    selection &&
    (visible.findIndex((row) => row.index === selection.first) < 2
      ? selection.last
      : selection.first);
  return (
    <div
      className={cn(
        "font-mono text-ui-11 leading-5 outline-none",
        "rounded-[10px] bg-wash-2 dark:bg-wash-3",
        className,
      )}
      data-git-patch
      aria-label={`Changes to ${path}`}
      tabIndex={-1}
      onKeyDown={(event) => {
        if (event.key === "Escape" && selection) {
          event.stopPropagation();
          setSelection(null);
        } else if (selection && onReference && isAddToChatKey(event)) {
          event.preventDefault();
          refer(false);
        }
      }}
      onMouseUp={(event) => {
        const picked = window.getSelection();
        if (!picked || picked.isCollapsed) return;
        const from = rowOf(picked.anchorNode);
        const to = rowOf(picked.focusNode);
        if (
          from &&
          to &&
          event.currentTarget.contains(from) &&
          event.currentTarget.contains(to)
        )
          select(Number(to.dataset.reviewLine), Number(from.dataset.reviewLine));
      }}
    >
      {visible.map(({ raw, index, before, after, hunk }, position) => {
        if (before === undefined && after === undefined) {
          return (
            <div
              key={index}
              className={cn(
                "whitespace-pre-wrap [overflow-wrap:anywhere] px-2.5 text-muted-foreground",
                hunk && "bg-wash-5",
                position === 0 && "rounded-t-[10px]",
              )}
            >
              {raw}
            </div>
          );
        }
        const tokens = (after === undefined ? oldTokens : newTokens)?.[index];
        const marked =
          selection && index >= selection.first && index <= selection.last;
        const added = before === undefined;
        const removed = after === undefined;
        return (
          <div
            key={index}
            data-review-line={index}
            className={cn(
              "relative flex",
              added && "bg-[rgb(23_184_139_/_calc(0.10*var(--contrast-wash-gain,1)))]",
              removed && "bg-[rgb(229_72_77_/_calc(0.09*var(--contrast-wash-gain,1)))]",
              marked && "bg-wash-8 dark:bg-wash-10",
              position === visible.length - 1 && "rounded-b-[10px]",
            )}
          >
            <button
              type="button"
              className="flex shrink-0 cursor-pointer select-none tabular-nums text-coding-progress-active hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring"
              aria-label={`Select ${removed ? "removed " : ""}line ${after ?? before}`}
              aria-pressed={Boolean(marked)}
              tabIndex={index === focusRow ? 0 : -1}
              onFocus={() => setFocusRow(index)}
              onClick={(event) =>
                select(
                  index,
                  event.shiftKey && selection ? selection.anchor : index,
                )
              }
              onKeyDown={(event) => {
                if (event.key !== "ArrowDown" && event.key !== "ArrowUp")
                  return;
                event.preventDefault();
                const step = event.key === "ArrowDown" ? 1 : -1;
                for (
                  let next = index + step;
                  rows[next] && next <= lastVisible;
                  next += step
                ) {
                  if (
                    rows[next].before === undefined &&
                    rows[next].after === undefined
                  )
                    continue;
                  event.currentTarget
                    .closest("[data-git-patch]")
                    ?.querySelector<HTMLButtonElement>(
                      `[data-review-line="${next}"] > button`,
                    )
                    ?.focus();
                  if (event.shiftKey)
                    select(next, selection ? selection.anchor : index);
                  break;
                }
              }}
            >
              <span className="w-6.5 text-right">{before}</span>
              <span className="w-7.5 text-right">{after}</span>
            </button>
            <span
              aria-hidden="true"
              className={cn(
                "w-4.5 shrink-0 select-none text-center",
                added ? "text-coding-green-text" : "text-coding-red-text",
              )}
            >
              {added ? "+" : removed ? "−" : ""}
            </span>
            <code className="min-w-0 flex-1 whitespace-pre-wrap [overflow-wrap:anywhere] pr-2.5 text-foreground">
              {tokens?.length ? (
                <FenceLine line={tokens} windowed inline />
              ) : (
                raw.slice(1) || " "
              )}
            </code>
            {index === toolbarRow && onReference && (
              <SelectionToolbar
                onAdd={() => refer(false)}
                onAsk={() => refer(true)}
                className={
                  toolbarRow === selection?.first ? "-top-7.5" : "top-full mt-1"
                }
                style={{ left: 104 }}
              />
            )}
          </div>
        );
      })}
      {lineLimit < displayed.length && (
        <button
          type="button"
          className="my-1 ml-2 rounded-full px-2 py-0.5 font-heading text-ui-12 text-muted-foreground hover:bg-secondary hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          onClick={() => setLineLimit((n) => n + LINES_PER_PAGE)}
        >
          Show next {Math.min(LINES_PER_PAGE, displayed.length - lineLimit)}{" "}
          lines
        </button>
      )}
    </div>
  );
}
