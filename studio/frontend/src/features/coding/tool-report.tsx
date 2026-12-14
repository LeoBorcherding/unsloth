// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import {
  Blocks,
  Bot,
  ChevronRight,
  ClipboardList,
  FilePen,
  FileSearch,
  FileText,
  FolderSearch,
  Globe,
  Image,
  ListChecks,
  type LucideIcon,
  MessageCircle,
  MessageCircleQuestion,
  MessageSquareText,
  SquareTerminal,
  Wrench,
} from "lucide-react";
import {
  createContext,
  useCallback,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { boundedContentKeyDown } from "./bounded-content";
import { FileChangeReport } from "./file-change-report";
import type { CodingRow } from "./run-types";
import { declinedWords, type ToolEnd, toolEnd } from "./transcript-model";

/** Expanded/collapsed choices outlive remounts (history paging, reconnect). */
const Disclosures = createContext<Map<string, boolean> | null>(null);
export const DisclosureMemory = Disclosures.Provider;
export function useDisclosure(key: string, fallback: boolean) {
  const memory = useContext(Disclosures);
  const [chosen, setChosen] = useState<boolean | null>(
    () => memory?.get(key) ?? null,
  );
  const toggle = useCallback(() => {
    setChosen((prior) => {
      const next = !(prior ?? fallback);
      memory?.set(key, next);
      return next;
    });
  }, [fallback, key, memory]);
  return [chosen ?? fallback, toggle] as const;
}

/** Row arrival (ms of stagger delay), per item key, for one render of a group.
 * Only a tool call first seen in a live group after the transcript's first
 * populated frame arrives: rows present at attach, history pages, reopened or
 * remounted groups and live-to-saved swaps never replay. Thinking rows never
 * arrive (their live and saved identities differ). Seen keys share the
 * disclosure memory, so they outlive remounts like disclosure choices do. */
const ATTACHED = "arrival:attached";
const seen = (key: string) => `arrival:${key}`;
const FIRST_ROW_DELAY = 90;
const ROW_STAGGER = 65;
export function useArrivals(
  items: readonly { key: string; tool: boolean }[],
  live: boolean,
) {
  const memory = useContext(Disclosures);
  const unseen =
    live && memory?.get(ATTACHED)
      ? items.filter(({ key }) => !memory.has(seen(key)))
      : [];
  // A wholly new group reveals its title first, then its rows.
  const group = unseen.length > 0 && unseen.length === items.length;
  const fresh = unseen.filter(({ tool }) => tool);
  const rows = new Map(
    fresh.map(({ key }, index) => [
      key,
      (group ? FIRST_ROW_DELAY : 0) + index * ROW_STAGGER,
    ]),
  );
  useLayoutEffect(() => {
    for (const { key } of items) memory?.set(seen(key), true);
  });
  return { group, rows };
}

/** Marks the transcript attached once it has content: what that first
 * populated frame shows is the baseline, never an arrival. */
export function useArrivalBaseline(populated: boolean) {
  const memory = useContext(Disclosures);
  useLayoutEffect(() => {
    if (populated) memory?.set(ATTACHED, true);
  }, [memory, populated]);
}

/** Latches an arrival for the element's lifetime: re-renders after the key is
 * marked seen must not cut a running reveal short. */
export function useLatched<T>(value: T) {
  const [latched] = useState(value);
  return latched;
}

/** Fold duration for a height: 220ms, lengthened so the page under a reader
 * following the tail moves at most ~48px in a 60Hz frame (the easing's peak
 * speed is 1.82x its mean), up to 600ms for a long tool burst. */
const foldDuration = (height: number) =>
  Math.min(600, Math.max(220, Math.ceil((height * 1.82 * 16.7) / 48)));

/** Open content, rendered only while shown. Closing folds its height away
 * before unmounting, so a group or thought that settles while the reader
 * follows the tail glides instead of dropping the page (see `.coding-fold`;
 * instant under reduced motion). Focus inside moves to the control that
 * folds it (`aria-controls={id}`). */
export function Fold({
  open,
  id,
  children,
  ...rest
}: {
  open: boolean;
  id: string;
  children: () => React.ReactNode;
} & Omit<React.HTMLAttributes<HTMLDivElement>, "children">) {
  const element = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(open);
  if (open && !shown) setShown(true);
  // `shown` re-runs the effect once hidden, so no cleanup holds the old node.
  useLayoutEffect(() => {
    const node = element.current;
    if (open || !shown || !node) return;
    if (node.contains(document.activeElement))
      document
        .querySelector<HTMLElement>(`[aria-controls="${CSS.escape(id)}"]`)
        ?.focus({ preventScroll: true });
    const height = node.offsetHeight;
    node.style.setProperty("--fold-from", `${height}px`);
    node.style.setProperty("--fold-duration", `${foldDuration(height)}ms`);
    node.classList.add("coding-fold");
    node.inert = true;
    const folds = node.getAnimations();
    if (!folds.length) {
      setShown(false);
      return;
    }
    let current = true;
    void Promise.allSettled(folds.map((fold) => fold.finished)).then(() => {
      if (current) setShown(false);
    });
    return () => {
      current = false;
      node.classList.remove("coding-fold");
      node.inert = false;
    };
  }, [id, open, shown]);
  return shown ? (
    <div ref={element} id={id} {...rest}>
      {children()}
    </div>
  ) : null;
}

/** Native `ToolDisplayKind` -> icon. Unknown kinds are a generic tool. */
const kindIcons: Record<string, LucideIcon> = {
  shell: SquareTerminal,
  file_read: FileText,
  image_view: Image,
  file_change: FilePen,
  file_content_search: FileSearch,
  file_path_search: FolderSearch,
  status: ListChecks,
  plan: ClipboardList,
  answer: MessageSquareText,
  user_request: MessageCircleQuestion,
  web: Globe,
  agent: Bot,
  mcp: Blocks,
};
export const toolIcon = (kind: string | null | undefined) =>
  (kind && kindIcons[kind]) || Wrench;

type Tool = NonNullable<CodingRow["tool"]>;
const oneLine = (text: string) => text.replace(/\s+/g, " ").trim();

/** "Read: src/lib.rs" -> Read + src/lib.rs. A shell call's subject is its command. */
export function toolLabel(tool: Tool): { verb: string; subject: string } {
  const title = tool.title || tool.name || "Tool";
  const colon = title.indexOf(": ");
  let verb = colon > 0 && colon <= 40 ? title.slice(0, colon) : title;
  let subject = colon > 0 && colon <= 40 ? title.slice(colon + 2) : "";
  if (tool.argument) {
    // One verb for every status, so completion never shifts the command.
    if (tool.display_kind === "shell") verb = "Run";
    subject = tool.argument;
  }
  return { verb, subject: oneLine(subject) };
}

const fileKinds = new Set(["file_read", "file_change", "image_view"]);
const looksLikePath = (subject: string) =>
  Boolean(subject) && !/\s/.test(subject) && !/^\d+ files$/.test(subject);
const basename = (path: string) =>
  path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path;

function diffStats(tool: Tool) {
  const files = tool.output_profile?.files ?? [];
  let added = 0;
  let removed = 0;
  let known = false;
  for (const file of files) {
    if (file.additions != null) {
      added += file.additions;
      known = true;
    }
    if (file.deletions != null) {
      removed += file.deletions;
      known = true;
    }
  }
  return known ? { added, removed } : null;
}

const endLabel: Partial<Record<ToolEnd["kind"], string>> = {
  cancelled: "Stopped",
  held_back: "Failed",
};

/** Tree geometry, in px from the row's left edge: the trunk (x 12.5) runs
 * under the group header's chevron; each row's elbow bends (radius 6) into a
 * branch ending 4px before its 16px icon (x 32) at the row's midline. The last
 * row's trunk ends in its elbow; others continue past expanded output. One
 * SVG per row keeps every stroke crisp at any height. */
const TRUNK = 12.5;
const BRANCH_Y = 16.5;
const BEND = 6;
const BRANCH_END = 28;
const elbow = `M${TRUNK} 0V${BRANCH_Y - BEND}Q${TRUNK} ${BRANCH_Y} ${TRUNK + BEND} ${BRANCH_Y}H${BRANCH_END}`;

function Rail({
  last,
  continuation,
}: {
  last: boolean;
  /** Delay when the next row is arriving: this row's trunk grows toward it. */
  continuation: number | null;
}) {
  return (
    <svg
      aria-hidden="true"
      data-rail={last ? "end" : "trunk"}
      className="pointer-events-none absolute inset-y-0 left-0 h-full w-7 text-border"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
    >
      <path data-rail-in="" d={elbow} pathLength={1} />
      {!last && <Continuation delay={continuation} />}
    </svg>
  );
}

function Continuation({ delay }: { delay: number | null }) {
  const arriving = useLatched(delay);
  return (
    <line
      data-rail-continue=""
      data-arriving={arriving === null ? undefined : ""}
      style={
        arriving === null
          ? undefined
          : ({ "--arrive-delay": `${arriving}ms` } as React.CSSProperties)
      }
      x1={TRUNK}
      x2={TRUNK}
      y1={BRANCH_Y - BEND}
      y2="100%"
      pathLength={1}
    />
  );
}

/** One activity row: a branch to its icon, verb and argument on one line, and
 * a caret right after the text that answers "what exactly was this call?". */
function RailRow({
  icon: Icon,
  verb,
  subject,
  file,
  trailing,
  tone,
  open,
  onToggle,
  control,
  controls,
  last,
  rail,
  continuation,
  children,
}: {
  icon: LucideIcon;
  verb: string;
  subject: string;
  file: boolean;
  trailing?: React.ReactNode;
  tone: "default" | "running" | "failed";
  open: boolean;
  onToggle: () => void;
  control: string;
  controls: string;
  last: boolean;
  rail: boolean;
  continuation: number | null;
  children: React.ReactNode;
}) {
  const failed = tone === "failed";
  return (
    <div className={`relative min-w-0 ${rail ? "pl-14" : "pl-6"}`}>
      {rail && <Rail last={last} continuation={continuation} />}
      <button
        type="button"
        aria-expanded={open}
        aria-controls={controls}
        data-reading-control={control}
        onClick={onToggle}
        data-row-content=""
        className={`group/row relative flex h-8 w-full min-w-0 items-center gap-1.5 rounded-md text-left text-[13px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${failed ? "text-destructive" : "text-muted-foreground hover:text-foreground"}`}
      >
        <Icon
          aria-hidden="true"
          className="absolute -left-6 top-2 size-4"
        />
        <span
          className={`shrink-0 ${tone === "running" ? "coding-shimmer" : ""}`}
        >
          {verb}
        </span>
        {subject &&
          (file && looksLikePath(subject) ? (
            <span
              className={`min-w-0 truncate rounded-[5px] coding-wash px-1.5 py-px text-[12px] ${failed ? "" : "text-foreground/80"}`}
              title={subject}
            >
              {basename(subject)}
            </span>
          ) : (
            <span
              className={`min-w-0 truncate ${failed ? "" : "text-muted-foreground/80 group-hover/row:text-foreground"}`}
              title={subject}
            >
              {subject}
            </span>
          ))}
        {trailing}
        <ChevronRight
          aria-hidden="true"
          className={`size-3.5 shrink-0 text-muted-foreground/70 transition-[transform,opacity] group-hover/row:opacity-100 group-focus-visible/row:opacity-100 ${open ? "rotate-90 opacity-100" : "opacity-0"}`}
        />
      </button>
      <Fold open={open} id={controls} className="min-w-0 pb-2">
        {() => children}
      </Fold>
    </div>
  );
}

const outputClass =
  "max-h-108 max-w-full overflow-auto overscroll-contain whitespace-pre py-1 font-mono text-[12px] leading-[18px] text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

/** One native tool invocation: verb and argument, actual result on expansion. */
export function ToolReport({
  row,
  itemKey,
  last = true,
  rail = true,
  continuation = null,
}: {
  row: CodingRow;
  itemKey?: string;
  /** Last row of its group: the connector ends here. */
  last?: boolean;
  /** Inside an activity group's tree. */
  rail?: boolean;
  /** The next row's arrival delay, when it is arriving. */
  continuation?: number | null;
}) {
  const tool = row.tool;
  const key = itemKey ?? `invocation:${tool?.invocation_id ?? row.id}`;
  const [open, toggle] = useDisclosure(key, false);
  const detail = useId();
  if (!tool) return null;
  const end = toolEnd(tool);
  const words = end && declinedWords(end);
  const failed = end?.kind === "failed";
  const running = tool.status === "running";
  const { verb, subject } = toolLabel(tool);
  const stats = diffStats(tool);
  const status = words?.label ?? (end && endLabel[end.kind]);
  const output = tool.output.replace(/\s+$/, "");
  return (
    <div
      className="min-w-0"
      data-testid="coding-tool-row"
      data-call-id={tool.call_id}
      data-invocation-id={tool.invocation_id ?? undefined}
      data-tool-status={tool.status}
      data-reading-owner={tool.invocation_id ?? tool.call_id}
    >
      <RailRow
        icon={toolIcon(tool.display_kind)}
        verb={verb}
        subject={subject}
        file={fileKinds.has(tool.display_kind ?? "")}
        tone={failed ? "failed" : running ? "running" : "default"}
        open={open}
        onToggle={toggle}
        control={`tool:${key}`}
        controls={detail}
        last={last}
        rail={rail}
        continuation={continuation}
        trailing={
          <>
            {stats && (
              <span className="shrink-0 font-mono text-[11px]">
                <span className="text-emerald-600 dark:text-emerald-400">
                  +{stats.added}
                </span>{" "}
                <span className="text-red-600 dark:text-red-400">
                  −{stats.removed}
                </span>
              </span>
            )}
            {status && <span className="shrink-0 text-[11px]">{status}</span>}
          </>
        }
      >
        {tool.argument && (
          <pre className="whitespace-pre-wrap break-all py-1 font-mono text-[12px] leading-[18px] text-muted-foreground/70">
            {tool.argument}
          </pre>
        )}
        {words ? (
          <p className="py-1 text-[12px] text-muted-foreground">
            {words.sentence}
          </p>
        ) : tool.output_profile?.kind === "file_change" ? (
          <FileChangeReport profile={tool.output_profile} />
        ) : output ? (
          <pre
            className={outputClass}
            // biome-ignore lint/a11y/noNoninteractiveTabindex: Bounded output needs keyboard scrolling.
            tabIndex={0}
            onKeyDown={boundedContentKeyDown}
            aria-label="Tool output"
          >
            {output}
          </pre>
        ) : (
          <p className="py-1 text-[12px] text-muted-foreground/70">
            {running ? "Running…" : "No output"}
          </p>
        )}
        {tool.clipped && (
          <p role="note" className="text-[11px] text-muted-foreground">
            Output clipped
          </p>
        )}
      </RailRow>
    </div>
  );
}

/** A lone command's output, boxed, as a group of one command opens to it. */
export function CommandOutput({ row }: { row: CodingRow }) {
  const tool = row.tool;
  if (!tool) return null;
  const end = toolEnd(tool);
  const sentence = end && declinedWords(end)?.sentence;
  const output = tool.output.replace(/\s+$/, "");
  if (sentence)
    return (
      <p
        className="mt-2 text-[13px] text-muted-foreground"
        data-testid="coding-tool-row"
        data-call-id={tool.call_id}
        data-tool-status={tool.status}
      >
        {sentence}
      </p>
    );
  return (
    <div
      className="mt-2 flex min-w-0 flex-col gap-1"
      data-testid="coding-tool-row"
      data-call-id={tool.call_id}
      data-invocation-id={tool.invocation_id ?? undefined}
      data-tool-status={tool.status}
      data-reading-owner={tool.invocation_id ?? tool.call_id}
    >
      {output ? (
        <pre
          className="max-h-108 overflow-auto overscroll-contain whitespace-pre-wrap break-words rounded-[10px] border border-[#ebebea] bg-[#fbfbfa] px-3 py-2.5 font-mono text-[12px] leading-[19px] text-foreground/85 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:border-[#2a2a2a] dark:bg-[#141414] dark:text-[#d4d4d4]"
          // biome-ignore lint/a11y/noNoninteractiveTabindex: Bounded output needs keyboard scrolling.
          tabIndex={0}
          onKeyDown={boundedContentKeyDown}
          aria-label="Tool output"
        >
          {output}
        </pre>
      ) : (
        <p className="text-[12px] text-muted-foreground/70">
          {tool.status === "running" ? "Running…" : "No output"}
        </p>
      )}
      {tool.clipped && (
        <p role="note" className="text-[11px] text-muted-foreground">
          Output clipped
        </p>
      )}
    </div>
  );
}

/** Public reasoning text. Live thinking stays open; the transcript reader
 * follows its tail until the reader scrolls it up. */
export function ReasoningReport({
  row,
  itemKey,
  live,
  last = true,
  rail = true,
  continuation = null,
}: {
  row: CodingRow;
  itemKey: string;
  live: boolean;
  last?: boolean;
  rail?: boolean;
  continuation?: number | null;
}) {
  const [open, toggle] = useDisclosure(itemKey, live);
  const detail = useId();
  const text = row.text ?? "";
  return (
    <div
      className="min-w-0"
      data-testid="coding-reasoning"
      data-native-entry={row.id}
    >
      <RailRow
        icon={MessageCircle}
        verb="Thought process"
        subject=""
        file={false}
        tone={live ? "running" : "default"}
        open={open}
        onToggle={toggle}
        control={`reasoning:${itemKey}`}
        controls={detail}
        last={last}
        rail={rail}
        continuation={continuation}
      >
        <div
          data-reading-tail={live || undefined}
          className="max-h-108 overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          // biome-ignore lint/a11y/noNoninteractiveTabindex: Long public reasoning needs keyboard scrolling.
          tabIndex={0}
          onKeyDown={boundedContentKeyDown}
          aria-label="Public reasoning"
        >
          <MarkdownPreview
            markdown={text}
            streaming={live}
            className="max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 text-[13px] leading-6 text-muted-foreground"
          />
          {row.clipped && (
            <p role="note" className="text-[11px] text-muted-foreground">
              Reasoning clipped
            </p>
          )}
        </div>
      </RailRow>
    </div>
  );
}
