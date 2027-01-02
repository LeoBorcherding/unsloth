// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import {
  ArrowUpRight,
  Check,
  ChevronDown,
  Copy,
  Ellipsis,
  Map as MapIcon,
  PanelRight,
} from "lucide-react";
import {
  Fragment,
  type ReactNode,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { useCodingPanel } from "./panel-controller";
import {
  type PlanDocument,
  type PlanStage,
  parsePlan,
  plainTitle,
  stageLabel,
} from "./plan-model";
import { planOverflows, planPreviewLimit } from "./plan-preview";
import type { NativePlan } from "./plan-types";
import { chatName } from "./session";
import { codingSession } from "./shared-session";
import { useDisclosure } from "./tool-report";
import { Chip, IconButton } from "./ui";

const planStatusLabel: Record<NativePlan["status"], string> = {
  review_pending: "Ready for review",
  saved_stopped: "Ready for review",
  accepted: "Building",
  implementing: "Building",
  completed: "Done",
  abandoned: "Abandoned",
};

/** The `plan` tag on the message that asked for a plan. */
export function PlanRequestChip() {
  return (
    <span className="mr-1.5">
      <Chip variant="tag" icon={<MapIcon strokeWidth={2} />}>
        plan
      </Chip>
    </span>
  );
}

/**
 * The plan as a document card. The current plan previews to a bounded height
 * with a fade and opens in full; earlier revisions and finished plans are a
 * one-line record that opens to the plan. `actions` are the turn's reply actions.
 */
export function PlanCard({
  plan,
  version,
  current = false,
  superseded = false,
  slot,
  actions,
}: {
  plan: NativePlan;
  /** Its revision number; null when earlier history is not loaded. */
  version: number | null;
  current?: boolean;
  /** A later record of this plan carries different text. */
  superseded?: boolean;
  /** The transcript slot of this plan revision; lifecycle changes keep it. */
  slot?: string;
  actions?: ReactNode;
}) {
  const finished = plan.status === "completed" || plan.status === "abandoned";
  // A new plan or revision starts over: its own fold, measurement and copy state.
  const identity = slot ?? `plan:${plan.id}:${plan.revision}`;
  // Only the current plan can still be decided; an older saved one was set aside.
  const status = superseded
    ? "Revised"
    : plan.implemented_in
      ? "Implementing in another chat"
      : !current && plan.status === "saved_stopped"
        ? "Saved"
        : planStatusLabel[plan.status];
  return current && !finished && !superseded ? (
    <CurrentPlan
      key={identity}
      identity={identity}
      plan={plan}
      status={status}
      version={version}
      actions={actions}
    />
  ) : (
    <PlanRecord
      key={identity}
      identity={identity}
      plan={plan}
      status={status}
      version={version}
      superseded={superseded}
      actions={actions}
    />
  );
}

/** Opens the chat that implements this plan, by its name. */
function OpenImplementer({ id }: { id: string }) {
  const session = useSyncExternalStore(
    codingSession.subscribe,
    codingSession.getSnapshot,
    codingSession.getSnapshot,
  );
  const name = chatName(session, { id, cwd: null });
  return (
    <button
      type="button"
      title={name ?? undefined}
      onClick={() => void codingSession.openConversation(id)}
      className="coding-glass coding-glass-edge inline-flex h-7 min-w-0 max-w-full items-center gap-1.5 rounded-full bg-secondary px-2.75 font-heading text-ui-12p5 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:h-11"
    >
      <ArrowUpRight
        aria-hidden="true"
        className="size-3.25 shrink-0"
        strokeWidth={1.75}
      />
      <span className="truncate">
        {name ? `Open ${name}` : "Open that chat"}
      </span>
    </button>
  );
}

// Folded text fades into the card.
const fadeMask =
  "linear-gradient(to bottom, #000 calc(100% - 3rem), transparent)";

const frame =
  "min-w-0 overflow-hidden rounded-2xl border border-coding-border bg-background dark:bg-card";

function CurrentPlan({
  identity,
  plan,
  status,
  version,
  actions,
}: {
  identity: string;
  plan: NativePlan;
  status: string;
  version: number | null;
  actions?: ReactNode;
}) {
  const id = useId();
  const panel = useCodingPanel();
  const [expanded, toggle] = useDisclosure(identity, false);
  const document = useMemo(() => parsePlan(plan.markdown), [plan.markdown]);
  const content = useRef<HTMLDivElement>(null);
  // null: the whole plan fits; otherwise the preview height in pixels.
  const [limit, setLimit] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = content.current;
    if (!element) return;
    const measure = () => {
      const next = planPreviewLimit(window.innerHeight);
      setLimit(planOverflows(element.scrollHeight, next) ? next : null);
    };
    measure();
    // Markdown can settle after mount (highlighting, fonts, images).
    const observer =
      typeof ResizeObserver === "undefined"
        ? null
        : new ResizeObserver(measure);
    observer?.observe(element);
    window.addEventListener("resize", measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  const folded = limit !== null && !expanded;
  return (
    <section
      aria-labelledby={`${id}-label ${id}-title`}
      className={frame}
      data-coding-own-fade=""
      data-testid="coding-current-plan"
      data-plan-id={plan.id}
      data-plan-status={plan.status}
      data-plan-view={folded ? "preview" : "full"}
    >
      <PlanHeader id={id} status={status} version={version}>
        <IconButton
          label="Open plan in side panel"
          size="lg"
          onClick={() => panel.open({ kind: "plan" })}
        >
          <PanelRight strokeWidth={1.75} />
        </IconButton>
        {plan.markdown && <CopyPlan markdown={plan.markdown} />}
        {plan.path && <MorePlanActions path={plan.path} />}
      </PlanHeader>
      <div
        id={`${id}-content`}
        className="min-w-0 overflow-hidden"
        style={
          folded
            ? {
                maxHeight: limit,
                maskImage: fadeMask,
                WebkitMaskImage: fadeMask,
              }
            : undefined
        }
        data-testid="coding-plan-content"
        // Keyboard focus reaching a folded link or code block reveals the rest.
        onFocus={folded ? toggle : undefined}
      >
        <div
          ref={content}
          className="flex min-w-0 flex-col gap-3.5 px-5.5 pt-4.5 pb-2"
        >
          <div className="flex min-w-0 flex-col gap-1">
            <h2
              id={`${id}-title`}
              className="font-heading text-ui-21 font-semibold tracking-[-0.01em] break-words"
            >
              {plainTitle(plan.name)}
            </h2>
            <PlanMeta document={document} />
          </div>
          <PlanBody plan={plan} document={document} />
        </div>
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-1.5 px-3.5 pt-1 pb-3">
        {limit !== null && (
          <button
            type="button"
            aria-expanded={expanded}
            aria-controls={`${id}-content`}
            data-reading-control={identity}
            data-testid="coding-plan-toggle"
            onClick={toggle}
            className="inline-flex h-7 items-center gap-1.25 rounded-full border border-coding-rule bg-background px-2.75 font-heading text-ui-12p5 font-medium text-nav-fg transition-colors hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:bg-transparent pointer-coarse:h-11"
          >
            {expanded ? "Show less" : "Show full plan"}
            <ChevronDown
              aria-hidden="true"
              className={`size-3 transition-transform duration-150 ${expanded ? "rotate-180" : ""}`}
              strokeWidth={2}
            />
          </button>
        )}
        <button
          type="button"
          onClick={() => panel.open({ kind: "plan" })}
          className="coding-glass coding-glass-edge inline-flex h-7 items-center gap-1.5 rounded-full bg-secondary px-2.75 font-heading text-ui-12p5 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:h-11"
        >
          <PanelRight
            aria-hidden="true"
            className="size-3.25"
            strokeWidth={1.75}
          />
          Open in panel
        </button>
        {plan.implemented_in && <OpenImplementer id={plan.implemented_in} />}
        {actions}
      </div>
    </section>
  );
}

function PlanRecord({
  identity,
  plan,
  status,
  version,
  superseded,
  actions,
}: {
  identity: string;
  plan: NativePlan;
  status: string;
  version: number | null;
  superseded: boolean;
  actions?: ReactNode;
}) {
  const id = useId();
  // Lifecycle changes keep the record (and whether it is open) in place.
  const [open, toggle] = useDisclosure(`${identity}:record`, false);
  const document = useMemo(() => parsePlan(plan.markdown), [plan.markdown]);
  return (
    <>
      <section
        aria-labelledby={`${id}-label ${id}-title`}
        className={frame}
        data-coding-own-fade=""
        data-testid="coding-historical-plan"
        data-plan-id={plan.id}
        data-plan-status={plan.status}
        data-plan-superseded={superseded || undefined}
        data-plan-view={open ? "full" : "collapsed"}
      >
        <PlanHeader
          id={id}
          status={status}
          version={version}
          name={plainTitle(plan.name)}
          toggle={{
            open,
            onToggle: toggle,
            controls: `${id}-content`,
            identity,
          }}
        >
          {open && plan.markdown && <CopyPlan markdown={plan.markdown} />}
        </PlanHeader>
        {open && (
          <div
            id={`${id}-content`}
            className="flex min-w-0 flex-col gap-3.5 px-5.5 pt-1 pb-4"
            data-testid="coding-plan-content"
          >
            <PlanMeta document={document} />
            <PlanBody plan={plan} document={document} />
          </div>
        )}
      </section>
      {actions && <div className="flex items-center gap-0.5">{actions}</div>}
    </>
  );
}

/** `Plan · status · v2`, with the card's own buttons on the right. A record's header opens it. */
function PlanHeader({
  id,
  status,
  version,
  name,
  toggle,
  children,
}: {
  id: string;
  status: string;
  version: number | null;
  /** A record names its plan in the header; the card has a title of its own. */
  name?: string;
  toggle?: {
    open: boolean;
    onToggle: () => void;
    controls: string;
    identity: string;
  };
  children?: ReactNode;
}) {
  const label = (
    <>
      <MapIcon
        aria-hidden="true"
        className="size-3.5 shrink-0 text-nav-fg"
        strokeWidth={1.75}
      />
      <span id={`${id}-label`} className="flex min-w-0 items-center gap-2">
        <span className="font-semibold">Plan</span>
        <span className="sr-only">, </span>
        <span
          className="shrink-0 text-muted-foreground"
          data-testid="coding-plan-status"
        >
          <span aria-hidden="true">· </span>
          {status}
        </span>
        {version !== null && (
          <span className="flex h-5 shrink-0 items-center rounded-full bg-secondary px-1.75 text-ui-11p5 font-medium text-chat-icon-fg">
            <span className="sr-only">version </span>v{version}
          </span>
        )}
      </span>
      {name !== undefined && (
        <span
          id={`${id}-title`}
          className="min-w-0 flex-1 truncate text-left text-foreground/85"
        >
          {name}
        </span>
      )}
    </>
  );
  return (
    <header className="flex h-11.5 min-w-0 items-center gap-2 pr-2 pl-4 font-heading text-ui-13">
      {toggle ? (
        <button
          type="button"
          aria-expanded={toggle.open}
          aria-controls={toggle.controls}
          data-reading-control={`${toggle.identity}:record`}
          data-testid="coding-plan-toggle"
          onClick={toggle.onToggle}
          className="-ml-2 flex h-9 min-w-0 flex-1 items-center gap-2 rounded-xl px-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:h-11"
        >
          {label}
          <ChevronDown
            aria-hidden="true"
            className={`size-3.5 shrink-0 text-muted-foreground transition-transform duration-150 ${toggle.open ? "rotate-180" : ""}`}
          />
        </button>
      ) : (
        <>
          {label}
          <span className="flex-1" />
        </>
      )}
      {children}
    </header>
  );
}

/** "4 steps · names 3 files": only what the plan text itself says. */
function PlanMeta({ document }: { document: PlanDocument }) {
  const steps = document.stages?.length ?? 0;
  const parts = [
    steps ? `${steps} ${steps === 1 ? "step" : "steps"}` : null,
    document.files
      ? `names ${document.files} ${document.files === 1 ? "file" : "files"}`
      : null,
  ].filter(Boolean);
  if (!parts.length) return null;
  return (
    <p className="font-heading text-ui-12p5 text-muted-foreground">
      {parts.join(" · ")}
    </p>
  );
}

const sectionProse =
  "max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 text-ui-14 leading-[calc(1.375rem*var(--ui-font-scale,1))] text-foreground/90";

function PlanBody({
  plan,
  document,
}: { plan: NativePlan; document: PlanDocument }) {
  if (!plan.markdown)
    return (
      <p className="text-xs text-muted-foreground">
        This entry didn't record the plan text.
      </p>
    );
  return (
    <>
      {document.parts.map((part, index) =>
        part.kind === "steps" ? (
          // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional in one document.
          <PlanSection key={index} title="Steps">
            {part.intro && (
              <MarkdownPreview markdown={part.intro} className={sectionProse} />
            )}
            <PlanSteps stages={document.stages ?? []} />
          </PlanSection>
        ) : (
          // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional in one document.
          <PlanSection key={index} title={part.title}>
            <MarkdownPreview
              markdown={part.markdown}
              className={sectionProse}
            />
          </PlanSection>
        ),
      )}
      {plan.clipped && (
        <p className="text-xs text-muted-foreground">Plan clipped</p>
      )}
    </>
  );
}

function PlanSection({
  title,
  children,
}: { title: string | null; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      {title && (
        <h3 className="font-heading text-ui-14 font-semibold">{title}</h3>
      )}
      {children}
    </div>
  );
}

function PlanSteps({ stages }: { stages: readonly PlanStage[] }) {
  return (
    <ol className="flex min-w-0 flex-col gap-0.5">
      {stages.map((stage, index) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: stages are positional in one document.
        <li key={index} className="min-w-0">
          <div className="flex min-h-7.5 min-w-0 items-center gap-2.5 text-ui-14 text-foreground/90">
            <span
              aria-hidden="true"
              className="grid size-5 shrink-0 place-items-center rounded-[6px] bg-secondary font-heading text-ui-11p5 font-semibold text-chat-icon-fg"
            >
              {index + 1}
            </span>
            <span className="min-w-0 break-words">
              <InlineCode text={stageLabel(stage)} />
            </span>
            {stage.file && !stageLabel(stage).includes(`\`${stage.file}\``) && (
              <FileChip path={stage.file} />
            )}
          </div>
          {stage.detail && (
            <MarkdownPreview
              markdown={stage.detail}
              className="max-h-none overflow-visible rounded-none border-0 bg-transparent p-0 pb-1 pl-7.5 text-ui-13 leading-5 text-muted-foreground"
            />
          )}
        </li>
      ))}
    </ol>
  );
}

function FileChip({ path }: { path: string }) {
  return (
    <code className="shrink-0 rounded-[5px] bg-secondary px-1.5 py-px font-mono text-ui-12 text-nav-fg">
      {path}
    </code>
  );
}

/** A stage title with its `code` spans as file chips. */
export function InlineCode({ text }: { text: string }) {
  return text.split(/`([^`\n]+)`/).map((piece, index) =>
    index % 2 ? (
      // biome-ignore lint/suspicious/noArrayIndexKey: pieces are positional in one title.
      <FileChip key={index} path={piece} />
    ) : (
      // biome-ignore lint/suspicious/noArrayIndexKey: pieces are positional in one title.
      <Fragment key={index}>{piece}</Fragment>
    ),
  );
}

function CopyPlan({ markdown }: { markdown: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);
  return (
    <IconButton
      label={copied ? "Copied plan" : "Copy plan"}
      size="lg"
      title="Copy plan as Markdown"
      onClick={() =>
        void copyToClipboard(markdown).then((done) => done && setCopied(true))
      }
    >
      {copied ? <Check strokeWidth={2} /> : <Copy strokeWidth={1.75} />}
    </IconButton>
  );
}

function MorePlanActions({ path }: { path: string }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <IconButton label="More plan actions" size="lg">
          <Ellipsis strokeWidth={2} />
        </IconButton>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="unsloth-plus-menu">
        <DropdownMenuItem onSelect={() => void copyToClipboard(path)}>
          Copy plan file path
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
