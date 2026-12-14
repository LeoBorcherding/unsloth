// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Globe, LoaderCircle } from "lucide-react";
import {
  type ReactNode,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { duration } from "./format";
import { useCodingPanel } from "./panel-controller";
import type { CodingRun } from "./run-session";
import type { BackgroundTerminal } from "./workspace-model";

/** The status card's running background commands and what it can do with them. */
export interface BackgroundView {
  terminals: readonly BackgroundTerminal[];
  stopping: readonly string[];
  onStop: (terminal: BackgroundTerminal) => void;
}

const FOCUS =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

/** Reads the chat's background commands while the card is open. */
export function useBackgroundTerminals(
  run: CodingRun,
  open: boolean,
  runActive: boolean,
): BackgroundView {
  const terminals = run.backgroundTerminals;
  const state = useSyncExternalStore(
    terminals.subscribe,
    terminals.getSnapshot,
  );
  useEffect(() => {
    terminals.watch(open, runActive);
    return () => terminals.watch(false, false);
  }, [terminals, open, runActive]);
  return {
    terminals: state.terminals ?? [],
    stopping: state.stopping,
    onStop: (terminal) =>
      void terminals.stop(terminal.launchId).catch((error: unknown) =>
        toast.error(`Could not stop ${terminal.command}`, {
          description: error instanceof Error ? error.message : String(error),
        }),
      ),
  };
}

const SCHEME = /^https?:\/\//;
const TRAILING_SLASH = /\/$/;
const address = (url: string) =>
  url.replace(SCHEME, "").replace(TRAILING_SLASH, "");

function Dot({ pulse }: { pulse: boolean }) {
  const dot = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!pulse || matchMedia("(prefers-reduced-motion: reduce)").matches)
      return;
    const animation = dot.current?.animate(
      [{ opacity: 1 }, { opacity: 0.35 }, { opacity: 1 }],
      {
        duration: 2000,
        easing: "ease-in-out",
        iterations: Number.POSITIVE_INFINITY,
      },
    );
    return () => animation?.cancel();
  }, [pulse]);
  return (
    <span
      ref={dot}
      aria-hidden={true}
      className="mx-[3.5px] size-[7px] shrink-0 rounded-full bg-primary"
    />
  );
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <>{duration(Math.max(0, now - since))}</>;
}

/** Subagent names by handle; a command of the main agent names no one. */
export type OwnerNames = ReadonlyMap<string, string>;

function Row({
  terminal,
  owners,
  finished,
  children,
}: {
  terminal: BackgroundTerminal;
  owners: OwnerNames;
  /** In the turn-finished card, which says it outlived the turn. */
  finished: boolean;
  children: ReactNode;
}) {
  const owner = terminal.owner === null ? null : owners.get(terminal.owner);
  return (
    <li
      data-testid="coding-background-terminal"
      className={cn(
        "flex items-center gap-2.25",
        finished ? "h-8 pl-1.5 text-[13px]" : "h-7.5",
      )}
    >
      <Dot pulse={!finished} />
      <span
        title={terminal.command}
        className="min-w-12 shrink-[1000] truncate font-mono text-[12px] text-foreground"
      >
        {terminal.command}
      </span>
      {owner && (
        <span
          title={owner}
          className="min-w-0 max-w-[45%] truncate text-[12.5px] text-muted-foreground"
        >
          {owner}
        </span>
      )}
      {children}
    </li>
  );
}

const QUIET = "shrink-0 text-[12.5px] text-muted-foreground tabular-nums";

/** While the agent works: where each command serves, and the page in the panel. */
function WorkingRow({
  terminal,
  owners,
}: {
  terminal: BackgroundTerminal;
  owners: OwnerNames;
}) {
  const panel = useCodingPanel();
  const { url, startedAt } = terminal;
  return (
    <Row terminal={terminal} owners={owners} finished={false}>
      {url ? (
        <>
          <span className={QUIET}>{address(url)}</span>
          <button
            type="button"
            aria-label={`Open ${address(url)} in the side panel browser`}
            className={cn(
              "-mr-[7px] ml-auto grid size-7 shrink-0 place-items-center rounded-full text-chat-icon-fg hover:bg-accent hover:text-foreground",
              FOCUS,
            )}
            onClick={() => panel.open({ kind: "browser", url })}
          >
            <Globe className="size-3.5" strokeWidth={1.75} aria-hidden={true} />
          </button>
        </>
      ) : startedAt !== null ? (
        <span className={cn(QUIET, "ml-auto")}>
          <Elapsed since={startedAt} />
        </span>
      ) : null}
    </Row>
  );
}

/** After the turn: what outlived it, and the way to stop it. */
function FinishedRow({
  terminal,
  owners,
  stopping,
  onStop,
}: {
  terminal: BackgroundTerminal;
  owners: OwnerNames;
  stopping: boolean;
  onStop: () => void;
}) {
  return (
    <Row terminal={terminal} owners={owners} finished={true}>
      <span className={QUIET}>still running</span>
      {stopping ? (
        <span
          role="status"
          className="ml-auto grid size-6.5 shrink-0 place-items-center"
        >
          <LoaderCircle
            className="size-3.5 animate-spin text-muted-foreground"
            strokeWidth={2}
            aria-hidden={true}
          />
          <span className="sr-only">Stopping {terminal.command}</span>
        </span>
      ) : (
        <button
          type="button"
          aria-label={`Stop ${terminal.command}`}
          className={cn(
            "-mr-1 ml-auto h-6.5 shrink-0 rounded-full px-2.5 text-[12.5px] font-medium text-chat-icon-fg hover:bg-accent hover:text-foreground",
            FOCUS,
          )}
          onClick={onStop}
        >
          Stop
        </button>
      )}
    </Row>
  );
}

/** The turn-finished card's rows: one per command still running. */
export function StillRunningRows({
  background,
  owners,
}: { background: BackgroundView; owners: OwnerNames }) {
  return background.terminals.length > 0 ? (
    <ul aria-label="Still running">
      {background.terminals.map((terminal) => (
        <FinishedRow
          key={terminal.launchId}
          terminal={terminal}
          owners={owners}
          stopping={background.stopping.includes(terminal.launchId)}
          onStop={() => background.onStop(terminal)}
        />
      ))}
    </ul>
  ) : null;
}

export function BackgroundSection({
  terminals,
  owners,
}: { terminals: readonly BackgroundTerminal[]; owners: OwnerNames }) {
  return terminals.length > 0 ? (
    <section aria-label="Background" className="px-3.5 pt-2.5 pb-2">
      <h3 className="mb-0.5 flex h-5 items-center text-[12px] font-medium text-muted-foreground">
        Background
      </h3>
      <ul>
        {terminals.map((terminal) => (
          <WorkingRow
            key={terminal.launchId}
            terminal={terminal}
            owners={owners}
          />
        ))}
      </ul>
    </section>
  ) : null;
}
