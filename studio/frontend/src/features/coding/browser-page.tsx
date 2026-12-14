// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isLoopbackUrl, resolveAddress } from "@/features/browser/address";
import {
  canGoBackIn,
  canGoForwardIn,
  goBackIn,
  goForwardIn,
} from "@/features/browser/browser-panel";
import { grantLocalOrigin } from "@/features/browser/native-support";
import {
  hasNativeView,
  holdNativePage,
  nativeAction,
  useNativeBrowser,
} from "@/features/browser/native-view";
import { useBrowserPrefsStore } from "@/features/browser/prefs-store";
import {
  type BrowserTab,
  currentEntry,
  useBrowserStore,
} from "@/features/browser/store";
import { TabView } from "@/features/browser/tab-view";
import { openExternalLink } from "@/lib/open-link";
import {
  ArrowLeft,
  ArrowRight,
  ExternalLink,
  Globe,
  RotateCw,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { PanelViewProps } from "./panel-controller";
import { PanelEmpty } from "./panel-empty";
import { IconButton } from "./ui";

/** The browser store's key for Coding's page; Chat's panel never shows it. */
const CODING_PAGE = "coding";

const codingPage = () =>
  useBrowserStore.getState().tabs.find((tab) => tab.chat === CODING_PAGE);

function pageAddress(page: BrowserTab | undefined): string | null {
  const entry = page ? currentEntry(page) : null;
  return entry?.kind === "web" ? (page?.displayUrl ?? entry.url) : null;
}

/** Opens `url` in Coding's page, making the page on first use. A local address
 * is granted first, as typing it in Chat's address bar does. */
function openPage(url: string, onMade: (id: string) => void): void {
  const store = useBrowserStore.getState();
  const local = useNativeBrowser.getState().enabled && isLoopbackUrl(url);
  const page = codingPage();
  if (page) {
    const go = () => useBrowserStore.getState().navigate(page.id, { url });
    if (local) void grantLocalOrigin(page.id, url).then(go, go);
    else go();
    return;
  }
  const id = store.openTabIn(CODING_PAGE, url, { background: true });
  if (!id) return;
  const made = () => onMade(id);
  if (local) void grantLocalOrigin(id, url).then(made, made);
  else made();
}

/** While `pageId` is shown, a new window its page opens (a `target=_blank` link,
 * a popup) loads in it instead. The desktop browser makes such a window another
 * page under Coding's key, which this panel never shows. */
export function followNewWindows(
  pageId: string,
  onMade: (id: string) => void,
): () => void {
  return useBrowserStore.subscribe(({ tabs, closeTab }) => {
    const opened = tabs.find(
      (tab) => tab.chat === CODING_PAGE && tab.id !== pageId,
    );
    if (!opened) return;
    const url = pageAddress(opened);
    closeTab(opened.id);
    if (url) openPage(url, onMade);
  });
}

function AddressField({
  address,
  focus,
  onSubmit,
}: {
  address: string | null;
  focus: boolean;
  onSubmit: (url: string) => void;
}) {
  const engine = useBrowserPrefsStore((state) => state.searchEngine);
  const [draft, setDraft] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (focus) input.current?.focus();
  }, [focus]);
  return (
    <form
      className="min-w-0 flex-1"
      onSubmit={(event) => {
        event.preventDefault();
        const url = draft === null ? null : resolveAddress(draft, engine);
        if (!url) return;
        setDraft(null);
        input.current?.blur();
        onSubmit(url);
      }}
    >
      <input
        ref={input}
        aria-label="Page address"
        placeholder="Enter a URL"
        value={draft ?? address ?? ""}
        onChange={(event) => setDraft(event.target.value)}
        onFocus={(event) => event.currentTarget.select()}
        onBlur={() => setDraft(null)}
        onKeyDown={(event) => {
          if (event.key !== "Escape" || draft === null) return;
          // Leaves the edit, not the panel.
          event.stopPropagation();
          setDraft(null);
        }}
        spellCheck={false}
        autoCapitalize="off"
        autoCorrect="off"
        className="h-7 w-full min-w-0 truncate rounded-full bg-[var(--panel-input-surface)] px-3 font-heading text-[12.5px] text-foreground outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring"
      />
    </form>
  );
}

export function BrowserPage({ tab, host, active }: PanelViewProps<"browser">) {
  const native = useNativeBrowser((state) => state.enabled);
  const [pageId, setPageId] = useState<string | null>(null);
  const page = useBrowserStore((state) =>
    state.tabs.find((candidate) => candidate.id === pageId),
  );
  // The address the tab's `url` already stands for: a new `url` is a request to go there.
  const asked = useRef<string | null>(null);

  useEffect(() => {
    // A page left from before a reload belongs to no tab now.
    useBrowserStore.getState().forgetChat(CODING_PAGE);
    return () => {
      asked.current = null;
      setPageId(null);
      useBrowserStore.getState().forgetChat(CODING_PAGE);
    };
  }, []);

  const go = (url: string) => {
    asked.current = url;
    openPage(url, setPageId);
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: A new address asked for is the trigger.
  useEffect(() => {
    if (tab.url && tab.url !== asked.current) go(tab.url);
    // The New tab's tile reopens this tab without an address: keep its page and label.
    else if (!tab.url && asked.current)
      host.panel.open({ kind: "browser", url: asked.current });
  }, [tab.url]);

  useEffect(
    () => (native && pageId ? holdNativePage(pageId) : undefined),
    [native, pageId],
  );
  useEffect(
    () => (pageId ? followNewWindows(pageId, setPageId) : undefined),
    [pageId],
  );

  const address = pageAddress(page);
  // The tab is labelled by where the page is now, after links, Back and redirects.
  // biome-ignore lint/correctness/useExhaustiveDependencies: The page moving is the trigger.
  useEffect(() => {
    if (!active || !address || address === tab.url) return;
    asked.current = address;
    host.panel.open({ kind: "browser", url: address });
  }, [active, address]);
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex h-11 shrink-0 items-center gap-2 px-1.5">
        {page && (
          <div className="flex shrink-0 items-center gap-0.5">
            <IconButton
              label="Back"
              disabled={!canGoBackIn(page)}
              onClick={() => goBackIn(page)}
              className="disabled:pointer-events-none disabled:opacity-40"
            >
              <ArrowLeft strokeWidth={1.75} aria-hidden={true} />
            </IconButton>
            <IconButton
              label="Forward"
              disabled={!canGoForwardIn(page)}
              onClick={() => goForwardIn(page)}
              className="disabled:pointer-events-none disabled:opacity-40"
            >
              <ArrowRight strokeWidth={1.75} aria-hidden={true} />
            </IconButton>
            <IconButton
              label="Reload"
              onClick={() =>
                hasNativeView(page.id)
                  ? nativeAction(page.id, "reload")
                  : useBrowserStore.getState().reload(page.id)
              }
            >
              <RotateCw strokeWidth={1.75} aria-hidden={true} />
            </IconButton>
          </div>
        )}
        <AddressField
          address={address}
          focus={active && !tab.url}
          onSubmit={(url) => {
            go(url);
            host.panel.open({ kind: "browser", url });
          }}
        />
        {address && (
          <IconButton
            label="Open in your browser"
            onClick={() => openExternalLink(address)}
          >
            <ExternalLink strokeWidth={1.75} aria-hidden={true} />
          </IconButton>
        )}
      </div>
      <div
        data-browser-page=""
        className="relative flex min-h-0 flex-1 flex-col overflow-hidden border-t border-coding-rule bg-background"
      >
        {page?.loading && (
          <div className="absolute inset-x-0 top-0 z-10 h-[2.5px] overflow-hidden">
            <span
              aria-hidden={true}
              className="artifact-loading-line block h-full rounded-full motion-reduce:hidden"
            />
          </div>
        )}
        {page ? (
          <TabView tab={page} active={true} />
        ) : (
          <PanelEmpty
            icon={Globe}
            title="Open a page"
            detail="Enter its address above, for example a dev server's."
          />
        )}
      </div>
    </div>
  );
}
