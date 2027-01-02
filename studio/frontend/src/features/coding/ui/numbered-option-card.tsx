// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { ChevronLeft, ChevronRight } from "lucide-react";
import {
  type ReactNode,
  type Ref,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { mainSurface } from "./buttons";
import { type OptionChoice, optionKeyAction } from "./option-keys";

export type NumberedOption = {
  id: string;
  label: ReactNode;
  detail: string | null;
  /** Esc picks it; at most one option sets this. */
  cancel?: boolean;
  /** Picked as an answer, apart from the keyboard selection (questions). */
  checked?: boolean;
  /** A control beside the option, such as a model picker trigger. */
  trailing?: ReactNode;
};

export type OptionPager = {
  /** Zero-based position among the pending requests. */
  index: number;
  total: number;
  onPrevious: (() => void) | null;
  onNext: (() => void) | null;
  /** What the arrows step through, for their names. Defaults to "request". */
  noun?: string;
  /** Shown before `n of N`, when a second pager sits beside this one. */
  label?: string;
};

/** The composer shell the card sits in; its keys reach the card from the prompt too. */
const KEY_SCOPE = ".unsloth-composer-surface";

/**
 * A decision answered in the composer (approval, plan decision, question): header, body and
 * numbered options at the top of the composer shell. Digits, Enter, Esc and the arrows act on the
 * options from anywhere in the shell while the focused input is empty; once it holds text the keys
 * type. Selection starts at `defaultSelected`; key the card by request so a new one starts fresh.
 */
export function NumberedOptionCard({
  icon,
  title,
  subtitle,
  pager,
  tone = "default",
  body,
  label,
  options,
  defaultSelected = 0,
  onChoose,
  typing = false,
  disabled = false,
  headingRef,
  headingId,
  children,
}: {
  /** A lucide icon element, sized 15px here. */
  icon: ReactNode;
  title: ReactNode;
  /** Who asked, right-aligned: "Main agent", or an agent link. */
  subtitle: ReactNode | null;
  pager: OptionPager | null;
  tone?: "default" | "amber";
  body?: ReactNode;
  /** Names the option group for assistive tech. */
  label: string;
  options: readonly NumberedOption[];
  defaultSelected?: number;
  onChoose: (option: NumberedOption, via: OptionChoice) => void;
  /** The input outside the shell holds text. An input inside the shell is read on each key. */
  typing?: boolean;
  /** While an answer is on its way, nothing chooses again. */
  disabled?: boolean;
  /** The title takes focus through this on arrival, so a screen reader reads the question.
   * It is not a control, so it shows no ring; the selected option shows where Enter goes. */
  headingRef?: Ref<HTMLHeadingElement>;
  headingId?: string;
  /** Status and errors under the options. */
  children?: ReactNode;
}) {
  const [selected, setSelected] = useState(defaultSelected);
  const details = useId();
  const root = useRef<HTMLDivElement>(null);
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const latest = useRef({ options, selected, onChoose, typing, disabled });
  latest.current = { options, selected, onChoose, typing, disabled };
  useEffect(() => {
    const scope = root.current?.closest<HTMLElement>(KEY_SCOPE) ?? root.current;
    if (!scope) return;
    const onKey = (event: KeyboardEvent) => {
      const {
        options,
        selected,
        onChoose,
        typing: held,
        disabled,
      } = latest.current;
      const target = event.target;
      if (disabled || event.defaultPrevented || event.isComposing) return;
      // A focused button answers Enter and Space itself.
      if (event.key === "Enter" && target instanceof HTMLButtonElement) return;
      const typing =
        held ||
        ((target instanceof HTMLTextAreaElement ||
          target instanceof HTMLInputElement) &&
          target.value.length > 0);
      const action = optionKeyAction(event, options, selected, typing);
      if (!action) return;
      const onOption =
        target instanceof HTMLButtonElement && buttons.current.includes(target);
      // Arrows on a pager or a model picker belong to that control.
      if (
        action.kind === "select" &&
        target instanceof HTMLButtonElement &&
        !onOption
      ) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      // The selection follows every pick, so Enter confirms the option a digit picked.
      setSelected(action.index);
      // Enter and Space activate the focused button. Only move focus if
      // navigation started on an option, leaving the heading and input alone.
      if (onOption) {
        buttons.current[action.index]?.focus();
      }
      if (action.kind === "choose") onChoose(options[action.index], action.via);
    };
    scope.addEventListener("keydown", onKey, true);
    return () => scope.removeEventListener("keydown", onKey, true);
  }, []);
  return (
    <div ref={root} className="flex min-w-0 flex-col gap-2 pb-1">
      <div className="flex min-h-6.5 min-w-0 items-center gap-2 pr-0.5 pl-1.5 font-heading">
        <span
          className={cn(
            "grid shrink-0 place-items-center [&>svg]:size-3.75",
            tone === "amber" ? "text-coding-amber-icon" : "text-chat-icon-fg",
          )}
        >
          {icon}
        </span>
        <h3
          ref={headingRef}
          id={headingId}
          tabIndex={-1}
          className="min-w-0 break-words whitespace-pre-wrap text-ui-13p5 font-medium focus:outline-none"
        >
          {title}
        </h3>
        <span className="flex-1" />
        {subtitle && (
          <span className="shrink-0 text-ui-12 text-muted-foreground">
            {subtitle}
          </span>
        )}
        {pager && <Pager {...pager} />}
      </div>
      {body}
      <fieldset
        aria-label={label}
        disabled={disabled}
        className="flex min-w-0 flex-col gap-0.5"
      >
        {options.map((option, index) => {
          // While the person types, Enter sends their text, so no option claims it.
          const isSelected = !typing && index === selected;
          const escHint = option.cancel && !isSelected;
          return (
            <div
              key={option.id}
              data-selected={isSelected || undefined}
              className={cn(
                "flex min-h-10 min-w-0 items-center rounded-md font-heading",
                isSelected
                  ? "coding-glass-on bg-secondary"
                  : "coding-glass-row hover:bg-secondary/60",
              )}
            >
              <button
                ref={(button) => {
                  buttons.current[index] = button;
                }}
                onFocus={() => setSelected(index)}
                type="button"
                aria-keyshortcuts={String(index + 1)}
                aria-label={
                  typeof option.label === "string" ? option.label : undefined
                }
                aria-describedby={
                  option.detail ? `${details}-${index}` : undefined
                }
                aria-pressed={option.checked}
                onClick={() => {
                  setSelected(index);
                  onChoose(option, "pointer");
                }}
                className="flex min-h-10 min-w-0 flex-1 items-center gap-2.75 rounded-md pr-2.5 pl-2 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "grid size-5.5 shrink-0 place-items-center rounded-[7px] text-ui-12 font-semibold tabular-nums",
                    isSelected || option.checked
                      ? mainSurface
                      : "coding-glass bg-secondary text-chat-icon-fg",
                  )}
                >
                  {index + 1}
                </span>
                <span className="min-w-0 shrink-0 truncate whitespace-nowrap text-ui-14 font-semibold text-foreground">
                  {option.label}
                </span>
                <span
                  id={`${details}-${index}`}
                  className="min-w-0 flex-1 truncate text-ui-12p5 text-muted-foreground"
                >
                  {option.detail}
                </span>
                {(isSelected || escHint) && (
                  <span
                    aria-hidden="true"
                    className="shrink-0 text-ui-12 text-muted-foreground"
                  >
                    {isSelected ? "⏎" : "Esc"}
                  </span>
                )}
              </button>
              {option.trailing && (
                <span className="shrink-0 pr-2.5">{option.trailing}</span>
              )}
            </div>
          );
        })}
      </fieldset>
      {children}
    </div>
  );
}

export function Pager({
  index,
  total,
  onPrevious,
  onNext,
  noun = "request",
  label,
}: OptionPager) {
  const arrow =
    "grid size-5.5 place-items-center rounded-full text-chat-icon-fg hover:bg-chat-icon-bg-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";
  return (
    <span className="ml-1.5 flex shrink-0 items-center gap-0.5 text-ui-12 text-muted-foreground tabular-nums">
      {onPrevious ? (
        <button
          type="button"
          aria-label={`Previous ${noun}`}
          onClick={onPrevious}
          className={arrow}
        >
          <ChevronLeft aria-hidden="true" className="size-3" strokeWidth={2} />
        </button>
      ) : (
        <span aria-hidden="true" className="size-5.5" />
      )}
      {`${label ? `${label} ` : ""}${index + 1} of ${total}`}
      {onNext ? (
        <button
          type="button"
          aria-label={`Next ${noun}`}
          onClick={onNext}
          className={arrow}
        >
          <ChevronRight aria-hidden="true" className="size-3" strokeWidth={2} />
        </button>
      ) : (
        <span aria-hidden="true" className="size-5.5" />
      )}
    </span>
  );
}
