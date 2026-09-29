//! A proposed plan as a card: a tinted band with an accent rail showing the
//! plan's Delivery Plan stages in full. The other sections stay in the full
//! plan view.
use mimir_tools::status_update::StatusItemStatus;
use mimir_types::PlanProposal;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::card;
use crate::state::PlanCard;
use crate::ui::hyperlink::LinkedLine;
use crate::ui::text::{width::truncate_to_width_with_ellipsis, wrap::WrapOptions};
use crate::ui::{markdown, terminal_text, theme};

/// Rendered stage rows by position, so a streaming card re-renders only the
/// stage still being written and a tracked card only the stages whose mark
/// changed.
#[derive(Debug, Default, Clone)]
pub(super) struct StageRows {
    inner: usize,
    rows: Vec<(StageKey, Vec<LinkedLine>)>,
}

type StageKey = (String, String, Option<StatusItemStatus>);

impl StageRows {
    fn render(
        &mut self,
        index: usize,
        stage: &mimir_types::PlanDeliveryStage,
        mark: Option<StatusItemStatus>,
        inner: usize,
    ) -> &[LinkedLine] {
        if self.inner != inner {
            self.inner = inner;
            self.rows.clear();
        }
        let key = (stage.title.clone(), stage.body.clone(), mark);
        if self
            .rows
            .get(index)
            .is_none_or(|(cached, _)| *cached != key)
        {
            let rows = stage_rows(index, &stage.title, &stage.body, mark, inner);
            self.rows.truncate(index);
            self.rows.push((key, rows));
        }
        &self.rows[index].1
    }
}

pub(super) fn plan_card_lines(
    card: &PlanCard,
    width: u16,
    stages: &mut StageRows,
) -> Vec<LinkedLine> {
    let width = usize::from(width);
    let inner = card::inner_width(width);
    let plan = PlanProposal::from_markdown(&card.markdown);

    let mut rows = vec![header(card, plan.as_ref(), inner)];
    match &plan {
        Some(plan) if !plan.delivery_steps.is_empty() => {
            for (index, stage) in plan.delivery_steps.iter().enumerate() {
                rows.push(LinkedLine::default());
                let mark = card.progress.get(index).copied().flatten();
                rows.extend_from_slice(stages.render(index, stage, mark, inner));
            }
        }
        // Until the first stage arrives, a streaming card names the sections
        // written so far rather than showing text it will collapse later.
        Some(plan) if !card.complete => rows.push(drafting(plan, inner)),
        // Without stages the plan is short; show every section instead.
        Some(plan) => {
            for tab in &plan.tabs {
                rows.push(LinkedLine::default());
                rows.extend(section_rows(&tab.title, &tab.body, inner));
            }
        }
        None if card.complete => rows.push(card::muted("This plan block has no content.")),
        None => rows.push(card::muted("Drafting…")),
    }
    // Ctrl+P opens the current plan, so only its card offers it.
    if card.complete && !card.superseded && plan.is_some() {
        rows.push(LinkedLine::default());
        rows.push(footer(plan.as_ref(), inner));
    }
    card::paint(rows, width)
}

fn header(card: &PlanCard, plan: Option<&PlanProposal>, inner: usize) -> LinkedLine {
    let name = plan.map_or_else(String::new, |plan| terminal_text(&plan.name));
    let name = markdown::render_inline(&name, theme::body_style().add_modifier(Modifier::BOLD));
    let stages = plan.map_or(0, |plan| plan.delivery_steps.len());
    let status = if !card.complete {
        "drafting…".to_string()
    } else if card.progress.iter().any(Option::is_some) {
        let done = card
            .progress
            .iter()
            .filter(|mark| matches!(mark, Some(StatusItemStatus::Completed)))
            .count();
        format!("{done}/{stages} done")
    } else if stages == 0 {
        String::new()
    } else if stages == 1 {
        "1 stage".to_string()
    } else {
        format!("{stages} stages")
    };
    card::header(
        Span::styled("Plan", theme::system_marker_style()),
        name,
        &status,
        inner,
    )
}

fn stage_rows(
    index: usize,
    title: &str,
    body: &str,
    mark: Option<StatusItemStatus>,
    inner: usize,
) -> Vec<LinkedLine> {
    let number = format!("{}. ", index + 1);
    let (marker, title_style) = match mark {
        None => (None, theme::body_style().add_modifier(Modifier::BOLD)),
        Some(StatusItemStatus::Pending) => (
            Some(("○ ", theme::muted_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::InProgress) => (
            Some(("◐ ", theme::system_marker_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Completed) => (
            Some(("● ", Style::default().fg(theme::success_color()))),
            theme::muted_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Failed) => (
            Some(("✕ ", theme::error_style())),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        Some(StatusItemStatus::Cancelled) => (
            Some(("⊘ ", theme::muted_style())),
            theme::muted_style().add_modifier(Modifier::BOLD),
        ),
    };
    let lead = marker.map_or(0, |(glyph, _)| glyph.chars().count()) + number.len();
    let indent = " ".repeat(lead);
    let mut title_line = Line::default();
    if let Some((glyph, style)) = marker {
        title_line.spans.push(Span::styled(glyph, style));
    }
    title_line
        .spans
        .push(Span::styled(number, theme::system_marker_style()));
    title_line
        .spans
        .extend(markdown::render_inline(&terminal_text(title), title_style).spans);
    let mut rows = LinkedLine::from(title_line)
        .wrap(&WrapOptions::new(inner.max(1)).subsequent_indent(indent.clone()));
    if !body.trim().is_empty() {
        let body_width = u16::try_from(inner.saturating_sub(lead).max(1)).unwrap_or(u16::MAX);
        rows.extend(
            markdown::render_markdown(body, body_width)
                .into_iter()
                .map(|line| line.prefix(Span::raw(indent.clone()))),
        );
    }
    rows
}

fn section_rows(title: &str, body: &str, inner: usize) -> Vec<LinkedLine> {
    let title = markdown::render_inline(
        &terminal_text(title),
        theme::body_style().add_modifier(Modifier::BOLD),
    );
    let mut rows = LinkedLine::from(title).wrap(&WrapOptions::new(inner.max(1)));
    rows.extend(markdown::render_markdown(
        body,
        u16::try_from(inner.max(1)).unwrap_or(u16::MAX),
    ));
    rows
}

fn drafting(plan: &PlanProposal, inner: usize) -> LinkedLine {
    let sections = plan
        .tabs
        .iter()
        .map(|tab| terminal_text(&tab.title))
        .collect::<Vec<_>>()
        .join(" · ");
    let text = if sections.is_empty() {
        "Drafting…".to_string()
    } else {
        format!("Drafting {sections}…")
    };
    card::muted(&truncate_to_width_with_ellipsis(&text, inner))
}

fn footer(plan: Option<&PlanProposal>, inner: usize) -> LinkedLine {
    let sections = plan
        .map(|plan| {
            plan.tabs
                .iter()
                .map(|tab| terminal_text(&tab.title))
                .collect::<Vec<_>>()
                .join(" · ")
        })
        .unwrap_or_default();
    let hint = "Ctrl+P full plan";
    let text = if sections.is_empty() {
        hint.to_string()
    } else {
        format!("{hint}  ·  {sections}")
    };
    card::muted(&truncate_to_width_with_ellipsis(&text, inner))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::transcript::card::{RAIL, band_bg};

    const PLAN: &str = "# Cache-safe modes\n\n## Summary\nOne prompt.\n\n## Delivery Plan\n\n### 1. Envelope\nTagged sections with **escaping**.\n\n- keep raw text\n\n### 2. Policy\nDeny writes at call time.\n\n## Risks\nNone.";

    fn lines(card: &PlanCard, width: u16) -> Vec<LinkedLine> {
        plan_card_lines(card, width, &mut StageRows::default())
    }

    fn text(lines: &[LinkedLine]) -> Vec<String> {
        lines.iter().map(LinkedLine::text).collect()
    }

    fn card(markdown: &str, complete: bool) -> PlanCard {
        let mut card = crate::state::split_plan_blocks(vec![crate::state::TurnPart::Text(
            format!(
                "<proposed_plan>\n{markdown}{}",
                if complete { "\n</proposed_plan>" } else { "" }
            )
            .into(),
        )]);
        match card.remove(0) {
            crate::state::TurnPart::Plan(card) => card,
            _ => unreachable!("a plan block becomes a card"),
        }
    }

    #[test]
    fn card_shows_every_delivery_stage_in_full_and_lists_other_sections() {
        let lines = lines(&card(PLAN, true), 80);
        let rows = text(&lines);
        assert!(
            rows.iter().all(|row| row.chars().count() == 80),
            "{rows:#?}"
        );
        assert!(rows.iter().all(|row| row.starts_with(RAIL)));
        assert!(rows[1].contains("Plan  Cache-safe modes"));
        assert!(rows[1].trim_end().ends_with("2 stages"));
        let body = rows.join("\n");
        assert!(body.contains("1. Envelope"));
        assert!(body.contains("Tagged sections with escaping."));
        assert!(body.contains("keep raw text"));
        assert!(body.contains("2. Policy"));
        assert!(body.contains("Deny writes at call time."));
        assert!(
            !body.contains("One prompt."),
            "only the Delivery Plan renders"
        );
        assert!(body.contains("Ctrl+P full plan  ·  Summary · Risks"));
        assert!(
            lines
                .iter()
                .flat_map(|line| &line.line.spans)
                .all(|span| span.style.bg == Some(band_bg()))
        );
    }

    #[test]
    fn a_plan_without_stages_shows_its_sections_and_an_empty_block_offers_nothing() {
        let rows = text(&lines(
            &card(
                "# Rename\n## Summary\nRename the flag.\n## Delivery\nOne commit.",
                true,
            ),
            60,
        ));
        let body = rows.join("\n");
        assert!(body.contains("Summary") && body.contains("Rename the flag."));
        assert!(body.contains("Delivery") && body.contains("One commit."));
        assert!(!body.contains("stages"));
        assert!(body.contains("Ctrl+P full plan"));

        let empty = text(&lines(&card("# Title\n## Summary\n---", true), 60)).join("\n");
        assert!(empty.contains("This plan block has no content."));
        assert!(!empty.contains("Ctrl+P"));
    }

    #[test]
    fn streaming_card_shows_stages_as_they_arrive_without_tags() {
        let rows = text(&lines(
            &card(
                "# Cache-safe modes\n## Summary\nOne.\n## Delivery Plan\n### 1. Envelope\nTagged",
                false,
            ),
            60,
        ));
        let body = rows.join("\n");
        assert!(rows[1].trim_end().ends_with("drafting…"));
        assert!(body.contains("1. Envelope"));
        assert!(!body.contains("proposed_plan"));
        assert!(!body.contains("Ctrl+P"));
        let early = text(&lines(&card("# Cache", false), 60)).join("\n");
        assert!(early.contains("Drafting…"));
    }

    #[test]
    fn streaming_reuses_finished_stages_and_names_sections_before_the_first() {
        let early = text(&lines(
            &card("# Ship\n## Summary\nOne line.\n## Design\nTwo", false),
            60,
        ))
        .join("\n");
        assert!(early.contains("Drafting Summary · Design…"), "{early}");
        assert!(!early.contains("One line."));

        let mut stages = StageRows::default();
        let first = "# Ship\n## Delivery Plan\n### 1. Build\nDo it.\n### 2. Verify\nRun";
        plan_card_lines(&card(first, false), 60, &mut stages);
        let reused = stages.rows[0].1.as_ptr();
        let rows = text(&plan_card_lines(
            &card(&format!("{first} the tests."), false),
            60,
            &mut stages,
        ));
        assert_eq!(
            stages.rows[0].1.as_ptr(),
            reused,
            "the finished stage is not re-rendered"
        );
        assert!(rows.join("\n").contains("Run the tests."));
    }

    #[test]
    fn tracked_stages_show_progress_marks() {
        let mut tracked = card(PLAN, true);
        tracked.progress = vec![
            Some(StatusItemStatus::Completed),
            Some(StatusItemStatus::InProgress),
        ];
        let rows = text(&lines(&tracked, 80));
        assert!(rows[1].trim_end().ends_with("1/2 done"));
        let body = rows.join("\n");
        assert!(body.contains("● 1. Envelope"));
        assert!(body.contains("◐ 2. Policy"));
    }

    #[test]
    fn inline_markdown_in_titles_renders_without_its_markers() {
        let rows = text(&lines(
            &card(
                "# Add `--json` to **doctor**\n## Delivery Plan\n### 1. Wire `main()`\nBody.",
                true,
            ),
            80,
        ));
        assert!(rows[1].contains("Plan  Add --json to doctor"), "{rows:#?}");
        let body = rows.join("\n");
        assert!(body.contains("1. Wire main()"));
        assert!(!body.contains('`') && !body.contains("**"));
    }

    #[test]
    fn a_superseded_card_does_not_offer_the_full_plan() {
        let mut old = card(PLAN, true);
        old.superseded = true;
        let body = text(&lines(&old, 80)).join("\n");
        assert!(body.contains("1. Envelope"));
        assert!(!body.contains("Ctrl+P"));
    }

    #[test]
    fn narrow_widths_stay_within_bounds_and_terminal_safe() {
        let hostile = "# Title \u{1b}[31mred\n## Delivery Plan\n### 1. Step \u{1b}]8;;x\u{7}界面 verify\nBody.";
        for width in [0, 1, 8, 20, 24, 40, 120] {
            for line in lines(&card(hostile, true), width) {
                assert!(line.line.width() <= usize::from(width).max(1), "{width}");
                assert!(!line.text().contains('\u{1b}'));
            }
        }
    }
}
