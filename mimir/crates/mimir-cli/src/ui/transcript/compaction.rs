use ratatui::text::{Line, Span};

use cersei_agent::{
    ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    events::ContextCompactionOutcome,
};

use crate::{app::App, state::TurnPart, ui::theme};

use super::tool::ToolOutputMode;

const COMPACTION_TAG: &str = "[compaction]";
const PREVIEW_LEFT_PADDING: &str = "  ";

pub(super) fn latest_compaction_result(app: &App) -> Option<&ContextCompactionOutcome> {
    app.state
        .transcript
        .turns
        .iter()
        .rev()
        .flat_map(|turn| turn.parts.iter().rev())
        .find_map(|part| match part {
            TurnPart::Compaction(result) => Some(result),
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Bash(_)
            | TurnPart::BranchSummary(_) => None,
        })
}

pub(super) fn compaction_lines(
    outcome: &ContextCompactionOutcome,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    if output_mode == ToolOutputMode::Preview {
        return preview_notice_lines(outcome, width);
    }

    let mut lines = vec![
        header_line(outcome.status),
        Line::from(Span::styled(
            format!(
                "  tokens: {} -> {}",
                comma_count(outcome.tokens_before),
                comma_count(outcome.tokens_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!("  window: {}", comma_count(outcome.context_window)),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!(
                "  messages: {} -> {}",
                comma_count(outcome.messages_before),
                comma_count(outcome.messages_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!("  status: {}", outcome.status.as_str()),
            theme::body_style(),
        )),
    ];

    if let Some(reason) = outcome.reason {
        lines.push(Line::from(Span::styled(
            format!("  reason: {}", reason_label(reason)),
            theme::body_style(),
        )));
    }
    if let Some(strategy) = outcome.strategy {
        lines.push(Line::from(Span::styled(
            format!("  strategy: {}", strategy_label(strategy)),
            theme::body_style(),
        )));
    }
    if outcome.kept_message_count > 0 || outcome.kept_token_estimate > 0 {
        lines.push(Line::from(Span::styled(
            format!(
                "  kept suffix: {} messages, {} tokens",
                comma_count(outcome.kept_message_count),
                comma_count(outcome.kept_token_estimate)
            ),
            theme::body_style(),
        )));
    }
    lines.push(Line::from(Span::styled(
        format!("  before: {}", outcome.before_breakdown),
        theme::body_style(),
    )));
    lines.push(Line::from(Span::styled(
        format!("  after: {}", outcome.after_breakdown),
        theme::body_style(),
    )));

    let summary = outcome.summary.trim();
    if !summary.is_empty() {
        lines.push(Line::from(Span::styled("  summary:", theme::muted_style())));
        for line in markdown_summary_lines(summary, width) {
            let mut spans = vec![Span::raw("  ")];
            spans.extend(line.spans);
            lines.push(Line::from(spans).style(theme::body_style()));
        }
    }
    lines
}

fn preview_notice_lines(outcome: &ContextCompactionOutcome, width: u16) -> Vec<Line<'static>> {
    vec![
        preview_blank_line(width),
        preview_notice_line(outcome, width),
        preview_blank_line(width),
    ]
}

fn preview_notice_line(outcome: &ContextCompactionOutcome, width: u16) -> Line<'static> {
    let detail = preview_detail(outcome);
    let content_width = PREVIEW_LEFT_PADDING
        .len()
        .saturating_add(COMPACTION_TAG.len())
        .saturating_add(1)
        .saturating_add(detail.len());
    let trailing_padding = usize::from(width).saturating_sub(content_width);
    Line::from(vec![
        Span::styled(PREVIEW_LEFT_PADDING, theme::prompt_style()),
        Span::styled(
            COMPACTION_TAG,
            theme::system_marker_style().bg(theme::PROMPT_BG),
        ),
        Span::styled(" ", theme::prompt_style()),
        Span::styled(detail, theme::prompt_style()),
        Span::styled(" ".repeat(trailing_padding), theme::prompt_style()),
    ])
    .style(theme::prompt_style())
}

fn preview_blank_line(width: u16) -> Line<'static> {
    Line::from(Span::styled(
        " ".repeat(usize::from(width)),
        theme::prompt_style(),
    ))
    .style(theme::prompt_style())
}

fn preview_detail(outcome: &ContextCompactionOutcome) -> String {
    match outcome.status {
        ContextCompactionStatus::Succeeded => format!(
            "Compacted context: {} -> {} tokens",
            comma_count(outcome.tokens_before),
            comma_count(outcome.tokens_after)
        ),
        ContextCompactionStatus::Ineffective => format!(
            "Compaction ineffective: {} -> {} / {} tokens",
            comma_count(outcome.tokens_before),
            comma_count(outcome.tokens_after),
            comma_count(outcome.context_window)
        ),
        ContextCompactionStatus::Failed => {
            let reason = outcome.reason.map_or("failed", reason_label);
            format!("Compaction skipped: {reason}")
        }
    }
}

fn header_line(status: ContextCompactionStatus) -> Line<'static> {
    Line::from(vec![
        Span::styled(COMPACTION_TAG, theme::system_marker_style()),
        Span::styled(" ", theme::system_marker_style()),
        Span::styled(header_label(status), theme::system_marker_style()),
    ])
}

fn header_label(status: ContextCompactionStatus) -> &'static str {
    match status {
        ContextCompactionStatus::Succeeded => "Compacted context",
        ContextCompactionStatus::Ineffective => "Compaction ineffective",
        ContextCompactionStatus::Failed => "Compaction skipped",
    }
}

fn markdown_summary_lines(summary: &str, width: u16) -> Vec<Line<'static>> {
    let content_width = width.saturating_sub(2).max(1);
    super::super::markdown::render_markdown(summary, content_width)
}

fn strategy_label(strategy: ContextCompactionStrategy) -> &'static str {
    match strategy {
        ContextCompactionStrategy::LlmSummary => "llm_summary",
    }
}

fn reason_label(reason: ContextCompactionReason) -> &'static str {
    match reason {
        ContextCompactionReason::StaticOverheadExceedsContextWindow => {
            "static prompt/tools exceed context window"
        }
        ContextCompactionReason::NoCompactableHistory => "no compactable history",
        ContextCompactionReason::NoReduction => "no reduction",
        ContextCompactionReason::SummaryFailed => "summary failed",
    }
}

fn comma_count(value: impl TryInto<u64>) -> String {
    let value = value.try_into().unwrap_or(u64::MAX);
    let raw = value.to_string();
    let mut output = String::with_capacity(raw.len() + raw.len() / 3);
    for (index, ch) in raw.chars().rev().enumerate() {
        if index > 0 && index.is_multiple_of(3) {
            output.push(',');
        }
        output.push(ch);
    }
    output.chars().rev().collect()
}

#[cfg(test)]
mod tests {
    use cersei_agent::ContextTokenBreakdown;
    use ratatui::{
        buffer::Buffer,
        layout::Rect,
        widgets::{Paragraph, Widget},
    };

    use super::*;

    fn compaction_outcome() -> ContextCompactionOutcome {
        ContextCompactionOutcome {
            turn: 2,
            tokens_before: 233_509,
            tokens_after: 21_004,
            input_token_estimate: 18_000,
            output_token_estimate: 3_004,
            messages_before: 44,
            messages_after: 11,
            context_window: 200_000,
            kept_message_count: 2,
            kept_token_estimate: 512,
            status: ContextCompactionStatus::Succeeded,
            reason: None,
            strategy: Some(ContextCompactionStrategy::LlmSummary),
            before_breakdown: ContextTokenBreakdown {
                total_tokens: 233_509,
                system_prompt_tokens: 8_000,
                tool_definitions_tokens: 6_000,
                conversation_history_tokens: 200_000,
                tool_results_tokens: 19_509,
                attachments_tokens: 0,
            },
            after_breakdown: ContextTokenBreakdown {
                total_tokens: 21_004,
                system_prompt_tokens: 8_000,
                tool_definitions_tokens: 6_000,
                conversation_history_tokens: 7_004,
                tool_results_tokens: 0,
                attachments_tokens: 0,
            },
            summary: "- Preserved repository findings.".to_string(),
        }
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect()
    }

    #[test]
    fn preview_notice_uses_prompt_style_three_row_block() {
        let lines = compaction_lines(&compaction_outcome(), 72, ToolOutputMode::Preview);

        assert_eq!(lines.len(), 3);
        assert_eq!(
            line_text(&lines[1]).trim_end(),
            "  [compaction] Compacted context: 233,509 -> 21,004 tokens"
        );

        let area = Rect::new(0, 0, 72, 3);
        let mut buffer = Buffer::empty(area);
        Paragraph::new(lines).render(area, &mut buffer);

        for row in area.y..area.bottom() {
            assert!(
                (area.x..area.right())
                    .all(|column| { buffer[(column, row)].bg == theme::PROMPT_BG })
            );
        }
        assert!(row_text(&buffer, area, 0).trim().is_empty());
        assert!(row_text(&buffer, area, 2).trim().is_empty());
        assert_eq!(buffer[(2, 1)].symbol(), "[");
        assert_eq!(buffer[(2, 1)].fg, theme::WARNING);
        assert_eq!(buffer[(2, 1)].bg, theme::PROMPT_BG);
    }

    #[test]
    fn full_details_render_without_target_line() {
        let lines = compaction_lines(&compaction_outcome(), 100, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(lines.iter().any(|line| line == "  window: 200,000"));
        assert!(!lines.iter().any(|line| line.contains("target:")));
    }

    #[test]
    fn successful_partial_reduction_renders_compacted_context() {
        let mut outcome = compaction_outcome();
        outcome.tokens_after = 210_000;
        outcome.status = ContextCompactionStatus::Succeeded;
        outcome.reason = None;

        let lines = compaction_lines(&outcome, 100, ToolOutputMode::Preview);

        assert!(
            line_text(&lines[1])
                .contains("[compaction] Compacted context: 233,509 -> 210,000 tokens")
        );
    }

    #[test]
    fn no_reduction_renders_compaction_ineffective() {
        let mut outcome = compaction_outcome();
        outcome.tokens_after = outcome.tokens_before;
        outcome.status = ContextCompactionStatus::Ineffective;
        outcome.reason = Some(ContextCompactionReason::NoReduction);

        let lines = compaction_lines(&outcome, 100, ToolOutputMode::Preview);

        assert!(
            line_text(&lines[1]).contains(
                "[compaction] Compaction ineffective: 233,509 -> 233,509 / 200,000 tokens"
            )
        );
    }
}
