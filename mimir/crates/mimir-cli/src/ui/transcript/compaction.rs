use ratatui::text::{Line, Span};

use cersei::events::{ContextCompactionResult, ContextCompactionStrategy};

use crate::{app::App, state::TurnPart, ui::theme};

use super::tool::ToolOutputMode;

pub(super) fn latest_compaction_result(app: &App) -> Option<&ContextCompactionResult> {
    app.state
        .transcript
        .turns
        .iter()
        .rev()
        .flat_map(|turn| turn.parts.iter().rev())
        .find_map(|part| match part {
            TurnPart::Compaction(result) => Some(result),
            TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Tool(_) | TurnPart::Bash(_) => {
                None
            }
        })
}

pub(super) fn compaction_lines(
    result: &ContextCompactionResult,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    if output_mode == ToolOutputMode::Preview {
        return vec![Line::from(Span::styled(
            format!(
                "[compaction] Compacted from {} tokens (Ctrl+T to see the full transcript)",
                comma_count(result.tokens_before)
            ),
            theme::muted_style(),
        ))];
    }

    let mut lines = vec![
        Line::from(Span::styled(
            "[compaction] Compacted context",
            theme::system_marker_style(),
        )),
        Line::from(Span::styled(
            format!(
                "  tokens: {} -> {}",
                comma_count(result.tokens_before),
                comma_count(result.tokens_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!(
                "  messages: {} -> {}",
                comma_count(result.messages_before),
                comma_count(result.messages_after)
            ),
            theme::body_style(),
        )),
        Line::from(Span::styled(
            format!("  strategy: {}", strategy_label(result.strategy)),
            theme::body_style(),
        )),
    ];

    let summary = result.summary.trim();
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

fn markdown_summary_lines(summary: &str, width: u16) -> Vec<Line<'static>> {
    let content_width = width.saturating_sub(2).max(1);
    super::super::markdown::render_markdown(summary, content_width)
}

fn strategy_label(strategy: ContextCompactionStrategy) -> &'static str {
    match strategy {
        ContextCompactionStrategy::LlmSummary => "llm_summary",
        ContextCompactionStrategy::FallbackSnip => "fallback_snip",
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
