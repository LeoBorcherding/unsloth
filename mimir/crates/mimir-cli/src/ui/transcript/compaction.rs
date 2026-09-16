use ratatui::text::{Line, Span};

use crate::state::HistoryCheckpointNotice;
use crate::ui::theme;

use super::tool::ToolOutputMode;

use super::formatting::ASSISTANT_MARKER;

pub(super) fn compaction_lines(
    notice: &HistoryCheckpointNotice,
    _width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut lines = vec![summary_line(notice)];
    if output_mode == ToolOutputMode::Preview && !notice.expanded {
        return lines;
    }
    if let Some(reason) = notice.reason.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  reason: {reason}"),
            theme::body_style(),
        )));
    }
    for message in &notice.messages {
        let role = match message.role() {
            mimir_types::Role::User => "user",
            mimir_types::Role::Assistant => "assistant",
            mimir_types::Role::System => "system",
            mimir_types::Role::ToolResult => "tool",
        };
        for (index, line) in message.display_text().lines().enumerate() {
            let prefix = if index == 0 {
                format!("  {role}: ")
            } else {
                "    ".to_string()
            };
            lines.push(Line::from(Span::styled(
                format!("{prefix}{line}"),
                theme::body_style(),
            )));
        }
    }
    lines
}

fn summary_line(notice: &HistoryCheckpointNotice) -> Line<'static> {
    let message = match notice.phase {
        mimir_agent::HistoryCheckpointPhase::Applied => {
            match (notice.before_request_tokens, notice.after_request_tokens) {
                (Some(before), Some(after)) => {
                    let qualifier = match notice.measurement_basis {
                        Some(
                            mimir_memory::SessionCompactionMeasurementBasis::ProjectedMessages,
                        ) => "projected estimate ",
                        Some(mimir_memory::SessionCompactionMeasurementBasis::AssembledRequest)
                        | None => "",
                    };
                    format!(
                        "context compressed from {before} tokens to {after} tokens ({qualifier}measurement)"
                    )
                }
                _ => "context has been compressed".to_string(),
            }
        }
        phase => notice.reason.as_deref().map_or_else(
            || format!("context compression {}", phase_label(phase)),
            |reason| format!("context compression {}: {reason}", phase_label(phase)),
        ),
    };
    let hint = if notice.phase == mimir_agent::HistoryCheckpointPhase::Applied
        && !notice.messages.is_empty()
        && !notice.expanded
    {
        " (ctrl+o to expand)"
    } else {
        ""
    };
    Line::from(vec![
        Span::styled(ASSISTANT_MARKER, theme::tool_name_style()),
        Span::styled(
            format!("{} {message}{hint}", notice.trigger_label()),
            theme::tool_activity_detail_style(),
        ),
    ])
}

const fn phase_label(phase: mimir_agent::HistoryCheckpointPhase) -> &'static str {
    match phase {
        mimir_agent::HistoryCheckpointPhase::Running => "running",
        mimir_agent::HistoryCheckpointPhase::Applied => "applied",
        mimir_agent::HistoryCheckpointPhase::Skipped => "skipped",
        mimir_agent::HistoryCheckpointPhase::Failed => "failed",
    }
}

#[cfg(test)]
mod tests {
    use mimir_agent::HistoryCheckpointPhase;
    use mimir_memory::SessionCompactionTrigger;

    use super::*;

    fn notice(trigger: SessionCompactionTrigger) -> HistoryCheckpointNotice {
        HistoryCheckpointNotice {
            checkpoint_id: Some("checkpoint-1".to_string()),
            trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
            messages: vec![mimir_types::Message::user("exact persisted summary")],
            before_request_tokens: Some(232_000),
            after_request_tokens: Some(12_000),

            measurement_basis: Some(
                mimir_memory::SessionCompactionMeasurementBasis::AssembledRequest,
            ),
            expanded: false,
        }
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn preview_identifies_trigger_and_measurement() {
        let manual = compaction_lines(
            &notice(SessionCompactionTrigger::Manual),
            72,
            ToolOutputMode::Preview,
        );
        assert_eq!(
            line_text(&manual[0]),
            "◆︎ Manual context compressed from 232000 tokens to 12000 tokens (measurement) (ctrl+o to expand)"
        );
        let automatic = compaction_lines(
            &notice(SessionCompactionTrigger::Automatic),
            72,
            ToolOutputMode::Preview,
        );
        assert!(line_text(&automatic[0]).contains("Automatic context compressed"));
    }

    #[test]
    fn expanded_notice_uses_exact_persisted_messages() {
        let mut notice = notice(SessionCompactionTrigger::Automatic);
        notice.expanded = true;
        let lines = compaction_lines(&notice, 72, ToolOutputMode::Preview);
        assert_eq!(line_text(&lines[1]), "  user: exact persisted summary");
    }
}
