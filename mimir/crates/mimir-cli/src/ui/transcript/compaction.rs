use ratatui::text::{Line, Span};

use crate::state::HistoryCheckpointNotice;
use crate::ui::theme;

use super::tool::ToolOutputMode;

pub(super) fn compaction_lines(
    notice: &HistoryCheckpointNotice,
    _width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut lines = vec![summary_line(notice)];
    if output_mode == ToolOutputMode::Preview {
        return lines;
    }

    if let Some(reason) = notice.reason.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  reason: {reason}"),
            theme::body_style(),
        )));
    }
    if let Some(source_run_id) = notice.source_run_id.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  source run: {source_run_id}"),
            theme::body_style(),
        )));
    }
    if let Some(tokens_before) = notice.tokens_before {
        lines.push(Line::from(Span::styled(
            format!("  source tokens: {}", comma_count(tokens_before)),
            theme::body_style(),
        )));
    }
    if let Some(retention) = notice.retention {
        lines.push(Line::from(Span::styled(
            format!(
                "  retained: {} tool results, {} commands, {} changed files",
                retention.tool_results, retention.shell_commands, retention.changed_files
            ),
            theme::body_style(),
        )));
    }
    if let Some(intent_id) = notice.intent_id.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  intent ID: {intent_id}"),
            theme::body_style(),
        )));
    }
    if let Some(checkpoint_id) = notice.checkpoint_id.as_deref() {
        lines.push(Line::from(Span::styled(
            format!("  checkpoint ID: {checkpoint_id}"),
            theme::body_style(),
        )));
    }
    lines
}

fn summary_line(notice: &HistoryCheckpointNotice) -> Line<'static> {
    let message = match (notice.origin, notice.phase) {
        (
            cersei_memory::SessionCompactionOrigin::ManualQueued,
            cersei_agent::HistoryCheckpointPhase::Queued,
        ) if notice.reason.as_deref() == Some("already queued") => {
            "Context compression is already queued before the next task".to_string()
        }
        (
            cersei_memory::SessionCompactionOrigin::ManualQueued,
            cersei_agent::HistoryCheckpointPhase::Queued,
        ) => "Context will be compressed before the next task".to_string(),
        (
            cersei_memory::SessionCompactionOrigin::ManualQueued,
            cersei_agent::HistoryCheckpointPhase::Applied,
        ) => "The context has been compressed!".to_string(),
        (cersei_memory::SessionCompactionOrigin::ManualQueued, phase) => {
            notice.reason.as_deref().map_or_else(
                || format!("Context compression {}", phase_label(phase)),
                |reason| format!("Context compression {}: {reason}", phase_label(phase)),
            )
        }
        (cersei_memory::SessionCompactionOrigin::OverflowGuard, phase) => {
            notice.reason.as_deref().map_or_else(
                || format!("Overflow context compression {}", phase_label(phase)),
                |reason| {
                    format!(
                        "Overflow context compression {}: {reason}",
                        phase_label(phase)
                    )
                },
            )
        }
        (cersei_memory::SessionCompactionOrigin::AutomaticTaskBoundary, phase) => {
            format!("Automatic context compression {}", phase_label(phase))
        }
    };
    Line::from(vec![
        Span::styled("● ", theme::tool_name_style()),
        Span::styled(message, theme::tool_activity_detail_style()),
    ])
}

const fn phase_label(phase: cersei_agent::HistoryCheckpointPhase) -> &'static str {
    match phase {
        cersei_agent::HistoryCheckpointPhase::Queued => "queued",
        cersei_agent::HistoryCheckpointPhase::Synchronizing => "synchronizing",
        cersei_agent::HistoryCheckpointPhase::Preparing => "preparing",
        cersei_agent::HistoryCheckpointPhase::Waiting => "waiting",
        cersei_agent::HistoryCheckpointPhase::Running => "running",
        cersei_agent::HistoryCheckpointPhase::Applied => "applied",
        cersei_agent::HistoryCheckpointPhase::Skipped => "skipped",
        cersei_agent::HistoryCheckpointPhase::Failed => "failed",
        cersei_agent::HistoryCheckpointPhase::Cancelled => "cancelled",
    }
}

fn comma_count(value: u64) -> String {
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
    use cersei_agent::HistoryCheckpointPhase;
    use cersei_memory::{SessionCompactionOrigin, SessionOutputRetentionCounts};

    use super::*;

    fn notice(
        origin: SessionCompactionOrigin,
        phase: HistoryCheckpointPhase,
    ) -> HistoryCheckpointNotice {
        HistoryCheckpointNotice {
            origin,
            phase,

            ordering: cersei_agent::HistoryCheckpointOrder::live(1, 1),
            source_run_id: Some("run-1".to_string()),
            intent_id: Some("intent-1".to_string()),
            checkpoint_id: None,
            reason: None,
            tokens_before: Some(233_509),
            retention: Some(SessionOutputRetentionCounts {
                tool_results: 4,
                shell_commands: 2,
                changed_files: 1,
                ..SessionOutputRetentionCounts::default()
            }),
        }
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn preview_identifies_origin_and_phase() {
        for (origin, expected) in [
            (
                SessionCompactionOrigin::AutomaticTaskBoundary,
                "● Automatic context compression applied",
            ),
            (
                SessionCompactionOrigin::ManualQueued,
                "● The context has been compressed!",
            ),
            (
                SessionCompactionOrigin::OverflowGuard,
                "● Overflow context compression applied",
            ),
        ] {
            let lines = compaction_lines(
                &notice(origin, HistoryCheckpointPhase::Applied),
                72,
                ToolOutputMode::Preview,
            );
            assert_eq!(lines.len(), 1);
            assert_eq!(line_text(&lines[0]), expected);
        }
    }

    #[test]
    fn full_view_preserves_checkpoint_metadata() {
        let lines = compaction_lines(
            &notice(
                SessionCompactionOrigin::ManualQueued,
                HistoryCheckpointPhase::Applied,
            ),
            100,
            ToolOutputMode::Full,
        )
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

        assert!(lines.iter().any(|line| line == "  source run: run-1"));
        assert!(lines.iter().any(|line| line == "  source tokens: 233,509"));
        assert!(
            lines
                .iter()
                .any(|line| line == "  retained: 4 tool results, 2 commands, 1 changed files")
        );
        assert!(lines.iter().any(|line| line == "  intent ID: intent-1"));
        assert!(
            lines
                .iter()
                .all(|line| !line.contains("checkpoint:")
                    && !line.contains("CONTINUATION_CHECKPOINT"))
        );
    }
}
