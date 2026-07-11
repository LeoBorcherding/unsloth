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
    lines
}

fn summary_line(notice: &HistoryCheckpointNotice) -> Line<'static> {
    let message = match (notice.trigger, notice.phase) {
        (
            cersei_memory::SessionCompactionTrigger::Manual,
            cersei_agent::HistoryCheckpointPhase::Applied,
        ) => "The context has been compressed!".to_string(),
        (cersei_memory::SessionCompactionTrigger::Manual, phase) => {
            notice.reason.as_deref().map_or_else(
                || format!("Context compression {}", phase_label(phase)),
                |reason| format!("Context compression {}: {reason}", phase_label(phase)),
            )
        }
        (cersei_memory::SessionCompactionTrigger::Automatic, phase) => {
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
        cersei_agent::HistoryCheckpointPhase::Running => "running",
        cersei_agent::HistoryCheckpointPhase::Applied => "applied",
        cersei_agent::HistoryCheckpointPhase::Skipped => "skipped",
        cersei_agent::HistoryCheckpointPhase::Failed => "failed",
    }
}

#[cfg(test)]
mod tests {
    use cersei_agent::HistoryCheckpointPhase;
    use cersei_memory::SessionCompactionTrigger;

    use super::*;

    fn notice(trigger: SessionCompactionTrigger) -> HistoryCheckpointNotice {
        HistoryCheckpointNotice {
            trigger,
            phase: HistoryCheckpointPhase::Applied,
            reason: None,
        }
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn preview_identifies_trigger() {
        let manual = compaction_lines(
            &notice(SessionCompactionTrigger::Manual),
            72,
            ToolOutputMode::Preview,
        );
        assert_eq!(line_text(&manual[0]), "● The context has been compressed!");
        let automatic = compaction_lines(
            &notice(SessionCompactionTrigger::Automatic),
            72,
            ToolOutputMode::Preview,
        );
        assert_eq!(
            line_text(&automatic[0]),
            "● Automatic context compression applied"
        );
    }
}
