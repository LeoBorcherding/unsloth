use super::{cell::TranscriptCell, tool::ToolOutputMode};
use crate::state::SubagentNotice;
use crate::ui::hyperlink::LinkedLine;
use ratatui::text::Line;
use std::fmt::Write as _;

pub(super) fn notice_lines(
    notice: &SubagentNotice,
    width: u16,
    mode: ToolOutputMode,
) -> super::RenderedSegment {
    match notice {
        SubagentNotice::Waiting(count) => {
            let noun = if *count == 1 {
                "assignment"
            } else {
                "assignments"
            };
            let lines = vec![ratatui::text::Line::from(vec![
                ratatui::text::Span::styled(
                    crate::ui::text::width::truncate_to_width("◆︎ ", usize::from(width)),
                    crate::ui::theme::running_style(),
                ),
                ratatui::text::Span::styled(
                    crate::ui::text::width::truncate_to_width(
                        &format!("Waiting · {count} {noun}"),
                        usize::from(width.saturating_sub(2)),
                    ),
                    crate::ui::theme::tool_name_style(),
                ),
            ])];
            super::RenderedSegment::from(lines).with_pending_header(true)
        }
        SubagentNotice::Completion { .. } => completion_lines(&[notice], width, mode),
    }
}

pub(super) fn completion_lines(
    notices: &[&SubagentNotice],
    width: u16,
    mode: ToolOutputMode,
) -> super::RenderedSegment {
    use crate::ui::{text::width::truncate_to_width, theme};
    use mimir_types::SubagentRunStatus;
    use ratatui::text::Span;
    let mut lines = Vec::new();
    if notices.len() > 1 {
        lines.push(Line::from(vec![
            Span::styled(truncate_to_width(if notices.iter().all(|notice| matches!(notice, SubagentNotice::Completion { completion, .. } if completion.run.status == SubagentRunStatus::Completed)) { "✓ " } else { "◆︎ " }, usize::from(width)), theme::tool_name_style()),
            Span::styled(
                truncate_to_width(&format!("{} assignments", notices.len()), usize::from(width.saturating_sub(2))),
                theme::tool_name_style(),
            ),
        ]).into());
    }
    for (index, notice) in notices.iter().enumerate() {
        let SubagentNotice::Completion {
            completion,
            delivered,
            ..
        } = notice
        else {
            continue;
        };
        let (marker, suffix, style) = match completion.run.status {
            SubagentRunStatus::Completed => ("✓", "", theme::tool_name_style()),
            SubagentRunStatus::Deadline => ("◷", " · timed out", theme::error_style()),
            SubagentRunStatus::Stopped => ("■", " · stopped", theme::error_style()),
            SubagentRunStatus::Interrupted => ("■", " · interrupted", theme::error_style()),
            SubagentRunStatus::Failed => ("✗", " · failed", theme::error_style()),
            SubagentRunStatus::Queued | SubagentRunStatus::Running => {
                unreachable!("completion is terminal")
            }
        };
        let prefix = if notices.len() > 1 {
            let branch = if index + 1 == notices.len() {
                '└'
            } else {
                '├'
            };
            format!("  {branch} {marker} ")
        } else {
            format!("{marker} ")
        };
        let available = usize::from(width).saturating_sub(prefix.chars().count());
        lines.push(
            Line::from(vec![
                Span::styled(truncate_to_width(&prefix, usize::from(width)), style),
                Span::styled(
                    truncate_to_width(
                        &format!(
                            "{}{suffix}",
                            crate::ui::subagents::single_line(&completion.run.description)
                        ),
                        available,
                    ),
                    theme::tool_activity_detail_style(),
                ),
            ])
            .into(),
        );
        if mode != ToolOutputMode::Full {
            continue;
        }
        lines.extend(completion_details(completion, *delivered, width));
    }
    lines.into()
}

fn completion_details(
    completion: &mimir_types::PromptCommandSubagentCompletion,
    delivered: bool,
    width: u16,
) -> Vec<LinkedLine> {
    let mut lines = Vec::new();
    let run = &completion.run;
    let mut identity = format!(
        "{} · {}",
        crate::ui::subagents::display_agent_name(&run.agent),
        run.agent_id
    );
    if let Some(attempt) = run.attempt {
        let _ = write!(identity, " · attempt {attempt}");
    }
    identity.push_str(if delivered {
        " · result delivered"
    } else {
        " · awaiting delivery"
    });
    lines.extend(TranscriptCell::System { content: &identity }.display_lines(width));
    lines.extend(
        TranscriptCell::System {
            content: &crate::ui::subagents::presentation_work_metrics(run),
        }
        .display_lines(width),
    );
    if !delivered {
        return lines;
    }
    if completion.result_truncated {
        lines.extend(
            TranscriptCell::System {
                content: "Model-delivered preview was shortened.",
            }
            .display_lines(width),
        );
    }
    lines.extend(
        TranscriptCell::Assistant {
            content: &completion.result_preview,
        }
        .display_lines(width),
    );
    if let Some(report) = &completion.report {
        lines.extend(
            TranscriptCell::Assistant {
                content: &report.render_markdown(),
            }
            .display_lines(width),
        );
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{PromptCommandSubagentCompletion, SubagentRunStatus};

    fn rendered(notice: &SubagentNotice, mode: ToolOutputMode, width: u16) -> String {
        notice_lines(notice, width, mode)
            .lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn subagent_notice_expands_exact_delivered_preview_and_complete_report() {
        use std::fmt::Write as _;
        let mut preview = String::new();
        for index in 0..250 {
            let _ = writeln!(preview, "Delivered line {index:03}: exact response.");
        }
        assert!(preview.len() > 4_000);
        let mut completion = PromptCommandSubagentCompletion::new(
            "run",
            "explore",
            "Inspect",
            SubagentRunStatus::Completed,
            preview.clone(),
        );
        completion.report = Some(mimir_types::SubagentReport {
            role: mimir_types::SubagentRole::Explore,
            summary: "Structured report summary".into(),
            payload: mimir_types::SubagentReportPayload::Investigation(
                mimir_types::InvestigationReport {
                    findings: Vec::new(),
                    uncertainties: vec!["Preserved uncertainty".into()],
                    recommended_next_steps: vec!["Preserved final report field".into()],
                },
            ),
        });
        let mut notice = SubagentNotice::Completion {
            completion: Box::new(completion),
            delivered: true,
            tool_call_id: Some("launch".into()),
        };
        for width in [40, 120] {
            let full = rendered(&notice, ToolOutputMode::Full, width);
            for line in preview.lines() {
                assert!(full.contains(line), "missing {line}");
            }
            assert!(full.contains("Preserved final report field"));
            assert!(!full.contains("shortened"));
            assert!(!rendered(&notice, ToolOutputMode::Preview, width).contains("Delivered line"));
        }
        if let SubagentNotice::Completion { completion, .. } = &mut notice {
            completion.result_truncated = true;
            completion.result_preview = "Only this shortened preview reached the model".into();
        }
        let full = rendered(&notice, ToolOutputMode::Full, 120);
        assert!(full.contains("Model-delivered preview was shortened."));
        assert!(full.contains("Only this shortened preview reached the model"));
        assert!(!full.contains("Delivered line"));
        if let SubagentNotice::Completion { delivered, .. } = &mut notice {
            *delivered = false;
        }
        let pending = rendered(&notice, ToolOutputMode::Full, 120);
        assert!(pending.contains("awaiting delivery"));
        assert!(!pending.contains("Only this shortened preview"));
    }
}
