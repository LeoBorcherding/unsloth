use super::{cell::TranscriptCell, tool::ToolOutputMode};
use crate::state::SubagentNotice;
use ratatui::text::Line;

pub(super) fn notice_lines(
    notice: &SubagentNotice,
    width: u16,
    mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let title = match notice {
        SubagentNotice::Waiting(count) => format!("Waiting for subagents · {count} remaining"),
        SubagentNotice::Resuming(names) => format!("Resuming with {names}"),
        SubagentNotice::Completion {
            completion,
            delivered,
            ..
        } => {
            let delivery = if *delivered {
                "result received"
            } else {
                "result pending delivery"
            };
            format!(
                "{} · {} · {} — {delivery}",
                completion.run.agent,
                completion.run.description,
                completion.run.status.as_str()
            )
        }
    };
    let mut lines = TranscriptCell::System { content: &title }.display_lines(width);
    if mode == ToolOutputMode::Full
        && let SubagentNotice::Completion {
            completion,
            delivered: true,
            ..
        } = notice
    {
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
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{PromptCommandSubagentCompletion, SubagentRunStatus};

    fn rendered(notice: &SubagentNotice, mode: ToolOutputMode, width: u16) -> String {
        notice_lines(notice, width, mode)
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
        assert!(pending.contains("result pending delivery"));
        assert!(!pending.contains("Only this shortened preview"));
    }
}
