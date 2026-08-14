use cersei_types::PromptCommandSubagentCompletion;

// The transcript is a progress surface; the full bounded model preview remains in typed context.
const TRANSCRIPT_PREVIEW_CHARS: usize = 500;

pub(crate) fn completion_text(completion: &PromptCommandSubagentCompletion) -> String {
    let heading = completion_heading(completion);
    let preview = completion_preview(completion);
    if preview.is_empty() {
        format!("● {heading}")
    } else {
        format!("● {heading}\n  └ {preview}")
    }
}

pub(crate) fn completion_heading(completion: &PromptCommandSubagentCompletion) -> String {
    let description = single_line(completion.description());
    let description = if description.is_empty() {
        single_line(completion.agent())
    } else {
        description
    };
    let identity = crate::ui::subagents::display_agent_name(completion.agent());
    let report = completion
        .report()
        .and_then(cersei_types::SubagentReport::review_label)
        .map_or_else(String::new, |label| format!(" · {label}"));
    let continued = if completion.run.continued {
        " · continued"
    } else {
        ""
    };
    format!(
        "{identity} {}{continued}{report}: {description}",
        completion.status().as_str()
    )
}

pub(crate) fn completion_preview(completion: &PromptCommandSubagentCompletion) -> String {
    single_line(&cersei_types::text::truncate_end_with_marker(
        &completion.result_preview,
        TRANSCRIPT_PREVIEW_CHARS,
        "…",
    ))
}

fn single_line(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use cersei_types::{PromptCommandSubagentCompletion, SubagentRunStatus};

    use super::*;

    #[test]
    fn completion_notice_is_human_readable_and_bounded() {
        let completion = PromptCommandSubagentCompletion::new(
            "agent-private-id",
            "explore",
            "Trace auth\ncallers",
            SubagentRunStatus::Completed,
            "x".repeat(600),
        )
        .with_result_truncated(true);

        let notice = completion_text(&completion);

        assert!(notice.starts_with("● Explore completed: Trace auth callers\n  └ "));
        assert!(notice.ends_with('…'));
        assert!(!notice.contains("agent-private-id"));
        assert!(!notice.contains("<subagent_completion>"));
    }
}

// Rust guideline compliant 2026-02-21
