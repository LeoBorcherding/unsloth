use cersei_tools::{ToolOutputProfile, ToolResult};

use crate::{Agent, events::ToolResultCompactionStage};

use super::{CompactedToolText, is_source_bearing_profile, log_tool_result_compaction};

const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const MAX_SINGLE_RESULT_CHARS: usize = 20_000;
const STRUCTURED_CAP_ANCHORS: usize = 8;

/// Builds the model-visible text for a freshly completed tool result.
pub(in crate::runner) fn cap_tool_result(
    _agent: &Agent,
    tool_call_id: &str,
    tool_name: &str,
    _tool_input: &serde_json::Value,
    result: &ToolResult,
) -> CompactedToolText {
    if result.is_error {
        return CompactedToolText::unchanged(&result.content);
    }

    cap_profiled_text(tool_call_id, tool_name, &result.output_profile, &result.content)
}

fn cap_profiled_text(
    tool_call_id: &str,
    tool_name: &str,
    profile: &ToolOutputProfile,
    content: &str,
) -> CompactedToolText {
    let lines = content.lines().collect::<Vec<_>>();
    let total_lines = lines.len();

    if total_lines > MAX_HEAD_LINES + MAX_TAIL_LINES + 5 {
        match structured_cap_choice(tool_name, profile, content, is_full_file_read(profile)) {
            StructuredCapChoice::Compact(compacted) => {
                return pre_context_compacted(
                    tool_call_id,
                    tool_name,
                    content,
                    compacted,
                    "structured-cap-profile",
                    profile.diagnostic_kind(),
                );
            }
            StructuredCapChoice::Preserve => return CompactedToolText::unchanged(content),
            StructuredCapChoice::Fallback => {}
        }

        return pre_context_compacted(
            tool_call_id,
            tool_name,
            content,
            generic_line_cap(&lines),
            "generic-line-cap",
            profile.diagnostic_kind(),
        );
    }

    if content.len() > MAX_SINGLE_RESULT_CHARS {
        match structured_cap_choice(tool_name, profile, content, true) {
            StructuredCapChoice::Compact(compacted) => {
                return pre_context_compacted(
                    tool_call_id,
                    tool_name,
                    content,
                    compacted,
                    "structured-cap-profile",
                    profile.diagnostic_kind(),
                );
            }
            StructuredCapChoice::Preserve => return CompactedToolText::unchanged(content),
            StructuredCapChoice::Fallback => {}
        }

        return pre_context_compacted(
            tool_call_id,
            tool_name,
            content,
            generic_char_cap(content),
            "generic-char-cap",
            profile.diagnostic_kind(),
        );
    }

    CompactedToolText::unchanged(content)
}

fn is_full_file_read(profile: &ToolOutputProfile) -> bool {
    matches!(
        profile,
        ToolOutputProfile::FileRead {
            requested_limit: Some(0),
            ..
        }
    )
}

enum StructuredCapChoice {
    Compact(String),
    Preserve,
    Fallback,
}

fn structured_cap_choice(
    tool_name: &str,
    profile: &ToolOutputProfile,
    content: &str,
    allow_source_profile: bool,
) -> StructuredCapChoice {
    if !allow_source_profile && is_source_bearing_profile(profile) {
        return StructuredCapChoice::Fallback;
    }

    let Some(compacted) = profile.compact_replacement(tool_name, STRUCTURED_CAP_ANCHORS) else {
        return StructuredCapChoice::Fallback;
    };

    if compacted.len() < content.len() {
        StructuredCapChoice::Compact(compacted)
    } else if profile.is_generic() {
        StructuredCapChoice::Fallback
    } else {
        StructuredCapChoice::Preserve
    }
}

fn pre_context_compacted(
    tool_call_id: &str,
    tool_name: &str,
    original: &str,
    content: String,
    strategy: &'static str,
    profile_kind: &'static str,
) -> CompactedToolText {
    log_tool_result_compaction(
        tool_name,
        original.len(),
        content.len(),
        strategy,
        profile_kind,
    );
    CompactedToolText::compacted(
        ToolResultCompactionStage::PreContextCap,
        tool_call_id,
        tool_name,
        original,
        content,
        strategy,
        profile_kind,
    )
}

fn generic_line_cap(lines: &[&str]) -> String {
    let total_lines = lines.len();
    let head = lines[..MAX_HEAD_LINES].join("\n");
    let tail = lines[total_lines.saturating_sub(MAX_TAIL_LINES)..].join("\n");
    let omitted = total_lines - MAX_HEAD_LINES - MAX_TAIL_LINES;
    format!(
        "{head}\n\n[... {omitted} lines omitted ({total_lines} total). Narrow the request if omitted source changes the plan ...]\n\n{tail}"
    )
}

fn generic_char_cap(content: &str) -> String {
    let head_chars = MAX_SINGLE_RESULT_CHARS * 70 / 100;
    let tail_chars = MAX_SINGLE_RESULT_CHARS * 20 / 100;
    let head_end = char_boundary_at_or_before(content, head_chars);
    let tail_start = char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
        &content[..head_end],
        &content[tail_start..]
    )
}

fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_at_or_after(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index < content.len() && !content.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::ToolOutputProfile;

    #[test]
    fn cap_tool_result_truncates_utf8_on_char_boundaries() {
        let content = "é".repeat(12_000);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::OPEN,
            &ToolOutputProfile::Generic,
            &content,
        );

        assert!(capped.content.contains("chars omitted"));
        assert!(capped.content.is_char_boundary(capped.content.len()));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
        assert_eq!(
            capped
                .compaction
                .as_ref()
                .and_then(|event| event.tool_call_id.as_deref()),
            Some("tool-1")
        );
    }

    #[test]
    fn cap_tool_result_uses_structured_profile_for_full_file_reads() {
        let content = (1..=300)
            .map(|line| format!("{line}  line {line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let profile = ToolOutputProfile::FileRead {
            path: "src/lib.rs".to_string(),
            start_line: Some(1),
            end_line: Some(300),
            total_lines: Some(300),
            lines_returned: Some(300),
            requested_offset: Some(0),
            requested_limit: Some(0),
        };

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::OPEN_ENTIRE_FILE,
            &profile,
            &content,
        );

        assert!(
            capped
                .content
                .contains("File content was compacted before model context: src/lib.rs:1-300")
        );
        assert!(
            capped
                .content
                .contains("do not claim these contents were inspected")
        );
        assert!(!capped.content.contains("lines omitted"));
        assert_eq!(
            capped
                .compaction
                .as_ref()
                .map(|event| event.strategy.as_str()),
            Some("structured-cap-profile")
        );
    }
}
