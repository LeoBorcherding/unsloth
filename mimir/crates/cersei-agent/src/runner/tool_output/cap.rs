use cersei_tools::{
    FILE_SCROLL_WINDOW_LINES, ToolOutputProfile, ToolResult, ToolRetryPolicy, tool_names,
};

use crate::{Agent, events::ToolResultCompactionStage};

use super::{CompactedToolText, is_source_bearing_profile, log_tool_result_compaction};

const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const FULL_FILE_PRE_CONTEXT_CAP_LINES: usize = 500;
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
    if result.is_error
        && matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected | ToolRetryPolicy::PolicyDenied
        )
    {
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
    let full_file_read = is_full_file_read(profile);

    if total_lines > pre_context_line_cap(tool_name, profile, full_file_read) {
        match structured_cap_choice(tool_name, profile, content, full_file_read) {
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

fn pre_context_line_cap(
    tool_name: &str,
    profile: &ToolOutputProfile,
    full_file_read: bool,
) -> usize {
    if full_file_read {
        FULL_FILE_PRE_CONTEXT_CAP_LINES
    } else if is_scroll_file_read(tool_name, profile) {
        FILE_SCROLL_WINDOW_LINES
    } else {
        MAX_HEAD_LINES + MAX_TAIL_LINES + 5
    }
}

fn is_scroll_file_read(tool_name: &str, profile: &ToolOutputProfile) -> bool {
    matches!(tool_name, tool_names::SCROLL_DOWN | tool_names::SCROLL_UP)
        && matches!(
            profile,
            ToolOutputProfile::FileRead {
                requested_limit: Some(limit),
                ..
            } if *limit <= u64::try_from(FILE_SCROLL_WINDOW_LINES).unwrap_or(u64::MAX)
        )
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
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::ToolOutputProfile;

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("cap tests never call the provider")
        }
    }

    fn agent_for_output_tests() -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .build_sync()
            .expect("agent should build")
    }

    fn numbered_lines(line_count: u64) -> String {
        (1..=line_count)
            .map(|line| format!("{line}  line {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn full_file_read_profile(line_count: u64) -> ToolOutputProfile {
        ToolOutputProfile::FileRead {
            path: "src/lib.rs".to_string(),
            anchors: None,
            start_line: Some(1),
            end_line: Some(line_count),
            total_lines: Some(line_count),
            lines_returned: Some(line_count),
            requested_offset: Some(0),
            requested_limit: Some(0),
        }
    }

    fn scroll_file_read_profile(start_line: u64, line_count: u64) -> ToolOutputProfile {
        ToolOutputProfile::FileRead {
            path: "src/lib.rs".to_string(),
            anchors: None,
            start_line: Some(start_line),
            end_line: Some(start_line + line_count - 1),
            total_lines: Some(1_000),
            lines_returned: Some(line_count),
            requested_offset: Some(start_line - 1),
            requested_limit: Some(line_count),
        }
    }

    #[test]
    fn cap_tool_result_runs_compression_before_pre_context_cap() {
        let agent = agent_for_output_tests();
        let content = (1..=220)
            .flat_map(|line| {
                [
                    format!("// comment {line}"),
                    format!("let value_{line} = {line};"),
                ]
            })
            .collect::<Vec<_>>()
            .join("\n");
        let result = cersei_tools::ToolResult::success(content).with_output_profile(
            ToolOutputProfile::FileRead {
                path: "src/lib.rs".to_string(),
                anchors: None,
                start_line: Some(1),
                end_line: Some(440),
                total_lines: Some(440),
                lines_returned: Some(440),
                requested_offset: Some(0),
                requested_limit: Some(440),
            },
        );

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::OPEN,
            &serde_json::json!({ "file_path": "src/lib.rs" }),
            &result,
        );

        assert!(!capped.content.contains("// comment"));
        assert!(capped.content.contains("lines omitted"));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
    }

    #[test]
    fn cap_tool_result_runs_aggressive_compression_before_pre_context_cap() {
        let agent = agent_for_output_tests();
        let content = (1..=260)
            .map(|line| {
                format!(
                    "fn demo_{line}() {{\n    let hidden_value_{line} = {line};\n    println!(\"{{}}\", hidden_value_{line});\n}}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let result = cersei_tools::ToolResult::success(content).with_output_profile(
            ToolOutputProfile::FileRead {
                path: "src/lib.rs".to_string(),
                anchors: None,
                start_line: Some(1),
                end_line: Some(1_040),
                total_lines: Some(1_040),
                lines_returned: Some(1_040),
                requested_offset: Some(0),
                requested_limit: Some(1_040),
            },
        );

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::OPEN,
            &serde_json::json!({ "file_path": "src/lib.rs" }),
            &result,
        );

        assert!(capped.content.contains("fn demo_1"));
        assert!(!capped.content.contains("hidden_value_"));
        assert!(capped.content.contains("lines omitted"));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
    }

    #[test]
    fn cap_tool_result_keeps_numbered_crate_root_file_reads_nonempty() {
        let agent = agent_for_output_tests();
        let content = "\
1  //! # cersei-embeddings
2  //! Provider-agnostic text embeddings.
3  mod error;
4  mod provider;
5  pub use error::EmbeddingError;
6  pub use provider::EmbeddingProvider;
";
        let result = cersei_tools::ToolResult::success(content).with_output_profile(
            ToolOutputProfile::FileRead {
                path: "crates/cersei-embeddings/src/lib.rs".to_string(),
                anchors: None,
                start_line: Some(1),
                end_line: Some(8),
                total_lines: Some(8),
                lines_returned: Some(8),
                requested_offset: Some(0),
                requested_limit: Some(100),
            },
        );

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::OPEN,
            &serde_json::json!({ "file_path": "crates/cersei-embeddings/src/lib.rs" }),
            &result,
        );

        assert!(!capped.content.trim().is_empty());
        assert!(capped.content.contains("Provider-agnostic text embeddings"));
        assert!(capped.content.contains("pub use error::EmbeddingError"));
        assert!(capped.compaction.is_none());
    }

    #[test]
    fn cap_tool_result_still_caps_when_compression_leaves_output_unchanged() {
        let agent = agent_for_output_tests();
        let result = cersei_tools::ToolResult::success(numbered_lines(220));

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            "unknown_tool",
            &serde_json::json!({}),
            &result,
        );

        assert!(capped.content.contains("lines omitted"));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
    }

    #[test]
    fn retryable_error_runs_compression_and_pre_context_cap() {
        let agent = agent_for_output_tests();
        let result = cersei_tools::ToolResult::error(numbered_lines(220));

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::BASH,
            &serde_json::json!({ "command": "unknown-command" }),
            &result,
        );

        assert!(capped.content.contains("lines omitted"));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
    }

    #[test]
    fn contract_and_policy_errors_skip_compression_and_cap() {
        let agent = agent_for_output_tests();

        for retry_policy in [
            cersei_tools::ToolRetryPolicy::ContractRejected,
            cersei_tools::ToolRetryPolicy::PolicyDenied,
        ] {
            let result = cersei_tools::ToolResult::error(numbered_lines(220))
                .with_retry_policy(retry_policy);

            let capped = cap_tool_result(
                &agent,
                "tool-1",
                cersei_tools::tool_names::BASH,
                &serde_json::json!({ "command": "unknown-command" }),
                &result,
            );

            assert_eq!(capped.content, numbered_lines(220));
            assert!(capped.compaction.is_none());
        }
    }

    #[test]
    fn scroll_read_at_window_size_is_not_pre_context_compacted() {
        let scroll_window_lines = u64::try_from(FILE_SCROLL_WINDOW_LINES).unwrap_or(u64::MAX);
        let content = numbered_lines(scroll_window_lines);
        let profile = scroll_file_read_profile(91, scroll_window_lines);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::SCROLL_DOWN,
            &profile,
            &content,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compaction.is_none());
    }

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
    fn open_entire_file_at_500_lines_is_not_pre_context_compacted() {
        let content = numbered_lines(500);
        let profile = full_file_read_profile(500);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::OPEN_ENTIRE_FILE,
            &profile,
            &content,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compaction.is_none());
    }

    #[test]
    fn open_entire_file_above_500_lines_uses_structured_profile() {
        let content = numbered_lines(501);
        let profile = full_file_read_profile(501);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::OPEN_ENTIRE_FILE,
            &profile,
            &content,
        );

        assert!(
            capped
                .content
                .contains("File content was compacted before model context: src/lib.rs:1-501")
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
