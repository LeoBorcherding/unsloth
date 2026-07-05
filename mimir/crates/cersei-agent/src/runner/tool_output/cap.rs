use cersei_tools::{ToolOutputProfile, ToolResult, ToolRetryPolicy};

use super::{CompactedToolText, log_tool_result_compaction};
use crate::{
    Agent,
    events::ToolResultCompactionStage,
};

const MAX_SINGLE_RESULT_CHARS: usize = 20_000;
const STRUCTURED_CAP_ANCHORS: usize = 8;

/// Builds the model-visible text for a freshly completed tool result.
pub(in crate::runner) fn cap_tool_result(
    agent: &Agent,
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

    let mut output = CompactedToolText::unchanged(&result.content);

    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let context_window = agent.provider.context_window(model);
    let capped = cap_profiled_text(
        tool_call_id,
        tool_name,
        &result.output_profile,
        &output.content,
        context_window,
    );
    output.extend(capped);
    output
}

fn cap_profiled_text(
    tool_call_id: &str,
    tool_name: &str,
    profile: &ToolOutputProfile,
    content: &str,
    _context_window: u64,
) -> CompactedToolText {
    if matches!(profile, ToolOutputProfile::FileRead(_)) {
        return CompactedToolText::unchanged(content);
    }

    if content.len() > MAX_SINGLE_RESULT_CHARS {
        match structured_cap_choice(tool_name, profile, content) {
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

enum StructuredCapChoice {
    Compact(String),
    Preserve,
    Fallback,
}

fn structured_cap_choice(
    tool_name: &str,
    profile: &ToolOutputProfile,
    content: &str,
) -> StructuredCapChoice {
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
        ToolResultCompactionStage::OutputCap,
        tool_call_id,
        tool_name,
        original,
        content,
        strategy,
        profile_kind,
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
    use cersei_tools::{FileReadEntry, FileReadProfile, ToolOutputProfile};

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

    fn agent() -> Agent {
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
        file_read_profile(1, line_count, line_count, None, None)
    }

    fn ranged_file_read_profile(start_line: u64, line_count: u64) -> ToolOutputProfile {
        let end_line = start_line + line_count - 1;
        file_read_profile(
            start_line,
            end_line,
            1_000,
            Some(start_line),
            Some(end_line),
        )
    }

    fn file_read_profile(
        start_line: u64,
        end_line: u64,
        total_lines: u64,
        requested_start_line: Option<u64>,
        requested_end_line: Option<u64>,
    ) -> ToolOutputProfile {
        ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: "src/lib.rs".to_string(),
                include_anchors: false,
                file_hash: "file-hash".to_string(),
                start_line: Some(start_line),
                end_line: Some(end_line),
                total_lines,
                lines_returned: end_line - start_line + 1,
                requested_start_line,
                requested_end_line,
                content_fingerprint: "file-fingerprint".to_string(),
            }],
            content_fingerprint: "result-fingerprint".to_string(),
        })
    }

    #[test]
    fn cap_tool_result_preserves_read_source_for_context_manager() {
        let agent = agent();
        let content = (1..=220)
            .flat_map(|line| {
                [
                    format!("// comment {line}"),
                    format!("let value_{line} = {line};"),
                ]
            })
            .collect::<Vec<_>>()
            .join("\n");
        let result = cersei_tools::ToolResult::success(content)
            .with_output_profile(ranged_file_read_profile(1, 440));

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &serde_json::json!({ "paths": ["src/lib.rs"] }),
            &result,
        );

        assert!(capped.content.contains("// comment 1"));
        assert!(capped.content.contains("let value_1 = 1;"));
        assert!(!capped.content.contains("lines omitted"));
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn cap_tool_result_preserves_read_bodies_for_context_manager() {
        let agent = agent();
        let content = (1..=260)
            .map(|line| {
                format!(
                    "fn demo_{line}() {{\n    let hidden_value_{line} = {line};\n    println!(\"{{}}\", hidden_value_{line});\n}}"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let result = cersei_tools::ToolResult::success(content)
            .with_output_profile(ranged_file_read_profile(1, 1_040));

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &serde_json::json!({ "paths": ["src/lib.rs"] }),
            &result,
        );

        assert!(capped.content.contains("fn demo_1"));
        assert!(capped.content.contains("hidden_value_"));
        assert!(!capped.content.contains("lines omitted"));
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn cap_tool_result_keeps_numbered_crate_root_file_reads_nonempty() {
        let agent = agent();
        let content = "\
1  //! # cersei-embeddings
2  //! Provider-agnostic text embeddings.
3  mod error;
4  mod provider;
5  pub use error::EmbeddingError;
6  pub use provider::EmbeddingProvider;
";
        let result = cersei_tools::ToolResult::success(content).with_output_profile(
            ToolOutputProfile::FileRead(FileReadProfile {
                files: vec![FileReadEntry {
                    path: "crates/cersei-embeddings/src/lib.rs".to_string(),
                    include_anchors: false,
                    file_hash: "file-hash".to_string(),
                    start_line: Some(1),
                    end_line: Some(8),
                    total_lines: 8,
                    lines_returned: 8,
                    requested_start_line: Some(1),
                    requested_end_line: Some(100),
                    content_fingerprint: "file-fingerprint".to_string(),
                }],
                content_fingerprint: "result-fingerprint".to_string(),
            }),
        );

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &serde_json::json!({ "paths": ["crates/cersei-embeddings/src/lib.rs"] }),
            &result,
        );

        assert!(!capped.content.trim().is_empty());
        assert!(capped.content.contains("Provider-agnostic text embeddings"));
        assert!(capped.content.contains("pub use error::EmbeddingError"));
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn cap_tool_result_still_char_caps_when_compression_leaves_output_unchanged() {
        let agent = agent();
        let result = cersei_tools::ToolResult::success(numbered_lines(3_000));

        let capped = cap_tool_result(
            &agent,
            "tool-1",
            "unknown_tool",
            &serde_json::json!({}),
            &result,
        );

        assert!(capped.content.len() < numbered_lines(3_000).len());
        assert_eq!(
            capped.compactions.last().map(|event| event.stage),
            Some(ToolResultCompactionStage::OutputCap)
        );
    }

    #[test]
    fn contract_and_policy_errors_skip_compression_and_cap() {
        let agent = agent();

        for retry_policy in [
            cersei_tools::ToolRetryPolicy::ContractRejected,
            cersei_tools::ToolRetryPolicy::PolicyDenied,
        ] {
            let result = cersei_tools::ToolResult::error(numbered_lines(220))
                .with_retry_policy(retry_policy);

            let capped = cap_tool_result(
                &agent,
                "tool-1",
                cersei_tools::tool_names::SHELL,
                &serde_json::json!({ "command": "unknown-command" }),
                &result,
            );

            assert_eq!(capped.content, numbered_lines(220));
            assert!(capped.compactions.is_empty());
        }
    }

    #[test]
    fn read_file_is_not_pre_context_compacted_by_line_count() {
        let content = numbered_lines(3_000);
        let profile = ranged_file_read_profile(91, 3_000);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &profile,
            &content,
            4_096,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn cap_tool_result_truncates_utf8_on_char_boundaries() {
        let content = "é".repeat(12_000);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &ToolOutputProfile::Generic,
            &content,
            4_096,
        );

        assert!(capped.content.contains("chars omitted"));
        assert!(capped.content.is_char_boundary(capped.content.len()));
        assert_eq!(
            capped.compactions.last().map(|event| event.stage),
            Some(ToolResultCompactionStage::OutputCap)
        );
        assert_eq!(
            capped
                .compactions
                .last()
                .and_then(|event| event.tool_call_id.as_deref()),
            Some("tool-1")
        );
    }

    #[test]
    fn full_read_file_at_500_lines_is_not_pre_context_compacted() {
        let content = numbered_lines(500);
        let profile = full_file_read_profile(500);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &profile,
            &content,
            4_096,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn full_read_file_above_500_lines_is_not_output_capped() {
        let content = numbered_lines(501);
        let profile = full_file_read_profile(501);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &profile,
            &content,
            4_096,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn oversized_source_read_is_left_for_context_manager_visibility() {
        let content = numbered_lines(8_000);
        let profile = full_file_read_profile(8_000);

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::READ_FILE,
            &profile,
            &content,
            4_096,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compactions.is_empty());
    }

    #[test]
    fn generic_output_under_char_cap_is_not_capped_by_line_count() {
        let content = (1..=300)
            .map(|line| format!("line {line}"))
            .collect::<Vec<_>>()
            .join("\n");

        let capped = cap_profiled_text(
            "tool-1",
            cersei_tools::tool_names::SHELL,
            &ToolOutputProfile::Generic,
            &content,
            4_096,
        );

        assert_eq!(capped.content, content);
        assert!(capped.compactions.is_empty());
    }
}
