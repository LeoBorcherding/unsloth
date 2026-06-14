use std::collections::HashSet;

use cersei_tools::{RetrievalKind, ToolOutputProfile, ToolResult};
use cersei_types::{ContentBlock, Message, ToolResultContent};

use crate::{
    Agent, compact,
    events::{ToolResultCompaction, ToolResultCompactionStage},
};

// These are model-context safety boundaries, not investigation or tool-use caps.
const RECENT_MESSAGES_TO_KEEP: usize = 6;
const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const MAX_SINGLE_RESULT_CHARS: usize = 20_000;
const STRUCTURED_BUDGET_ANCHORS: usize = 6;
const STRUCTURED_CAP_ANCHORS: usize = 8;
const RECENT_SOURCE_RESULT_KEEP: usize = 4;
const MIN_BUDGET_COMPACTION_CHARS: usize = 200;
const GENERIC_BUDGET_MARKER: &str = "[truncated — re-read file if needed]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetCompactionTier {
    Generic,
    Retrieval,
    SourceUnprotected,
    SourceProtected,
}

#[derive(Debug)]
pub(super) struct CompactedToolText {
    pub(super) content: String,
    pub(super) compaction: Option<ToolResultCompaction>,
}

impl CompactedToolText {
    fn unchanged(content: &str) -> Self {
        Self {
            content: content.to_string(),
            compaction: None,
        }
    }

    fn compacted(
        stage: ToolResultCompactionStage,
        tool_call_id: &str,
        tool_name: &str,
        original: &str,
        content: String,
        strategy: &'static str,
        profile_kind: &'static str,
    ) -> Self {
        Self {
            compaction: Some(
                ToolResultCompaction::new(
                    stage,
                    tool_name,
                    original.len(),
                    content.len(),
                    strategy,
                    profile_kind,
                )
                .with_tool_call_id(tool_call_id),
            ),
            content,
        }
    }
}

/// Applies the per-run tool-result context budget.
pub fn apply_tool_result_budget(
    messages: &mut [Message],
    budget_chars: usize,
) -> Vec<ToolResultCompaction> {
    let total: usize = messages
        .iter()
        .map(|message| match message {
            Message::ToolResult(tool_result) => tool_result_content_len(&tool_result.content),
            Message::User(_) | Message::Assistant(_) | Message::System(_) => 0,
        })
        .sum();

    if total <= budget_chars {
        return Vec::new();
    }

    let truncatable_end = compact::recent_messages_start(messages, RECENT_MESSAGES_TO_KEEP);
    let protected_source_results = protected_source_result_indices(messages, truncatable_end);
    let mut freed = 0usize;
    let target_free = total - budget_chars;
    let mut compactions = Vec::new();

    for tier in [
        BudgetCompactionTier::Generic,
        BudgetCompactionTier::Retrieval,
        BudgetCompactionTier::SourceUnprotected,
        BudgetCompactionTier::SourceProtected,
    ] {
        for (index, message) in messages[..truncatable_end].iter_mut().enumerate() {
            if freed >= target_free {
                break;
            }
            let Message::ToolResult(tool_result) = message else {
                continue;
            };
            let protected = protected_source_results.contains(&index);
            if let Some(compaction) = compact_tool_result_for_budget(tool_result, tier, protected) {
                freed = freed.saturating_add(compaction.saved_bytes());
                compactions.push(compaction);
            }
        }
        if freed >= target_free {
            break;
        }
    }

    compactions
}

/// Builds the model-visible text for a freshly completed tool result.
pub(super) fn cap_tool_result(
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

fn protected_source_result_indices(messages: &[Message], truncatable_end: usize) -> HashSet<usize> {
    messages[..truncatable_end]
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, message)| match message {
            Message::ToolResult(tool_result) => {
                let profile = tool_output_profile(&tool_result.details);
                is_source_bearing_profile(&profile).then_some(index)
            }
            Message::User(_) | Message::Assistant(_) | Message::System(_) => None,
        })
        .take(RECENT_SOURCE_RESULT_KEEP)
        .collect()
}

fn compact_tool_result_for_budget(
    tool_result: &mut cersei_types::ToolResultMessage,
    tier: BudgetCompactionTier,
    protected_source: bool,
) -> Option<ToolResultCompaction> {
    let size = tool_result_content_len(&tool_result.content);
    if size <= MIN_BUDGET_COMPACTION_CHARS {
        return None;
    }

    let profile = tool_output_profile(&tool_result.details);
    if !budget_tier_matches(tier, &profile, protected_source) {
        return None;
    }

    let (replacement, strategy) = budget_replacement(&profile, &tool_result.tool_name, size)?;
    let replacement_len = replacement.len();
    let profile_kind = profile.diagnostic_kind();
    log_tool_result_compaction(
        &tool_result.tool_name,
        size,
        replacement_len,
        strategy,
        profile_kind,
    );
    tool_result.content = ToolResultContent::Text(replacement);
    Some(
        ToolResultCompaction::new(
            ToolResultCompactionStage::Budget,
            &tool_result.tool_name,
            size,
            replacement_len,
            strategy,
            profile_kind,
        )
        .with_tool_call_id(&tool_result.tool_call_id),
    )
}

fn budget_replacement(
    profile: &ToolOutputProfile,
    tool_name: &str,
    original_len: usize,
) -> Option<(String, &'static str)> {
    if let Some(replacement) = profile.compact_replacement(tool_name, STRUCTURED_BUDGET_ANCHORS) {
        return (replacement.len() < original_len)
            .then_some((replacement, "structured-budget-profile"));
    }

    Some((GENERIC_BUDGET_MARKER.to_string(), "generic-marker"))
}

fn budget_tier_matches(
    tier: BudgetCompactionTier,
    profile: &ToolOutputProfile,
    protected_source: bool,
) -> bool {
    match tier {
        BudgetCompactionTier::Generic => profile.is_generic(),
        BudgetCompactionTier::Retrieval => matches!(profile, ToolOutputProfile::Retrieval(_)),
        BudgetCompactionTier::SourceUnprotected => {
            is_source_bearing_profile(profile) && !protected_source
        }
        BudgetCompactionTier::SourceProtected => is_source_bearing_profile(profile),
    }
}

fn is_source_bearing_profile(profile: &ToolOutputProfile) -> bool {
    matches!(
        profile,
        ToolOutputProfile::FileRead { .. }
            | ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
                kind: RetrievalKind::Source,
                ..
            })
    )
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } => text.len(),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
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
        match structured_cap_choice(tool_name, profile, content, false) {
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
        "{head}\n\n[... {omitted} lines omitted ({total_lines} total). Use Read with a narrower line range for omitted source ...]\n\n{tail}"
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

fn tool_output_profile(details: &serde_json::Value) -> ToolOutputProfile {
    ToolOutputProfile::from_details(details).unwrap_or_default()
}

fn log_tool_result_compaction(
    tool_name: &str,
    original_len: usize,
    compacted_len: usize,
    strategy: &'static str,
    profile_kind: &'static str,
) {
    tracing::debug!(
        target: "cersei_agent",
        tool = tool_name,
        original_len,
        compacted_len,
        strategy,
        profile_kind,
        "tool result compacted"
    );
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
fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{RetrievalAnchor, RetrievalProfile};
    use serde_json::json;

    #[test]
    fn tool_result_budget_preserves_trailing_tool_batch() {
        let mut messages = vec![Message::user("old results")];
        for i in 0..5 {
            messages.push(Message::tool_result(
                format!("old_{i}"),
                "Read",
                "old result ".repeat(150),
                false,
            ));
        }

        let tool_calls = (0..10)
            .map(|i| ContentBlock::ToolCall {
                id: format!("new_{i}"),
                name: "Read".to_string(),
                arguments: json!({ "file_path": format!("src/{i}.rs") }),
                provider_data: serde_json::Value::Null,
            })
            .collect();
        messages.push(Message::assistant_blocks(tool_calls));
        for i in 0..10 {
            messages.push(Message::tool_result(
                format!("new_{i}"),
                "Read",
                "new result ".repeat(150),
                false,
            ));
        }

        apply_tool_result_budget(&mut messages, 12_000);

        let old_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("old_"))
            .any(|result| result.content == ToolResultContent::Text(GENERIC_BUDGET_MARKER.into()));
        let new_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("new_"))
            .any(|result| result.content == ToolResultContent::Text(GENERIC_BUDGET_MARKER.into()));

        assert!(old_truncated);
        assert!(!new_truncated);
    }

    #[test]
    fn tool_result_budget_compacts_old_codebase_results_to_anchors() {
        let mut messages = vec![Message::user("old codebase results")];
        let codebase_output = format!(
            "find_code: query=\"provider\"; 30 total bm25 results; showing 10.\n{}\n{}",
            (1..=10)
                .map(|i| format!(
                    "{i}. Provider{i} [Struct] crates/provider/{i}.rs:{i}; read: crates/provider/{i}.rs:{i}; open: project.provider.Provider{i}"
                ))
                .collect::<Vec<_>>()
                .join("\n"),
            "source line\n".repeat(2_000)
        );
        let mut codebase_details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
            "arguments": {"query": "provider"},
            "total": 30,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(30),
            shown: Some(10),
            anchors: provider_anchors(10),
        })
        .write_to_details(&mut codebase_details);
        messages.push(Message::tool_result_with_details(
            "old_codebase",
            cersei_tools::tool_names::CODEBASE_FIND_CODE,
            ToolResultContent::Text(codebase_output),
            false,
            codebase_details,
        ));
        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: "crates/read.rs".to_string(),
            start_line: Some(10),
            end_line: Some(20),
            total_lines: None,
            lines_returned: None,
            requested_offset: None,
            requested_limit: None,
        }
        .write_to_details(&mut read_details);
        messages.push(Message::tool_result_with_details(
            "old_read",
            "Read",
            ToolResultContent::Text("old result ".repeat(400)),
            false,
            read_details,
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        let compactions = apply_tool_result_budget(&mut messages, 1_000);

        let codebase = find_tool_result(&messages, "old_codebase");
        let codebase_text = tool_result_content_text(&codebase.content);
        assert!(codebase_text.contains("find_code compacted"));
        assert!(codebase_text.contains("query=\"provider\""));
        assert!(codebase_text.contains("read: crates/provider/1.rs:1"));
        assert!(codebase_text.contains("open: project.provider.Provider1"));
        assert!(codebase_text.contains("Recovery: use Read"));
        assert!(!codebase_text.contains("[truncated"));

        let read = find_tool_result(&messages, "old_read");
        let read_text = tool_result_content_text(&read.content);
        assert!(read_text.contains("Read compacted: crates/read.rs:10-20"));
        assert!(read_text.contains("Recovery: use Read"));
        assert!(
            compactions
                .iter()
                .any(|compaction| compaction.tool_call_id.as_deref() == Some("old_read"))
        );
    }

    #[test]
    fn tool_result_budget_compacts_search_before_recent_source_read() {
        let mut messages = vec![Message::user("old retrieval results")];
        let mut search_details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
            "arguments": {"query": "provider"},
            "total": 20,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(20),
            shown: Some(10),
            anchors: provider_anchors(10),
        })
        .write_to_details(&mut search_details);
        messages.push(Message::tool_result_with_details(
            "old_search",
            cersei_tools::tool_names::CODEBASE_FIND_CODE,
            ToolResultContent::Text(format!(
                "find_code: query=\"provider\"\n{}",
                "search result\n".repeat(2_000)
            )),
            false,
            search_details,
        ));

        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: "crates/read.rs".to_string(),
            start_line: Some(1),
            end_line: Some(80),
            total_lines: None,
            lines_returned: None,
            requested_offset: None,
            requested_limit: None,
        }
        .write_to_details(&mut read_details);
        let original_read = "exact source line\n".repeat(200);
        messages.push(Message::tool_result_with_details(
            "recent_read",
            "Read",
            ToolResultContent::Text(original_read.clone()),
            false,
            read_details,
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 7_000);

        let search = find_tool_result(&messages, "old_search");
        let search_text = tool_result_content_text(&search.content);
        assert!(search_text.contains("find_code compacted"));
        assert!(search_text.contains("Provider6"));
        assert!(!search_text.contains("Provider7"));

        let read = find_tool_result(&messages, "recent_read");
        assert_eq!(tool_result_content_text(&read.content), original_read);
    }

    #[test]
    fn tool_result_budget_does_not_degrade_structured_summaries_on_repeat_cleanup() {
        let profile = ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(50),
            shown: Some(10),
            anchors: provider_anchors(10),
        });
        let compacted = profile
            .compact_replacement(cersei_tools::tool_names::CODEBASE_FIND_CODE, 6)
            .expect("codebase profile should compact");
        assert!(compacted.len() > 200);

        let mut details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
        });
        profile.write_to_details(&mut details);
        let mut messages = vec![
            Message::user("old codebase results"),
            Message::tool_result_with_details(
                "old_codebase",
                cersei_tools::tool_names::CODEBASE_FIND_CODE,
                ToolResultContent::Text(compacted.clone()),
                false,
                details,
            ),
            Message::tool_result("old_generic", "Bash", "generic output ".repeat(500), false),
        ];
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 1_000);
        apply_tool_result_budget(&mut messages, 1_000);

        let codebase = find_tool_result(&messages, "old_codebase");
        assert_eq!(tool_result_content_text(&codebase.content), compacted);

        let generic = find_tool_result(&messages, "old_generic");
        assert_eq!(
            generic.content,
            ToolResultContent::Text(GENERIC_BUDGET_MARKER.into())
        );
    }

    #[test]
    fn cap_tool_result_truncates_utf8_on_char_boundaries() {
        let content = "é".repeat(12_000);

        let capped = cap_profiled_text("tool-1", "Read", &ToolOutputProfile::Generic, &content);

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
    fn cap_tool_result_keeps_large_codebase_open_source_excerpt() {
        let content = format!(
            "open_symbol: Provider [Struct] crates/provider.rs:10-80\nread: crates/provider.rs:10-80\nopen: project.provider.Provider\n\n```rust\n{}\n```",
            "pub fn provider() {}\n".repeat(2_000)
        );
        let profile = ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            subject: "project.provider.Provider".to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: vec![RetrievalAnchor {
                label: Some("Provider [Struct] crates/provider.rs:10-80".to_string()),
                read_path: Some("crates/provider.rs".to_string()),
                start_line: Some(10),
                end_line: Some(80),
                open_handle: Some("project.provider.Provider".to_string()),
            }],
        });

        let capped = cap_profiled_text(
            "tool-open",
            cersei_tools::tool_names::CODEBASE_OPEN_SYMBOL,
            &profile,
            &content,
        );

        assert!(
            capped
                .content
                .contains("open_symbol: Provider [Struct] crates/provider.rs:10-80")
        );
        assert!(capped.content.contains("read: crates/provider.rs:10-80"));
        assert!(capped.content.contains("open: project.provider.Provider"));
        assert!(capped.content.contains("lines omitted"));
        assert!(
            capped
                .content
                .contains("Use Read with a narrower line range")
        );
        assert!(capped.content.contains("pub fn provider"));
        assert!(!capped.content.contains("open_symbol compacted"));
        assert_eq!(
            capped.compaction.as_ref().map(|event| event.stage),
            Some(ToolResultCompactionStage::PreContextCap)
        );
    }

    fn provider_anchors(count: u64) -> Vec<RetrievalAnchor> {
        (1..=count)
            .map(|i| RetrievalAnchor {
                label: Some(format!("Provider{i} [Struct] crates/provider/{i}.rs:{i}")),
                read_path: Some(format!("crates/provider/{i}.rs")),
                start_line: Some(i),
                end_line: None,
                open_handle: Some(format!("project.provider.Provider{i}")),
            })
            .collect()
    }

    fn find_tool_result<'a>(
        messages: &'a [Message],
        tool_call_id: &str,
    ) -> &'a cersei_types::ToolResultMessage {
        messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == tool_call_id)
            .expect("tool result should exist")
    }
}
