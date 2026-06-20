use std::collections::HashSet;

use cersei_tools::{RetrievalAnchor, RetrievalKind, ToolOutputProfile};
use cersei_types::{ContentBlock, Message, ToolResultContent};

use crate::{
    compact,
    events::{ToolResultCompaction, ToolResultCompactionStage},
};

use super::{is_source_bearing_profile, log_tool_result_compaction, tool_output_profile};

// These are model-context safety boundaries, not investigation or tool-use caps.
const RECENT_MESSAGES_TO_KEEP: usize = 6;
const STRUCTURED_BUDGET_ANCHORS: usize = 4;
const RECENT_SOURCE_RESULT_KEEP: usize = 4;
const MIN_BUDGET_COMPACTION_CHARS: usize = 200;
const GENERIC_BUDGET_MARKER: &str = "[truncated — re-read file if needed]";
// Compact older same-file source reads when a newer range covers nearly all lines.
const SOURCE_DEDUPE_OVERLAP_PERCENT: u64 = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetCompactionTier {
    Generic,
    Retrieval,
    SourceUnprotected,
    SourceProtected,
}

/// Applies the per-run tool-result context budget.
pub fn apply_tool_result_budget(
    messages: &mut [Message],
    budget_chars: usize,
) -> Vec<ToolResultCompaction> {
    let mut compactions = dedupe_source_results(messages);
    let total: usize = messages
        .iter()
        .map(|message| match message {
            Message::ToolResult(tool_result) => tool_result_content_len(&tool_result.content),
            Message::User(_) | Message::Assistant(_) | Message::System(_) => 0,
        })
        .sum();

    if total <= budget_chars {
        return compactions;
    }

    let truncatable_end = compact::recent_messages_start(messages, RECENT_MESSAGES_TO_KEEP);
    let protected_source_results = protected_source_result_indices(messages, truncatable_end);
    let mut freed = 0usize;
    let target_free = total - budget_chars;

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceRange {
    path: String,
    bounds: SourceBounds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceBounds {
    FullFile,
    Lines { start: u64, end: u64 },
}

impl SourceRange {
    fn new(
        path: impl Into<String>,
        start_line: Option<u64>,
        end_line: Option<u64>,
    ) -> Option<Self> {
        let path = path.into();
        if path.trim().is_empty() {
            return None;
        }
        Some(Self {
            path,
            bounds: source_bounds(start_line, end_line),
        })
    }

    fn covers(&self, older: &Self) -> bool {
        self.path == older.path
            && match (self.bounds, older.bounds) {
                (SourceBounds::FullFile, _) => true,
                (SourceBounds::Lines { .. }, SourceBounds::FullFile) => false,
                (
                    SourceBounds::Lines { start, end },
                    SourceBounds::Lines {
                        start: older_start,
                        end: older_end,
                    },
                ) => start <= older_start && end >= older_end,
            }
    }

    fn dedupes(&self, older: &Self) -> bool {
        self.covers(older) || self.overlaps_most_of(older)
    }

    fn overlaps_most_of(&self, older: &Self) -> bool {
        if self.path != older.path {
            return false;
        }

        let (
            SourceBounds::Lines { start, end },
            SourceBounds::Lines {
                start: older_start,
                end: older_end,
            },
        ) = (self.bounds, older.bounds)
        else {
            return false;
        };

        let overlap = line_overlap(start, end, older_start, older_end);
        let older_len = older_end.saturating_sub(older_start).saturating_add(1);
        overlap > 0
            && overlap.saturating_mul(100)
                >= older_len.saturating_mul(SOURCE_DEDUPE_OVERLAP_PERCENT)
    }

    fn read_hint(&self) -> String {
        match self.bounds {
            SourceBounds::FullFile => self.path.clone(),
            SourceBounds::Lines { start, end } if start != end => {
                format!("{}:{start}-{end}", self.path)
            }
            SourceBounds::Lines { start, .. } => format!("{}:{start}", self.path),
        }
    }
}

fn line_overlap(start: u64, end: u64, other_start: u64, other_end: u64) -> u64 {
    let overlap_start = start.max(other_start);
    let overlap_end = end.min(other_end);
    if overlap_start > overlap_end {
        return 0;
    }
    overlap_end.saturating_sub(overlap_start).saturating_add(1)
}

fn source_bounds(start_line: Option<u64>, end_line: Option<u64>) -> SourceBounds {
    match (
        start_line.filter(|line| *line > 0),
        end_line.filter(|line| *line > 0),
    ) {
        (Some(start), Some(end)) => SourceBounds::Lines {
            start: start.min(end),
            end: start.max(end),
        },
        (Some(line), None) | (None, Some(line)) => SourceBounds::Lines {
            start: line,
            end: line,
        },
        (None, None) => SourceBounds::FullFile,
    }
}

fn dedupe_source_results(messages: &mut [Message]) -> Vec<ToolResultCompaction> {
    let mut later_sources: Vec<SourceRange> = Vec::new();
    let mut compactions = Vec::new();

    for message in messages.iter_mut().rev() {
        let Message::ToolResult(tool_result) = message else {
            continue;
        };
        let profile = tool_output_profile(&tool_result.details);
        let Some(source) = source_range_from_result(&profile, &tool_result.details) else {
            continue;
        };

        if later_sources.iter().any(|later| later.dedupes(&source)) {
            if let Some(compaction) = compact_source_dedupe(tool_result, &profile, &source) {
                compactions.push(compaction);
            }
        } else {
            later_sources.push(source);
        }
    }

    compactions.reverse();
    compactions
}

fn source_range_from_result(
    profile: &ToolOutputProfile,
    details: &serde_json::Value,
) -> Option<SourceRange> {
    match profile {
        ToolOutputProfile::FileRead {
            path,
            start_line,
            end_line,
            ..
        } => SourceRange::new(path.clone(), *start_line, *end_line),
        ToolOutputProfile::Retrieval(profile) if profile.kind == RetrievalKind::Source => profile
            .anchors
            .iter()
            .find_map(source_range_from_anchor)
            .or_else(|| source_range_from_open_details(details)),
        ToolOutputProfile::Generic
        | ToolOutputProfile::FileChange(_)
        | ToolOutputProfile::Retrieval(_) => None,
    }
}

fn source_range_from_anchor(anchor: &RetrievalAnchor) -> Option<SourceRange> {
    SourceRange::new(
        anchor.read_path.as_deref()?,
        anchor.start_line,
        anchor.end_line,
    )
}

fn source_range_from_open_details(details: &serde_json::Value) -> Option<SourceRange> {
    if details.get("format").and_then(serde_json::Value::as_str) != Some("codebase_open") {
        return None;
    }
    SourceRange::new(
        details
            .get("file_path")
            .and_then(serde_json::Value::as_str)?,
        details
            .get("start_line")
            .and_then(serde_json::Value::as_u64),
        details.get("end_line").and_then(serde_json::Value::as_u64),
    )
}

fn compact_source_dedupe(
    tool_result: &mut cersei_types::ToolResultMessage,
    profile: &ToolOutputProfile,
    source: &SourceRange,
) -> Option<ToolResultCompaction> {
    let size = tool_result_content_len(&tool_result.content);
    let replacement = source_dedupe_replacement(source);
    let replacement_len = replacement.len();
    if replacement_len >= size {
        return None;
    }

    let profile_kind = profile.diagnostic_kind();
    log_tool_result_compaction(
        &tool_result.tool_name,
        size,
        replacement_len,
        "source-dedupe",
        profile_kind,
    );
    tool_result.content = ToolResultContent::Text(replacement);
    Some(
        ToolResultCompaction::new(
            ToolResultCompactionStage::Budget,
            &tool_result.tool_name,
            size,
            replacement_len,
            "source-dedupe",
            profile_kind,
        )
        .with_tool_call_id(&tool_result.tool_call_id),
    )
}

fn source_dedupe_replacement(source: &SourceRange) -> String {
    format!(
        "source result deduped: {}.\nCovered by a later source result in this conversation.\nRecovery: use the later source result, re-open the symbol, or read this exact path/range if needed.",
        source.read_hint()
    )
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
        BudgetCompactionTier::Retrieval => {
            matches!(profile, ToolOutputProfile::Retrieval(_))
                && !is_source_bearing_profile(profile)
        }
        BudgetCompactionTier::SourceUnprotected => {
            is_source_bearing_profile(profile) && !protected_source
        }
        BudgetCompactionTier::SourceProtected => is_source_bearing_profile(profile),
    }
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => text.len(),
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

#[cfg(test)]
fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => {
                    Some(text.as_str())
                }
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
    use cersei_tools::{RetrievalAnchor, RetrievalKind, RetrievalProfile, ToolOutputProfile};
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
    fn source_dedupe_compacts_older_exact_ranges_under_budget() {
        let mut messages = vec![
            Message::user("duplicate source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("old source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 10, 20),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("later source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 10, 20),
            ),
        ];

        let compactions = apply_tool_result_budget(&mut messages, 100_000);

        let old_read = find_tool_result(&messages, "old_read");
        let old_text = tool_result_content_text(&old_read.content);
        assert!(old_text.contains("source result deduped: crates/read.rs:10-20"));
        assert!(old_text.contains("Covered by a later source result"));

        let later_read = find_tool_result(&messages, "later_read");
        assert!(tool_result_content_text(&later_read.content).contains("later source line"));
        assert!(compactions.iter().any(|compaction| {
            compaction.tool_call_id.as_deref() == Some("old_read")
                && compaction.strategy == "source-dedupe"
                && compaction.profile_kind == "file_read"
        }));
    }

    #[test]
    fn source_dedupe_compacts_older_graph_source_covered_by_later_read() {
        let mut messages = vec![
            Message::user("covered source reads"),
            Message::tool_result_with_details(
                "old_graph_source",
                cersei_tools::tool_names::GRAPH_OPEN_SYMBOL,
                ToolResultContent::Text("verified source line\n".repeat(200)),
                false,
                graph_source_details("crates/read.rs", 10, 20),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("wider source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 1, 80),
            ),
        ];

        let compactions = apply_tool_result_budget(&mut messages, 100_000);

        let source = find_tool_result(&messages, "old_graph_source");
        let source_text = tool_result_content_text(&source.content);
        assert!(source_text.contains("source result deduped: crates/read.rs:10-20"));
        assert!(compactions.iter().any(|compaction| {
            compaction.tool_call_id.as_deref() == Some("old_graph_source")
                && compaction.strategy == "source-dedupe"
                && compaction.profile_kind == "retrieval"
        }));
    }

    #[test]
    fn source_dedupe_compacts_older_mostly_overlapping_ranges_under_budget() {
        let mut messages = vec![
            Message::user("overlapping source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("old overlapping source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 10, 20),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("new overlapping source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 12, 20),
            ),
        ];

        let compactions = apply_tool_result_budget(&mut messages, 100_000);

        let old_read = find_tool_result(&messages, "old_read");
        assert!(
            tool_result_content_text(&old_read.content)
                .contains("source result deduped: crates/read.rs:10-20")
        );
        let later_read = find_tool_result(&messages, "later_read");
        assert!(tool_result_content_text(&later_read.content).contains("new overlapping source"));
        assert!(
            compactions
                .iter()
                .any(|compaction| compaction.tool_call_id.as_deref() == Some("old_read"))
        );
    }

    #[test]
    fn source_dedupe_keeps_older_ranges_when_later_overlap_is_small() {
        let original_old = "old distinct source line\n".repeat(200);
        let mut messages = vec![
            Message::user("distinct source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text(original_old.clone()),
                false,
                file_read_details("crates/read.rs", 10, 20),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ,
                ToolResultContent::Text("new narrow source line\n".repeat(200)),
                false,
                file_read_details("crates/read.rs", 18, 22),
            ),
        ];

        let compactions = apply_tool_result_budget(&mut messages, 100_000);

        let old_read = find_tool_result(&messages, "old_read");
        assert_eq!(tool_result_content_text(&old_read.content), original_old);
        assert!(
            compactions
                .iter()
                .all(|compaction| compaction.tool_call_id.as_deref() != Some("old_read"))
        );
    }

    #[test]
    fn tool_result_budget_compacts_old_graph_results_to_anchors() {
        let mut messages = vec![Message::user("old graph results")];
        let graph_output = format!(
            "find_code: query=\"provider\"; 30 total bm25 results; showing 10.\n{}\n{}",
            (1..=10)
                .map(|i| format!(
                    "{i}. Provider{i} [Struct] crates/provider/{i}.rs:{i}; read: crates/provider/{i}.rs:{i}; open: project.provider.Provider{i}"
                ))
                .collect::<Vec<_>>()
                .join("\n"),
            "source line\n".repeat(2_000)
        );
        let mut graph_details = json!({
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
        .write_to_details(&mut graph_details);
        messages.push(Message::tool_result_with_details(
            "old_graph",
            cersei_tools::tool_names::GRAPH_FIND_CODE,
            ToolResultContent::Text(graph_output),
            false,
            graph_details,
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

        let graph = find_tool_result(&messages, "old_graph");
        let graph_text = tool_result_content_text(&graph.content);
        assert!(graph_text.contains("find_code compacted"));
        assert!(graph_text.contains("query=\"provider\""));
        assert!(graph_text.contains("read: crates/provider/1.rs:1"));
        assert!(graph_text.contains("open: project.provider.Provider1"));
        assert!(graph_text.contains("Recovery: use an `open:` handle"));
        assert!(!graph_text.contains("[truncated"));

        let read = find_tool_result(&messages, "old_read");
        let read_text = tool_result_content_text(&read.content);
        assert!(read_text.contains("File content compacted: crates/read.rs:10-20"));
        assert!(read_text.contains("Recovery: request this file path/range"));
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
            cersei_tools::tool_names::GRAPH_FIND_CODE,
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
        assert!(search_text.contains("Provider4"));
        assert!(!search_text.contains("Provider5"));

        let read = find_tool_result(&messages, "recent_read");
        assert_eq!(tool_result_content_text(&read.content), original_read);
    }

    #[test]
    fn tool_result_budget_compacts_search_before_source_retrieval() {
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
            cersei_tools::tool_names::GRAPH_FIND_CODE,
            ToolResultContent::Text(format!(
                "find_code: query=\"provider\"\n{}",
                "search result\n".repeat(2_000)
            )),
            false,
            search_details,
        ));

        let mut source_details = serde_json::Value::Null;
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            subject: "project.Provider".to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: Vec::new(),
        })
        .write_to_details(&mut source_details);
        let original_source = "verified source line\n".repeat(100);
        messages.push(Message::tool_result_with_details(
            "old_source",
            cersei_tools::tool_names::GRAPH_OPEN_SYMBOL,
            ToolResultContent::Text(original_source.clone()),
            false,
            source_details,
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 7_000);

        let search = find_tool_result(&messages, "old_search");
        assert!(
            tool_result_content_text(&search.content)
                .contains("find_code compacted: query=\"provider\"")
        );

        let source = find_tool_result(&messages, "old_source");
        assert_eq!(tool_result_content_text(&source.content), original_source);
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
            .compact_replacement(
                cersei_tools::tool_names::GRAPH_FIND_CODE,
                STRUCTURED_BUDGET_ANCHORS,
            )
            .expect("graph profile should compact");
        assert!(compacted.len() > 200);

        let mut details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
        });
        profile.write_to_details(&mut details);
        let mut messages = vec![
            Message::user("old graph results"),
            Message::tool_result_with_details(
                "old_graph",
                cersei_tools::tool_names::GRAPH_FIND_CODE,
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

        let graph = find_tool_result(&messages, "old_graph");
        assert_eq!(tool_result_content_text(&graph.content), compacted);

        let generic = find_tool_result(&messages, "old_generic");
        assert_eq!(
            generic.content,
            ToolResultContent::Text(GENERIC_BUDGET_MARKER.into())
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

    fn file_read_details(path: &str, start_line: u64, end_line: u64) -> serde_json::Value {
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: path.to_string(),
            start_line: Some(start_line),
            end_line: Some(end_line),
            total_lines: None,
            lines_returned: Some(end_line - start_line + 1),
            requested_offset: Some(start_line - 1),
            requested_limit: Some(end_line - start_line + 1),
        }
        .write_to_details(&mut details);
        details
    }

    fn graph_source_details(path: &str, start_line: u64, end_line: u64) -> serde_json::Value {
        let mut details = json!({
            "format": "codebase_open",
            "file_path": path,
            "start_line": start_line,
            "end_line": end_line,
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            subject: "project.Source".to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: vec![RetrievalAnchor {
                label: Some(format!("Source [Function] {path}:{start_line}-{end_line}")),
                read_path: Some(path.to_string()),
                start_line: Some(start_line),
                end_line: Some(end_line),
                open_handle: Some("project.Source".to_string()),
            }],
        })
        .write_to_details(&mut details);
        details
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
