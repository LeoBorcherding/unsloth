use std::collections::{HashMap, HashSet};

use cersei_tools::ToolOutputProfile;
use cersei_types::{ContentBlock, Message, ToolResultContent};
use sha2::{Digest, Sha256};

use crate::events::{ToolResultCompaction, ToolResultCompactionStage};

use super::{is_source_bearing_profile, log_tool_result_compaction, tool_output_profile};

// These are model-context safety boundaries, not investigation or tool-use caps.
const RECENT_MESSAGES_TO_KEEP: usize = 6;
const STRUCTURED_BUDGET_ANCHORS: usize = 4;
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

/// Applies the per-run tool-result context budget.
pub fn apply_tool_result_budget(
    messages: &mut [Message],
    budget_chars: usize,
) -> Vec<ToolResultCompaction> {
    apply_tool_result_budget_with_recent_messages(messages, budget_chars, RECENT_MESSAGES_TO_KEEP)
}

/// Applies the per-request tool-result context budget.
///
/// This protects the latest tool batch but may compact older tool results from
/// the same user turn once the model has already consumed them.
pub fn apply_request_tool_result_budget(
    messages: &mut [Message],
    budget_chars: usize,
) -> Vec<ToolResultCompaction> {
    apply_tool_result_budget_with_recent_messages(messages, budget_chars, 0)
}

fn apply_tool_result_budget_with_recent_messages(
    messages: &mut [Message],
    budget_chars: usize,
    recent_messages_to_keep: usize,
) -> Vec<ToolResultCompaction> {
    let mut read_collapse = collapse_duplicate_read_results(messages);
    let mut compactions = std::mem::take(&mut read_collapse.compactions);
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

    let truncatable_end = recent_message_start(messages, recent_messages_to_keep);
    let duplicate_targets =
        protected_duplicate_target_indices(messages, truncatable_end, &read_collapse);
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
            if duplicate_targets.contains(&index) {
                continue;
            }
            let protected = protected_source_results.contains(&index);
            if let Some(compaction) =
                compact_tool_result_for_budget(&mut *tool_result, tier, protected)
            {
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

fn recent_message_start(messages: &[Message], keep_n: usize) -> usize {
    let count_start = messages.len().saturating_sub(keep_n);
    trailing_tool_round_start(messages)
        .map_or(count_start, |round_start| count_start.min(round_start))
}

fn trailing_tool_round_start(messages: &[Message]) -> Option<usize> {
    let mut first_trailing_result = messages.len();
    while first_trailing_result > 0 {
        if matches!(
            messages.get(first_trailing_result - 1),
            Some(Message::ToolResult(_))
        ) {
            first_trailing_result -= 1;
        } else {
            break;
        }
    }

    if first_trailing_result == messages.len() {
        return None;
    }

    first_trailing_result
        .checked_sub(1)
        .filter(|idx| messages[*idx].role() == cersei_types::Role::Assistant)
        .filter(|idx| messages[*idx].has_tool_call())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReadDuplicateKey {
    paths: Vec<String>,
    requested_start_line: Option<u64>,
    requested_end_line: Option<u64>,
    include_anchors: bool,
    content_fingerprint: String,
}

impl ReadDuplicateKey {
    fn read_hint(&self) -> String {
        let range = match (self.requested_start_line, self.requested_end_line) {
            (Some(start), Some(end)) if start != end => format!(":{start}-{end}"),
            (Some(line), Some(_) | None) => format!(":{line}"),
            (None, Some(line)) => format!(":1-{line}"),
            (None, None) => String::new(),
        };
        self.paths
            .iter()
            .map(|path| format!("{path}{range}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

struct ReadCollapseOutcome {
    compactions: Vec<ToolResultCompaction>,
    protected_tool_call_ids: HashSet<String>,
}

fn collapse_duplicate_read_results(messages: &mut [Message]) -> ReadCollapseOutcome {
    let mut later_reads: HashMap<ReadDuplicateKey, String> = HashMap::new();
    let mut compactions = Vec::new();
    let mut protected_tool_call_ids = HashSet::new();

    for message in messages.iter_mut().rev() {
        let Message::ToolResult(tool_result) = message else {
            continue;
        };
        let Some(key) = visible_read_duplicate_key(tool_result) else {
            continue;
        };

        if let Some(later_tool_call_id) = later_reads.get(&key) {
            if let Some(compaction) = compact_read_duplicate(tool_result, &key, later_tool_call_id)
            {
                protected_tool_call_ids.insert(later_tool_call_id.clone());
                compactions.push(compaction);
            }
        } else {
            later_reads.insert(key, tool_result.tool_call_id.clone());
        }
    }

    compactions.reverse();
    ReadCollapseOutcome {
        compactions,
        protected_tool_call_ids,
    }
}

fn visible_read_duplicate_key(
    tool_result: &cersei_types::ToolResultMessage,
) -> Option<ReadDuplicateKey> {
    if tool_result.is_error
        || !tool_result
            .tool_name
            .eq_ignore_ascii_case(cersei_tools::tool_names::READ_FILE)
    {
        return None;
    }

    let profile = tool_output_profile(&tool_result.details);
    let ToolOutputProfile::FileRead(profile) = profile else {
        return None;
    };
    let first = profile.files.first()?;
    if profile.files.iter().any(|file| {
        file.requested_start_line != first.requested_start_line
            || file.requested_end_line != first.requested_end_line
            || file.include_anchors != first.include_anchors
    }) {
        return None;
    }

    let visible_text = visible_source_read_text(&tool_result.content)?;
    let visible_fingerprint = sha256_hex(visible_text.as_bytes());

    let mut paths = profile
        .files
        .iter()
        .map(|file| file.path.clone())
        .collect::<Vec<_>>();
    paths.sort();
    paths.dedup();
    Some(ReadDuplicateKey {
        paths,
        requested_start_line: first.requested_start_line,
        requested_end_line: first.requested_end_line,
        include_anchors: first.include_anchors,
        content_fingerprint: visible_fingerprint,
    })
}

fn visible_source_read_text(content: &ToolResultContent) -> Option<String> {
    let text = tool_result_content_text(content);
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("read_file result collapsed:")
        || trimmed.starts_with("File content was compacted before model context:")
        || trimmed.starts_with("Anchored file content was compacted before model context:")
        || trimmed == GENERIC_BUDGET_MARKER
        || trimmed.contains("[... ")
        || trimmed.contains(" lines omitted")
        || trimmed.contains(" more lines (total:")
    {
        return None;
    }
    Some(text)
}

fn compact_read_duplicate(
    tool_result: &mut cersei_types::ToolResultMessage,
    key: &ReadDuplicateKey,
    later_tool_call_id: &str,
) -> Option<ToolResultCompaction> {
    let size = tool_result_content_len(&tool_result.content);
    let replacement = duplicate_read_replacement(key, later_tool_call_id);
    let replacement_len = replacement.len();
    if replacement_len >= size {
        return None;
    }

    let profile = tool_output_profile(&tool_result.details);
    let profile_kind = profile.diagnostic_kind();
    log_tool_result_compaction(
        &tool_result.tool_name,
        size,
        replacement_len,
        "read-file-duplicate",
        profile_kind,
    );
    tool_result.content = ToolResultContent::Text(replacement);
    Some(
        ToolResultCompaction::new(
            ToolResultCompactionStage::Budget,
            &tool_result.tool_name,
            size,
            replacement_len,
            "read-file-duplicate",
            profile_kind,
        )
        .with_tool_call_id(&tool_result.tool_call_id),
    )
}

fn duplicate_read_replacement(key: &ReadDuplicateKey, later_tool_call_id: &str) -> String {
    format!(
        "read_file result collapsed: unchanged duplicate of later visible read_file result.\nduplicate_of_tool_call_id: {later_tool_call_id}\nread: {}\nRecovery: use the later visible read_file result, or rerun read_file with a narrower range if needed.",
        key.read_hint()
    )
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn protected_duplicate_target_indices(
    messages: &[Message],
    truncatable_end: usize,
    read_collapse: &ReadCollapseOutcome,
) -> HashSet<usize> {
    messages[..truncatable_end]
        .iter()
        .enumerate()
        .filter_map(|(index, message)| match message {
            Message::ToolResult(tool_result)
                if read_collapse
                    .protected_tool_call_ids
                    .contains(&tool_result.tool_call_id) =>
            {
                Some(index)
            }
            Message::ToolResult(_)
            | Message::User(_)
            | Message::Assistant(_)
            | Message::System(_) => None,
        })
        .collect()
}

fn protected_source_result_indices(messages: &[Message], truncatable_end: usize) -> HashSet<usize> {
    messages[..truncatable_end]
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, message)| match message {
            Message::ToolResult(tool_result) => visible_read_duplicate_key(tool_result)
                .is_some()
                .then_some(index),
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
    if is_collapsed_read_duplicate_content(&tool_result.content) {
        return None;
    }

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

fn is_collapsed_read_duplicate_content(content: &ToolResultContent) -> bool {
    tool_result_content_text(content)
        .trim_start()
        .starts_with("read_file result collapsed:")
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
    use cersei_tools::{
        FileReadEntry, FileReadProfile, RetrievalAnchor, RetrievalProfile, ToolOutputProfile,
    };
    use serde_json::json;

    #[test]
    fn tool_result_budget_preserves_trailing_tool_batch() {
        let mut messages = vec![Message::user("old results")];
        for i in 0..5 {
            messages.push(Message::tool_result(
                format!("old_{i}"),
                cersei_tools::tool_names::READ_FILE,
                "old result ".repeat(150),
                false,
            ));
        }

        let tool_calls = (0..10)
            .map(|i| ContentBlock::ToolCall {
                id: format!("new_{i}"),
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                arguments: json!({ "paths": [format!("src/{i}.rs")] }),
                provider_data: serde_json::Value::Null,
            })
            .collect();
        messages.push(Message::assistant_blocks(tool_calls));
        for i in 0..10 {
            messages.push(Message::tool_result(
                format!("new_{i}"),
                cersei_tools::tool_names::READ_FILE,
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
    fn request_tool_result_budget_compacts_active_turn_prefix() {
        let mut messages = vec![Message::user("inspect auto_dream.rs")];
        messages.push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "old_read".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: json!({ "paths": ["src/auto_dream.rs"], "start_line": 1 }),
            provider_data: serde_json::Value::Null,
        }]));
        messages.push(Message::tool_result(
            "old_read",
            cersei_tools::tool_names::READ_FILE,
            "old source lines ".repeat(1_000),
            false,
        ));
        messages.push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: "latest_read".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: json!({ "paths": ["src/auto_dream.rs"], "start_line": 225 }),
            provider_data: serde_json::Value::Null,
        }]));
        messages.push(Message::tool_result(
            "latest_read",
            cersei_tools::tool_names::READ_FILE,
            "latest source lines ".repeat(1_000),
            false,
        ));

        apply_request_tool_result_budget(&mut messages, 20_000);

        let old = find_tool_result(&messages, "old_read");
        let latest = find_tool_result(&messages, "latest_read");

        assert_eq!(
            old.content,
            ToolResultContent::Text(GENERIC_BUDGET_MARKER.into())
        );
        assert_ne!(
            latest.content,
            ToolResultContent::Text(GENERIC_BUDGET_MARKER.into())
        );
    }

    #[test]
    fn duplicate_read_collapse_compacts_older_exact_read_under_budget() {
        let duplicate_source = "duplicate source line\n".repeat(200);
        let mut messages = vec![
            Message::user("duplicate source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(duplicate_source.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &duplicate_source),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(duplicate_source.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &duplicate_source),
            ),
        ];

        let compactions = apply_tool_result_budget(&mut messages, 100_000);

        let old_read = find_tool_result(&messages, "old_read");
        let old_text = tool_result_content_text(&old_read.content);
        assert!(old_text.contains("read_file result collapsed"));
        assert!(old_text.contains("duplicate_of_tool_call_id: later_read"));
        assert!(old_text.contains("crates/read.rs:10-20"));

        let later_read = find_tool_result(&messages, "later_read");
        assert_eq!(
            tool_result_content_text(&later_read.content),
            duplicate_source
        );
        assert!(compactions.iter().any(|compaction| {
            compaction.tool_call_id.as_deref() == Some("old_read")
                && compaction.strategy == "read-file-duplicate"
                && compaction.profile_kind == "file_read"
        }));
    }

    #[test]
    fn duplicate_read_collapse_keeps_overlapping_different_ranges() {
        let original_old = "old overlapping source line\n".repeat(200);
        let mut messages = vec![
            Message::user("overlapping source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(original_old.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &original_old),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text("new overlapping source line\n".repeat(200)),
                false,
                file_read_details_for_content(
                    "crates/read.rs",
                    12,
                    20,
                    &"new overlapping source line\n".repeat(200),
                ),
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
    fn duplicate_read_collapse_keeps_older_when_later_source_copy_missing() {
        let original_old = "old source line\n".repeat(200);
        let duplicate_source = "duplicate source line\n".repeat(200);
        let mut messages = vec![
            Message::user("compacted duplicate source read"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(original_old.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &original_old),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(
                    "File content was compacted before model context: crates/read.rs:10-20."
                        .to_string(),
                ),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &duplicate_source),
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
    fn duplicate_read_collapse_uses_final_visible_fingerprint() {
        let original_source =
            "fn demo() {\n    // hidden comment\n    let value = 1;\n}\n".repeat(80);
        let compressed_visible = "fn demo() {\n    let value = 1;\n}\n".repeat(80);
        let mut messages = vec![
            Message::user("compressed duplicate source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(compressed_visible.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &original_source),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(compressed_visible.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &original_source),
            ),
        ];

        apply_tool_result_budget(&mut messages, 100_000);

        let old_read = find_tool_result(&messages, "old_read");
        assert!(tool_result_content_text(&old_read.content).contains("read_file result collapsed"));
        let later_read = find_tool_result(&messages, "later_read");
        assert_eq!(
            tool_result_content_text(&later_read.content),
            compressed_visible
        );
    }

    #[test]
    fn duplicate_read_collapse_keeps_later_visible_source_in_same_budget_pass() {
        let duplicate_source = "duplicate source line\n".repeat(250);
        let mut messages = vec![
            Message::user("many reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(duplicate_source.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &duplicate_source),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(duplicate_source.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &duplicate_source),
            ),
        ];
        for index in 0..6 {
            let content = format!("newer source {index}\n").repeat(250);
            messages.push(Message::tool_result_with_details(
                format!("newer_read_{index}"),
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(content.clone()),
                false,
                file_read_details_for_content(
                    &format!("crates/newer_{index}.rs"),
                    1,
                    250,
                    &content,
                ),
            ));
        }

        apply_request_tool_result_budget(&mut messages, 500);

        let old_read = find_tool_result(&messages, "old_read");
        assert!(tool_result_content_text(&old_read.content).contains("read_file result collapsed"));
        let later_read = find_tool_result(&messages, "later_read");
        assert_eq!(
            tool_result_content_text(&later_read.content),
            duplicate_source
        );
    }

    #[test]
    fn duplicate_read_collapse_keeps_reads_when_file_content_changed() {
        let original_old = "old source line\n".repeat(200);
        let changed_source = "changed source line\n".repeat(200);
        let mut messages = vec![
            Message::user("changed source reads"),
            Message::tool_result_with_details(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(original_old.clone()),
                false,
                file_read_details_for_content("crates/read.rs", 10, 20, &original_old),
            ),
            Message::tool_result_with_details(
                "later_read",
                cersei_tools::tool_names::READ_FILE,
                ToolResultContent::Text(changed_source),
                false,
                file_read_details_for_content(
                    "crates/read.rs",
                    10,
                    20,
                    &"changed source line\n".repeat(200),
                ),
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
    fn tool_result_budget_compacts_old_retrieval_results_to_anchors() {
        let mut messages = vec![Message::user("old retrieval results")];
        let search_output = format!(
            "Grep: pattern=\"provider\"; 30 total matches; showing 10.\n{}\n{}",
            (1..=10)
                .map(|i| format!(
                    "{i}. Provider{i} crates/provider/{i}.rs:{i}; read_file: crates/provider/{i}.rs:{i}"
                ))
                .collect::<Vec<_>>()
                .join("\n"),
            "source line\n".repeat(2_000)
        );
        let mut search_details = json!({
            "source": "local_search",
            "format": "retrieval_search",
            "arguments": {"pattern": "provider"},
            "total": 30,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "pattern=\"provider\"".to_string(),
            total: Some(30),
            shown: Some(10),
            anchors: provider_anchors(10),
        })
        .write_to_details(&mut search_details);
        messages.push(Message::tool_result_with_details(
            "old_search",
            cersei_tools::tool_names::GREP,
            ToolResultContent::Text(search_output),
            false,
            search_details,
        ));
        let read_content = "old result ".repeat(400);
        messages.push(Message::tool_result_with_details(
            "old_read",
            cersei_tools::tool_names::READ_FILE,
            ToolResultContent::Text(read_content.clone()),
            false,
            file_read_details_for_content("crates/read.rs", 10, 20, &read_content),
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        let compactions = apply_tool_result_budget(&mut messages, 1_000);

        let search = find_tool_result(&messages, "old_search");
        let search_result_text = tool_result_content_text(&search.content);
        assert!(
            search_result_text.contains(&format!("{} compacted", cersei_tools::tool_names::GREP))
        );
        assert!(search_result_text.contains("pattern=\"provider\""));
        assert!(search_result_text.contains("read_file: crates/provider/1.rs:1"));
        assert!(search_result_text.contains("Recovery: narrow the request"));
        assert!(!search_result_text.contains("[truncated"));

        let read = find_tool_result(&messages, "old_read");
        let read_text = tool_result_content_text(&read.content);
        assert!(
            read_text
                .contains("File content was compacted before model context: crates/read.rs:10-20")
        );
        assert!(read_text.contains("do not claim these contents were inspected"));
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
            "source": "local_search",
            "format": "retrieval_search",
            "arguments": {"pattern": "provider"},
            "total": 20,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "pattern=\"provider\"".to_string(),
            total: Some(20),
            shown: Some(10),
            anchors: provider_anchors(10),
        })
        .write_to_details(&mut search_details);
        messages.push(Message::tool_result_with_details(
            "old_search",
            cersei_tools::tool_names::GREP,
            ToolResultContent::Text(format!(
                "Grep: pattern=\"provider\"\n{}",
                "search result\n".repeat(2_000)
            )),
            false,
            search_details,
        ));

        let original_read = "exact source line\n".repeat(200);
        messages.push(Message::tool_result_with_details(
            "recent_read",
            cersei_tools::tool_names::READ_FILE,
            ToolResultContent::Text(original_read.clone()),
            false,
            file_read_details_for_content("crates/read.rs", 1, 80, &original_read),
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 7_000);

        let search = find_tool_result(&messages, "old_search");
        let search_result_text = tool_result_content_text(&search.content);
        assert!(
            search_result_text.contains(&format!("{} compacted", cersei_tools::tool_names::GREP))
        );
        assert!(search_result_text.contains("Provider4"));
        assert!(!search_result_text.contains("Provider5"));

        let read = find_tool_result(&messages, "recent_read");
        assert_eq!(tool_result_content_text(&read.content), original_read);
    }

    #[test]
    fn tool_result_budget_does_not_degrade_structured_summaries_on_repeat_cleanup() {
        let profile = ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "pattern=\"provider\"".to_string(),
            total: Some(50),
            shown: Some(10),
            anchors: provider_anchors(10),
        });
        let compacted = profile
            .compact_replacement(cersei_tools::tool_names::GREP, STRUCTURED_BUDGET_ANCHORS)
            .expect("retrieval profile should compact");
        assert!(compacted.len() > 200);

        let mut details = json!({
            "source": "local_search",
            "format": "retrieval_search",
        });
        profile.write_to_details(&mut details);
        let mut messages = vec![
            Message::user("old retrieval results"),
            Message::tool_result_with_details(
                "old_search",
                cersei_tools::tool_names::GREP,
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

        let search = find_tool_result(&messages, "old_search");
        assert_eq!(tool_result_content_text(&search.content), compacted);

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
            })
            .collect()
    }

    fn file_read_details_for_content(
        path: &str,
        start_line: u64,
        end_line: u64,
        content: &str,
    ) -> serde_json::Value {
        let fingerprint = sha256_hex(content.as_bytes());
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: path.to_string(),
                include_anchors: false,
                start_line: Some(start_line),
                end_line: Some(end_line),
                total_lines: end_line,
                lines_returned: end_line - start_line + 1,
                requested_start_line: Some(start_line),
                requested_end_line: Some(end_line),
                content_fingerprint: fingerprint.clone(),
            }],
            content_fingerprint: fingerprint,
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
