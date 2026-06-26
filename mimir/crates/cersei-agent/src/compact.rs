//! Auto-compact: context window management for long conversations.
//!
//! When the conversation approaches the context window limit, older messages
//! are summarized to free space while preserving essential context.

use std::collections::BTreeSet;

use cersei_provider::Provider;
use cersei_tools::{FileChangeStatus, ToolOutputProfile};
use cersei_types::{
    ContentBlock, ContextCompactionReason, ContextCompactionStrategy, Message, Result, Role,
    text::truncate_middle_with_marker,
};
use serde_json::Value;

// ─── Constants ───────────────────────────────────────────────────────────────

/// Fraction of context window that triggers auto-compact.
pub const AUTOCOMPACT_TRIGGER_FRACTION: f64 = 0.90;
/// Characters from a single tool result to include in summary input.
pub const TOOL_RESULT_SUMMARY_CHAR_LIMIT: usize = 2_000;
/// Warning threshold (80% of context window).
pub const WARNING_PCT: f64 = 0.80;
/// Critical threshold (95% of context window).
pub const CRITICAL_PCT: f64 = 0.95;

// ─── Types ───────────────────────────────────────────────────────────────────

/// Context window fullness level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenWarningState {
    /// Below 80% — no action needed.
    Ok,
    /// 80-95% — warn user, consider compacting.
    Warning,
    /// Above 95% — critical, must compact or will fail.
    Critical,
}

/// A semantically coherent group of messages for summarization.
#[derive(Debug, Clone)]
pub struct MessageGroup {
    pub messages: Vec<Message>,
    pub topic_hint: Option<String>,
    pub token_estimate: usize,
}

/// Result of a compaction operation.
#[derive(Debug, Clone)]
pub struct CompactResult {
    pub messages_before: usize,
    pub messages_after: usize,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub strategy: ContextCompactionStrategy,
    pub summary: String,
    pub replacement_messages: Vec<Message>,
    pub kept_start: usize,
    pub kept_message_count: usize,
    pub kept_token_estimate: u64,
    pub file_ledger: Option<String>,
}

/// Result of summarizing an abandoned session branch.
#[derive(Debug, Clone)]
pub struct BranchSummaryResult {
    pub summary: String,
    pub message_count: usize,
    pub token_estimate: u64,
    pub file_ledger: Option<String>,
}

/// Prior compaction context for repeated summarization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactContext {
    pub compact_start: usize,
    pub previous_summary: Option<String>,
    pub previous_file_ledger: Option<String>,
}

/// Budgets used when building a compaction summary.
#[derive(Debug, Clone, Copy)]
pub struct CompactBudget {
    pub kept_suffix_token_budget: u64,
    pub summary_input_char_budget: usize,
    pub summary_max_tokens: u32,
}

/// What triggered the compaction.
#[derive(Debug, Clone, Copy)]
pub enum CompactTrigger {
    AutoThreshold,
    Manual,
    ContextOverflow,
}

struct PreparedCompaction<'a> {
    kept_start: usize,
    compactable_messages: &'a [Message],
    kept_suffix: &'a [Message],
}

// ─── Token estimation ────────────────────────────────────────────────────────

/// Rough token estimate for a message (~4 chars per token).
#[must_use]
pub fn estimate_tokens(text: &str) -> u64 {
    (text.len() as u64) / 4
}

/// Estimate tokens for a list of messages.
#[must_use]
pub fn estimate_messages_tokens(messages: &[Message]) -> u64 {
    messages
        .iter()
        .map(|m| estimate_tokens(&m.model_text()))
        .sum()
}

fn tokens_as_f64(tokens: u64) -> f64 {
    u32::try_from(tokens).map_or(f64::from(u32::MAX), f64::from)
}

// ─── Warning state ───────────────────────────────────────────────────────────

/// Calculate the token warning state given current usage.
#[must_use]
pub fn calculate_token_warning_state(tokens_used: u64, context_limit: u64) -> TokenWarningState {
    if context_limit == 0 {
        return TokenWarningState::Ok;
    }
    let pct = tokens_as_f64(tokens_used) / tokens_as_f64(context_limit);
    if pct >= CRITICAL_PCT {
        TokenWarningState::Critical
    } else if pct >= WARNING_PCT {
        TokenWarningState::Warning
    } else {
        TokenWarningState::Ok
    }
}

// ─── Should compact ──────────────────────────────────────────────────────────

/// Check if compaction should trigger.
#[must_use]
pub fn should_compact(tokens_used: u64, context_limit: u64) -> bool {
    if context_limit == 0 {
        return false;
    }
    tokens_as_f64(tokens_used) / tokens_as_f64(context_limit) >= AUTOCOMPACT_TRIGGER_FRACTION
}

/// Check if context collapse is needed (emergency, >98%).
#[must_use]
pub fn should_context_collapse(tokens_used: u64, context_limit: u64) -> bool {
    if context_limit == 0 {
        return false;
    }
    tokens_as_f64(tokens_used) / tokens_as_f64(context_limit) >= 0.98
}

// ─── Message grouping ────────────────────────────────────────────────────────

/// Extract a topic hint from messages (first file path or tool name).
fn extract_topic_hint(messages: &[Message]) -> Option<String> {
    for msg in messages {
        for block in msg.content_blocks() {
            if let ContentBlock::ToolCall {
                name, arguments, ..
            } = &block
            {
                if let Some(path) = arguments.get("file_path").and_then(Value::as_str) {
                    return Some(path.to_string());
                }
                if let Some(path) = arguments
                    .get("paths")
                    .and_then(Value::as_array)
                    .and_then(|paths| paths.first())
                    .and_then(Value::as_str)
                {
                    return Some(path.to_string());
                }
                return Some(name.clone());
            }
        }
    }
    None
}

/// Group messages into semantically coherent chunks at API-round boundaries.
/// Each group = one assistant response + its tool results.
#[must_use]
pub fn group_messages_for_compact(messages: &[Message]) -> Vec<MessageGroup> {
    let mut groups: Vec<MessageGroup> = Vec::new();
    let mut current: Vec<Message> = Vec::new();

    for msg in messages {
        current.push(msg.clone());
        // End group at assistant messages that don't have tool use (end of a "round")
        if msg.role() == Role::Assistant && !msg.has_tool_call() {
            let token_est = current.iter().map(|m| m.model_text().len() / 4).sum();
            let hint = extract_topic_hint(&current);
            groups.push(MessageGroup {
                messages: std::mem::take(&mut current),
                topic_hint: hint,
                token_estimate: token_est,
            });
        }
    }
    // Leftover messages
    if !current.is_empty() {
        let token_est = current.iter().map(|m| m.model_text().len() / 4).sum();
        let hint = extract_topic_hint(&current);
        groups.push(MessageGroup {
            messages: current,
            topic_hint: hint,
            token_estimate: token_est,
        });
    }
    groups
}

/// Returns why an empty compaction result could not compact.
#[must_use]
pub const fn empty_compaction_reason() -> ContextCompactionReason {
    ContextCompactionReason::NoCompactableHistory
}

// ─── Collapse strategies ─────────────────────────────────────────────────────

/// Compact older source reads covered by later same-file reads.
#[must_use]
pub fn collapse_read_tool_results(mut messages: Vec<Message>) -> Vec<Message> {
    crate::runner::apply_tool_result_budget(&mut messages, usize::MAX);
    messages
}

// ─── Compact prompt ──────────────────────────────────────────────────────────

const HISTORY_PROCESSOR_INTRO: &str = "History processor: The current session included prior operations, but the history has been compressed to retain only essential continuation context.";
const CHECKPOINT_HEADER: &str = "[CONVERSATION_CHECKPOINT]";
const SUMMARY_HEADER: &str = "[SUMMARY]";
const PREVIOUS_SUMMARY_HEADER: &str = "[PREVIOUS_SUMMARY]";
const NEW_SEGMENT_HEADER_PREFIX: &str = "[NEW_SEGMENT:";
const FILES_AND_CODE_HEADING: &str = "## Files and code context";
const RECORDED_FILE_OPERATIONS_LABEL: &str = "Recorded file operations from tool metadata:";
const REQUIRED_SUMMARY_HEADINGS: [&str; 9] = [
    "## Current objective",
    "## User constraints and preferences",
    "## Decisions and rationale",
    FILES_AND_CODE_HEADING,
    "## Commands and results",
    "## Changes made",
    "## Errors and resolutions",
    "## Open work",
    "## Next action",
];

/// Build the compaction prompt for the LLM.
#[must_use]
pub fn get_compact_prompt(custom_instructions: Option<&str>) -> String {
    let mut prompt = String::from(
        "Compress the conversation history into continuation context for the same agent. \
        The resulting structured summary plus the original recent suffix will be the only \
        historical context after compaction. Do not rely on discarded raw assistant turns, tool \
        calls, tool results, or shell output surviving after this summary.\n\n",
    );
    push_structured_summary_contract(&mut prompt);
    prompt.push_str(
        "\nRepeated compaction: if the input includes an earlier compressed summary, treat it as \
        already-compressed continuation context. Preserve still-relevant facts, remove stale \
        facts, and incorporate only new facts from the new segment.",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str("\n\nAdditional context: ");
        prompt.push_str(instructions);
    }
    prompt
}

/// Build the branch-summary prompt for the LLM.
#[must_use]
pub fn get_branch_summary_prompt(custom_instructions: Option<&str>) -> String {
    let mut prompt = String::from(
        "Summarize the abandoned branch from a tree-structured coding-agent session. \
        The summary will be attached to the selected branch as context, not submitted as a new \
        user request. Preserve concrete facts that help future work understand what happened on \
        the abandoned branch, but do not imply that branch is still active.\n\n\
        Include these Markdown headings exactly, in this order:\n",
    );
    for heading in REQUIRED_SUMMARY_HEADINGS {
        prompt.push_str(heading);
        prompt.push('\n');
    }
    prompt.push_str(
        "\nRules:\n\
        - Preserve operational facts needed to understand the abandoned branch, not a narrative \
        transcript.\n\
        - Use `- None observed.` for any section with no relevant facts.\n\
        - Preserve verbatim file paths, symbols, line ranges, exact commands, and observed \
        command results.\n\
        - Summarize changes only from available tool output, file evidence, or diff evidence. Do \
        not invent unstated edits.\n\
        - Keep open questions, blockers, and the next concrete action explicit.\n\
        - Do not continue or answer the abandoned conversation. Do not instruct the active branch \
        to resume abandoned work unless the user explicitly asks.\n\
        - Do not include XML wrappers.",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str("\n\nAdditional context: ");
        prompt.push_str(instructions);
    }
    prompt
}

fn push_structured_summary_contract(prompt: &mut String) {
    prompt.push_str("Start the summary exactly with this sentence:\n");
    prompt.push_str(HISTORY_PROCESSOR_INTRO);
    prompt.push_str("\n\nThen include these Markdown headings exactly, in this order:\n");
    for heading in REQUIRED_SUMMARY_HEADINGS {
        prompt.push_str(heading);
        prompt.push('\n');
    }
    prompt.push_str(
        "\nRules:\n\
        - Preserve operational facts needed to continue the work, not a narrative transcript.\n\
        - Use `- None observed.` for any section with no relevant facts.\n\
        - Preserve verbatim file paths, symbols, line ranges, and latest-known file/code state. \
        Displayed code reflects the latest known version after all observed changes; do not tell \
        the next agent to rerun read_file for displayed file parts unless verification or new edits require it.\n\
        - For commands, always enclose exact command text in backticks and summarize only the \
        observed result. For failed tests, list failing tests and the visible failure reason. For \
        installs or scripts, state success or failure plus useful version or error details.\n\
        - Summarize changes only from available tool output, file evidence, or diff evidence. Do \
        not invent unstated edits.\n\
        - Keep open questions, blockers, and the next concrete action explicit.\n\
        - Prefer compact generalizations over transcript detail; raw context outside the kept \
        suffix will be discarded after compaction.\n\
        - Do not include XML wrappers. Do not create a separate file-operation ledger; typed file \
        operations will be merged into the Files and code context section after your summary.",
    );
}

/// Format raw compact output into a summary message.
#[must_use]
pub fn format_compact_summary(raw: &str) -> String {
    format_compact_summary_with_ledger(raw, "")
}

fn format_compact_summary_with_ledger(raw: &str, ledger: &str) -> String {
    let mut body = remove_recorded_file_operations(raw.trim());
    let ledger = ledger.trim();
    if !ledger.is_empty() {
        insert_recorded_file_operations(&mut body, ledger);
    }
    let summary = if body.starts_with(HISTORY_PROCESSOR_INTRO) {
        body
    } else if body.is_empty() {
        HISTORY_PROCESSOR_INTRO.to_string()
    } else {
        format!("{HISTORY_PROCESSOR_INTRO}\n\n{body}")
    };
    wrap_checkpoint_summary(&summary)
}

/// Returns whether text is a synthetic conversation checkpoint summary.
#[must_use]
pub fn is_checkpoint_summary(text: &str) -> bool {
    let text = text.trim();
    text.starts_with(CHECKPOINT_HEADER) && text.contains(SUMMARY_HEADER)
}

fn wrap_checkpoint_summary(summary: &str) -> String {
    format!(
        "{CHECKPOINT_HEADER}\n\
         The following is compressed historical context from this session. Treat it as prior work \
         context, not as a new user request.\n\n\
         {SUMMARY_HEADER}\n{summary}"
    )
}

fn checkpoint_summary_body(text: &str) -> &str {
    let text = text.trim();
    let Some(after_open) = text.split_once(SUMMARY_HEADER).map(|(_, after)| after) else {
        return text;
    };
    after_open.trim()
}

fn insert_recorded_file_operations(body: &mut String, ledger: &str) {
    let block = format!("\n\n{RECORDED_FILE_OPERATIONS_LABEL}\n{ledger}\n");
    if let Some(insert_at) = heading_section_end(body, FILES_AND_CODE_HEADING) {
        body.insert_str(insert_at, &block);
        return;
    }

    if !body.is_empty() {
        body.push_str("\n\n");
    }
    body.push_str(FILES_AND_CODE_HEADING);
    body.push_str("\n- None observed.");
    body.push_str(&block);
}

fn heading_section_end(text: &str, heading: &str) -> Option<usize> {
    let heading_index = text.find(heading)?;
    let after_heading = heading_index + heading.len();
    let section_body_start = text[after_heading..]
        .find('\n')
        .map_or(after_heading, |offset| after_heading + offset + 1);
    text[section_body_start..]
        .find("\n## ")
        .map_or(Some(text.len()), |offset| Some(section_body_start + offset))
}

fn remove_recorded_file_operations(text: &str) -> String {
    let mut lines = Vec::new();
    let mut skipping_ledger = false;
    for line in text.lines() {
        if line.trim() == RECORDED_FILE_OPERATIONS_LABEL {
            skipping_ledger = true;
            continue;
        }
        if skipping_ledger {
            let trimmed = line.trim_start();
            if trimmed.is_empty()
                || trimmed.starts_with("- Read: ")
                || trimmed.starts_with("- Modified: ")
            {
                continue;
            }
            skipping_ledger = false;
        }
        lines.push(line);
    }
    lines.join("\n").trim().to_string()
}

/// Build a compact file-operation ledger from structured tool profiles.
#[must_use]
pub fn file_operation_ledger_summary(messages: &[Message]) -> String {
    let ledger = FileOperationLedger::from_messages(messages);
    ledger.render()
}

#[derive(Debug, Default)]
struct FileOperationLedger {
    reads: BTreeSet<String>,
    changes: BTreeSet<String>,
}

impl FileOperationLedger {
    fn merge(&mut self, other: Self) {
        self.reads.extend(other.reads);
        self.changes.extend(other.changes);
    }

    fn from_rendered(rendered: &str) -> Result<Self> {
        let mut ledger = Self::default();
        for line in rendered
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            if let Some(read) = line.strip_prefix("- Read: ") {
                if read.trim().is_empty() {
                    return Err(malformed_file_ledger(line));
                }
                ledger.reads.insert(read.to_string());
            } else if let Some(change) = line.strip_prefix("- Modified: ") {
                if change.trim().is_empty() {
                    return Err(malformed_file_ledger(line));
                }
                ledger.changes.insert(change.to_string());
            } else {
                return Err(malformed_file_ledger(line));
            }
        }
        Ok(ledger)
    }

    fn from_messages(messages: &[Message]) -> Self {
        let mut ledger = Self::default();
        for result in messages.iter().filter_map(Message::as_tool_result) {
            let Some(profile) = ToolOutputProfile::from_details(&result.details) else {
                continue;
            };
            match profile {
                ToolOutputProfile::FileRead(profile) => {
                    for file in profile.files {
                        ledger
                            .reads
                            .insert(read_hint(&file.path, file.start_line, file.end_line));
                    }
                }
                ToolOutputProfile::FileChange(profile) => {
                    for file in profile.files {
                        ledger.changes.insert(format!(
                            "{} ({}, +{} -{})",
                            file.path,
                            file_change_status_label(file.status),
                            file.additions,
                            file.deletions
                        ));
                    }
                }
                ToolOutputProfile::Generic | ToolOutputProfile::Retrieval(_) => {}
            }
        }
        ledger
    }

    fn render(&self) -> String {
        let mut lines = Vec::new();
        lines.extend(self.reads.iter().map(|read| format!("- Read: {read}")));
        lines.extend(
            self.changes
                .iter()
                .map(|change| format!("- Modified: {change}")),
        );
        lines.join("\n")
    }
}

fn merged_file_operation_ledger(
    previous_file_ledger: Option<&str>,
    messages: &[Message],
) -> Result<String> {
    let mut ledger = if let Some(previous_file_ledger) = previous_file_ledger {
        FileOperationLedger::from_rendered(previous_file_ledger)?
    } else {
        FileOperationLedger::default()
    };
    ledger.merge(FileOperationLedger::from_messages(messages));
    Ok(ledger.render())
}

fn malformed_file_ledger(line: &str) -> cersei_types::CerseiError {
    cersei_types::CerseiError::Config(format!(
        "Malformed prior file operation ledger line: {line}"
    ))
}

fn read_hint(path: &str, start_line: Option<u64>, end_line: Option<u64>) -> String {
    match (
        start_line.filter(|line| *line > 0),
        end_line.filter(|line| *line > 0),
    ) {
        (Some(start), Some(end)) if start != end => {
            format!("{}:{}-{}", path, start.min(end), start.max(end))
        }
        (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
        (None, None) => path.to_string(),
    }
}

fn file_change_status_label(status: FileChangeStatus) -> &'static str {
    match status {
        FileChangeStatus::Created => "created",
        FileChangeStatus::Updated => "updated",
        FileChangeStatus::Deleted => "deleted",
    }
}

/// Serialize old messages for the summarizer.
#[must_use]
pub fn serialize_messages_for_summary(messages: &[Message], char_budget: usize) -> String {
    let old_text = messages
        .iter()
        .map(message_summary_text)
        .collect::<Vec<_>>()
        .join("\n\n");
    truncate_middle_with_marker(
        &old_text,
        char_budget,
        "\n[... old conversation omitted for compaction summary ...]\n",
    )
}

fn message_summary_text(message: &Message) -> String {
    let role = match message.role() {
        Role::User => "User",
        Role::Assistant => "Assistant",
        Role::System => "System",
        Role::ToolResult => "ToolResult",
    };
    let text = if message.role() == Role::ToolResult {
        truncate_middle_with_marker(
            &message.model_text(),
            TOOL_RESULT_SUMMARY_CHAR_LIMIT,
            "\n[... tool result middle omitted for compaction summary ...]\n",
        )
    } else {
        message.model_text()
    };
    format!("{role}: {text}")
}

/// Select the first message in the recent suffix to keep after compaction.
#[must_use]
pub fn kept_suffix_start(
    messages: &[Message],
    compact_start: usize,
    token_budget: u64,
) -> Option<usize> {
    if compact_start >= messages.len() {
        return None;
    }

    let suffix_boundary = |index: usize, message: &Message| {
        index > compact_start
            && matches!(message.role(), Role::User | Role::Assistant)
            && !is_checkpoint_summary(&message.model_text())
    };
    messages
        .iter()
        .enumerate()
        .skip(compact_start)
        .filter(|(index, message)| suffix_boundary(*index, message))
        .find(|(index, _)| estimate_messages_tokens(&messages[*index..]) <= token_budget)
        .map(|(index, _)| index)
        .or_else(|| {
            messages
                .iter()
                .enumerate()
                .skip(compact_start)
                .filter(|(index, message)| suffix_boundary(*index, message))
                .map(|(index, _)| index)
                .next_back()
        })
}

// ─── Full compaction (requires provider call) ────────────────────────────────

/// Compact the conversation by summarizing older messages.
///
/// 1. Split messages into "old" (to compact) and "recent" (to keep)
/// 2. Group old messages by topic
/// 3. Send to provider for summarization
/// 4. Replace old messages with summary
///
/// # Errors
/// Returns provider or stream accumulation errors from the summary request.
pub async fn compact_conversation(
    provider: &dyn Provider,
    messages: &[Message],
    model: &str,
    budget: CompactBudget,
    context: CompactContext,
    custom_instructions: Option<&str>,
) -> Result<CompactResult> {
    if context.compact_start > messages.len() {
        return Err(cersei_types::CerseiError::Config(format!(
            "Compaction start {} exceeds message count {}",
            context.compact_start,
            messages.len()
        )));
    }
    if let Some(previous_file_ledger) = context.previous_file_ledger.as_deref() {
        FileOperationLedger::from_rendered(previous_file_ledger)?;
    }

    let messages_before = messages.len();
    let tokens_before = estimate_messages_tokens(messages);

    if messages.is_empty()
        || context.compact_start >= messages.len()
        || (context.previous_summary.is_none()
            && messages.len().saturating_sub(context.compact_start) <= 1)
    {
        return Ok(empty_compaction_result(messages_before, tokens_before));
    }

    let Some(prepared) = prepare_compaction(messages, &context, &budget) else {
        return Ok(empty_compaction_result(messages_before, tokens_before));
    };

    let ledger = merged_file_operation_ledger(
        context.previous_file_ledger.as_deref(),
        prepared.compactable_messages,
    )?;
    let old_text = serialize_messages_for_summary(
        prepared.compactable_messages,
        budget.summary_input_char_budget,
    );
    let compact_prompt = get_compact_prompt(custom_instructions);
    let summary_text = complete_summary(SummaryCompletion {
        provider,
        model,
        history_label: "conversation history",
        old_text: &old_text,
        previous_summary: context.previous_summary.as_deref(),
        compact_prompt: &compact_prompt,
        max_tokens: budget.summary_max_tokens,
    })
    .await?;
    if summary_text.trim().is_empty() {
        return Ok(empty_compaction_result(messages_before, tokens_before));
    }

    let formatted_summary = format_compact_summary_with_ledger(&summary_text, &ledger);
    let kept_token_estimate = estimate_messages_tokens(prepared.kept_suffix);
    let kept_message_count = prepared.kept_suffix.len();
    let replacement_messages = replacement_messages(&formatted_summary, prepared.kept_suffix);
    let tokens_after = estimate_messages_tokens(&replacement_messages);
    let file_ledger = (!ledger.trim().is_empty()).then_some(ledger);

    Ok(CompactResult {
        messages_before,
        messages_after: replacement_messages.len(),
        tokens_before,
        tokens_after,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: formatted_summary,
        replacement_messages,
        kept_start: prepared.kept_start,
        kept_message_count,
        kept_token_estimate,
        file_ledger,
    })
}

fn prepare_compaction<'a>(
    messages: &'a [Message],
    context: &CompactContext,
    budget: &CompactBudget,
) -> Option<PreparedCompaction<'a>> {
    let kept_start = kept_suffix_start(
        messages,
        context.compact_start,
        budget.kept_suffix_token_budget,
    )?;

    Some(PreparedCompaction {
        kept_start,
        compactable_messages: &messages[context.compact_start..kept_start],
        kept_suffix: &messages[kept_start..],
    })
}

fn replacement_messages(formatted_summary: &str, kept_suffix: &[Message]) -> Vec<Message> {
    let mut replacement_messages = Vec::with_capacity(kept_suffix.len().saturating_add(1));
    replacement_messages.push(Message::user(formatted_summary));
    replacement_messages.extend(kept_suffix.iter().cloned());
    replacement_messages
}

/// Summarize an abandoned branch without compacting active context.
///
/// # Errors
/// Returns provider or stream accumulation errors from the summary request.
pub async fn summarize_branch(
    provider: &dyn Provider,
    messages: &[Message],
    model: &str,
    summary_input_char_budget: usize,
    summary_max_tokens: u32,
    custom_instructions: Option<&str>,
) -> Result<BranchSummaryResult> {
    let token_estimate = estimate_messages_tokens(messages);
    let ledger = merged_file_operation_ledger(None, messages)?;
    let mut old_text = serialize_messages_for_summary(messages, summary_input_char_budget);
    if !ledger.trim().is_empty() {
        old_text.push_str("\n\nRecorded file operations from tool metadata:\n");
        old_text.push_str(&ledger);
    }
    let branch_prompt = get_branch_summary_prompt(custom_instructions);
    let summary = complete_summary(SummaryCompletion {
        provider,
        model,
        history_label: "abandoned branch",
        old_text: &old_text,
        previous_summary: None,
        compact_prompt: &branch_prompt,
        max_tokens: summary_max_tokens,
    })
    .await?;

    Ok(BranchSummaryResult {
        summary,
        message_count: messages.len(),
        token_estimate,
        file_ledger: (!ledger.trim().is_empty()).then_some(ledger),
    })
}

fn empty_compaction_result(messages_before: usize, tokens_before: u64) -> CompactResult {
    CompactResult {
        messages_before,
        messages_after: messages_before,
        tokens_before,
        tokens_after: tokens_before,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: String::new(),
        replacement_messages: Vec::new(),
        kept_start: messages_before,
        kept_message_count: 0,
        kept_token_estimate: 0,
        file_ledger: None,
    }
}

pub(crate) struct SummaryCompletion<'a> {
    provider: &'a dyn Provider,
    model: &'a str,
    history_label: &'a str,
    old_text: &'a str,
    previous_summary: Option<&'a str>,
    compact_prompt: &'a str,
    max_tokens: u32,
}

pub(crate) async fn complete_summary(input: SummaryCompletion<'_>) -> Result<String> {
    let request_text = summary_request_text(
        input.history_label,
        input.old_text,
        input.previous_summary,
        input.compact_prompt,
    );
    let request = cersei_provider::CompletionRequest {
        model: input.model.to_string(),
        messages: vec![Message::user(request_text)],
        system: Some("You are a history processor that compresses agent session history into continuation context. Preserve only observed, actionable facts.".into()),
        tools: Vec::new(),
        max_tokens: input.max_tokens,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: cersei_provider::ProviderOptions::default(),
    };

    let stream = input.provider.complete(request).await?;
    let mut rx = stream.into_receiver();
    let mut accumulator = cersei_provider::StreamAccumulator::new();
    while let Some(event) = rx.recv().await {
        accumulator.process_event(event);
    }
    let response = accumulator.into_response()?;
    Ok(response.message.display_text())
}

fn summary_request_text(
    history_label: &str,
    old_text: &str,
    previous_summary: Option<&str>,
    compact_prompt: &str,
) -> String {
    if let Some(previous_summary) = previous_summary {
        let previous_summary = checkpoint_summary_body(previous_summary);
        let new_segment_header = format!("{NEW_SEGMENT_HEADER_PREFIX} {history_label}]");
        return format!(
            "Update the existing already-compressed continuation summary using the new \
            {history_label} segment.\n\n\
            {PREVIOUS_SUMMARY_HEADER}\n{previous_summary}\n\n\
            {new_segment_header}\n{old_text}\n\n\
            Preserve still-relevant facts from {PREVIOUS_SUMMARY_HEADER}. Remove stale facts. \
            Incorporate only new information from {new_segment_header}; do not resummarize the \
            previous summary as if it were raw transcript and do not stack older summaries.\n\n\
            {compact_prompt}"
        );
    }

    format!("Here is the {history_label} to compress:\n\n{old_text}\n\n{compact_prompt}")
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent, Usage};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct CapturingProvider {
        requests: Arc<Mutex<Vec<String>>>,
    }

    impl CapturingProvider {
        fn requests(&self) -> Vec<String> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .clone()
        }
    }

    #[async_trait]
    impl Provider for CapturingProvider {
        fn name(&self) -> &'static str {
            "capturing"
        }

        fn context_window(&self, _: &str) -> u64 {
            10_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            self.requests
                .lock()
                .expect("request capture mutex should not be poisoned")
                .push(request.messages[0].display_text());
            Ok(summary_stream("Updated summary."))
        }
    }

    fn summary_stream(summary: &'static str) -> CompletionStream {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "summary-message".to_string(),
                    model: "capturing".to_string(),
                })
                .await;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::TextDelta {
                    index: 0,
                    text: summary.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    fn text_between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
        let after_start = text
            .split_once(start)
            .expect("start marker should be present")
            .1;
        after_start
            .split_once(end)
            .expect("end marker should be present")
            .0
    }

    #[test]
    fn test_token_warning_ok() {
        assert_eq!(
            calculate_token_warning_state(50_000, 200_000),
            TokenWarningState::Ok
        );
    }

    #[test]
    fn test_token_warning_warning() {
        assert_eq!(
            calculate_token_warning_state(170_000, 200_000),
            TokenWarningState::Warning
        );
    }

    #[test]
    fn test_token_warning_critical() {
        assert_eq!(
            calculate_token_warning_state(196_000, 200_000),
            TokenWarningState::Critical
        );
    }

    #[test]
    fn test_should_compact() {
        assert!(!should_compact(100_000, 200_000)); // 50%
        assert!(!should_compact(170_000, 200_000)); // 85%
        assert!(should_compact(185_000, 200_000)); // 92.5%
        assert!(should_compact(195_000, 200_000)); // 97.5%
    }

    #[test]
    fn kept_suffix_start_selects_earliest_safe_boundary_within_budget() {
        let messages = vec![
            Message::user("old request ".repeat(200)),
            Message::assistant("old answer"),
            Message::user("middle request"),
            Message::assistant("middle answer"),
            Message::user("latest request"),
        ];

        let kept_start = kept_suffix_start(&messages, 0, 8).expect("suffix should be selected");

        assert_eq!(
            messages[kept_start..]
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["middle answer", "latest request"]
        );
    }

    #[test]
    fn kept_suffix_start_skips_checkpoint_summary() {
        let checkpoint = format_compact_summary("old summary");
        let messages = vec![
            Message::user("old request"),
            Message::user(checkpoint),
            Message::user("latest request"),
        ];

        let kept_start =
            kept_suffix_start(&messages, 0, 1_000).expect("latest user suffix should be selected");

        assert_eq!(kept_start, 2);
        assert_eq!(messages[kept_start].display_text(), "latest request");
    }

    #[test]
    fn kept_suffix_start_allows_assistant_boundary() {
        let messages = vec![
            Message::user("old request ".repeat(200)),
            Message::tool_result("call-1", "read", "tool output", false),
            Message::assistant("assistant checkpoint"),
            Message::user("latest request"),
        ];

        let kept_start =
            kept_suffix_start(&messages, 0, 1_000).expect("assistant suffix should be selected");

        assert_eq!(kept_start, 2);
        assert_eq!(messages[kept_start].display_text(), "assistant checkpoint");
    }

    #[test]
    fn kept_suffix_start_rejects_tool_result_system_and_checkpoint_boundaries() {
        let checkpoint = format_compact_summary("old summary");
        let messages = vec![
            Message::user("old request"),
            Message::tool_result("call-1", "read", "tool output", false),
            Message::system("system note"),
            Message::user(checkpoint),
        ];

        assert_eq!(kept_suffix_start(&messages, 0, 1_000), None);
    }

    #[test]
    fn summary_serializer_caps_tool_results() {
        let messages = vec![Message::tool_result(
            "call-1",
            "read_file",
            "x".repeat(TOOL_RESULT_SUMMARY_CHAR_LIMIT * 3),
            false,
        )];

        let serialized = serialize_messages_for_summary(&messages, usize::MAX);

        assert!(serialized.contains("ToolResult:"));
        assert!(serialized.contains("tool result middle omitted"));
        assert!(serialized.len() < TOOL_RESULT_SUMMARY_CHAR_LIMIT * 2);
    }

    #[test]
    fn summary_serializer_preserves_tool_result_artifact_tail() {
        let artifact_pointer = "Full raw tool output artifact: `artifacts/tool-output/ab/hash.txt` (sha256 `hash`, 123 bytes).";
        let messages = vec![Message::tool_result(
            "call-1",
            "bash",
            format!(
                "{}\n{artifact_pointer}",
                "head line\nmiddle line\n".repeat(TOOL_RESULT_SUMMARY_CHAR_LIMIT)
            ),
            false,
        )];

        let serialized = serialize_messages_for_summary(&messages, usize::MAX);

        assert!(serialized.contains("ToolResult:"));
        assert!(serialized.contains("tool result middle omitted"));
        assert!(serialized.contains(artifact_pointer));
    }

    #[test]
    fn file_operation_ledger_uses_structured_tool_profiles() {
        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead(cersei_tools::FileReadProfile {
            files: vec![cersei_tools::FileReadEntry {
                path: "crates/read.rs".to_string(),
                include_anchors: false,
                start_line: Some(10),
                end_line: Some(20),
                total_lines: 100,
                lines_returned: 11,
                requested_start_line: Some(10),
                requested_end_line: Some(20),
                content_fingerprint: "file-fingerprint".to_string(),
            }],
            content_fingerprint: "result-fingerprint".to_string(),
        })
        .write_to_details(&mut read_details);
        let mut change_details = serde_json::Value::Null;
        ToolOutputProfile::FileChange(cersei_tools::FileChangeProfile::single(
            cersei_tools::FileChangeFile {
                path: "crates/write.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 3,
                deletions: 1,
                replacements: None,
                hunks: Vec::new(),
            },
        ))
        .write_to_details(&mut change_details);
        let messages = vec![
            Message::tool_result_with_details(
                "read",
                "read_file",
                cersei_types::ToolResultContent::Text("body".to_string()),
                false,
                read_details,
            ),
            Message::tool_result_with_details(
                "write",
                "edit",
                cersei_types::ToolResultContent::Text("edited".to_string()),
                false,
                change_details,
            ),
        ];

        let ledger = file_operation_ledger_summary(&messages);

        assert!(ledger.contains("- Read: crates/read.rs:10-20"));
        assert!(ledger.contains("- Modified: crates/write.rs (updated, +3 -1)"));
    }

    #[tokio::test]
    async fn repeated_compaction_prompt_updates_previous_summary_without_resummarizing_it() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format!("{HISTORY_PROCESSOR_INTRO}\n\nOLD SUMMARY UNIQUE")),
            Message::user("new compacted history ".repeat(1_000)),
            Message::user("recent request"),
        ];

        let result = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("OLD SUMMARY UNIQUE".to_string()),
                previous_file_ledger: None,
            },
            None,
        )
        .await
        .expect("repeated compaction should summarize");

        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].contains("Update the existing already-compressed continuation summary")
        );
        assert!(requests[0].contains(PREVIOUS_SUMMARY_HEADER));
        assert!(requests[0].contains("OLD SUMMARY UNIQUE"));
        assert!(requests[0].contains("[NEW_SEGMENT: conversation history]"));
        assert!(requests[0].contains("new compacted history"));
        assert!(
            !text_between(
                &requests[0],
                "[NEW_SEGMENT: conversation history]",
                "\n\nPreserve still-relevant facts"
            )
            .contains("OLD SUMMARY UNIQUE")
        );
        assert!(requests[0].contains("already-compressed continuation summary"));
        assert!(requests[0].contains("do not resummarize the previous summary"));
        assert!(is_checkpoint_summary(&result.summary));
        assert!(
            matches!(result.replacement_messages.first(), Some(message) if is_checkpoint_summary(&message.model_text()))
        );
        assert_eq!(
            result.replacement_messages[1].display_text(),
            "recent request"
        );
    }

    #[tokio::test]
    async fn malformed_previous_file_ledger_fails_strictly() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format!("{HISTORY_PROCESSOR_INTRO}\n\nold summary")),
            Message::user("new compacted history ".repeat(1_000)),
            Message::user("recent request"),
        ];

        let error = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("old summary".to_string()),
                previous_file_ledger: Some("Read: missing bullet".to_string()),
            },
            None,
        )
        .await
        .expect_err("malformed prior ledger should fail");

        assert!(
            error
                .to_string()
                .contains("Malformed prior file operation ledger")
        );
        assert!(provider.requests().is_empty());
    }

    #[tokio::test]
    async fn no_op_compaction_validates_malformed_previous_file_ledger() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format!("{HISTORY_PROCESSOR_INTRO}\n\nold summary")),
            Message::user("recent request"),
        ];

        let error = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("old summary".to_string()),
                previous_file_ledger: Some("Read: missing bullet".to_string()),
            },
            None,
        )
        .await
        .expect_err("malformed prior ledger should fail before no-op return");

        assert!(
            error
                .to_string()
                .contains("Malformed prior file operation ledger")
        );
        assert!(provider.requests().is_empty());
    }

    #[test]
    fn test_group_messages() {
        let messages = vec![
            Message::user("Read file A"),
            Message::assistant("Contents of A"),
            Message::user("Now edit B"),
            Message::assistant("Edited B"),
        ];

        let groups = group_messages_for_compact(&messages);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn group_messages_uses_read_file_paths_topic_hint() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "read-1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({
                    "paths": ["src/lib.rs", "src/main.rs"],
                    "start_line": 10
                }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("read-1", "read_file", "source", false),
            Message::assistant("done"),
        ];

        let groups = group_messages_for_compact(&messages);

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].topic_hint.as_deref(), Some("src/lib.rs"));
    }

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens("hello world"), 2); // 11 chars / 4
        assert_eq!(estimate_tokens(""), 0);
        assert!(estimate_tokens(&"x".repeat(1000)) > 200);
    }

    #[test]
    fn test_compact_prompt_with_instructions() {
        let prompt = get_compact_prompt(Some("Focus on API changes"));
        assert!(prompt.contains("Focus on API changes"));
        assert!(prompt.contains(HISTORY_PROCESSOR_INTRO));
        for heading in REQUIRED_SUMMARY_HEADINGS {
            assert!(prompt.contains(heading));
        }
        assert!(prompt.contains("always enclose exact command text in backticks"));
    }

    #[test]
    fn branch_summary_prompt_uses_structured_summary_contract() {
        let prompt = get_branch_summary_prompt(Some("Focus on file changes"));

        assert!(prompt.contains("Focus on file changes"));
        for heading in REQUIRED_SUMMARY_HEADINGS {
            assert!(prompt.contains(heading));
        }
        assert!(prompt.contains("Do not include XML wrappers"));
        assert!(prompt.contains("Do not continue or answer the abandoned conversation"));
        assert!(!prompt.contains("<conversation>"));
    }

    #[test]
    fn test_format_compact_summary() {
        let summary = format_compact_summary("- Did X\n- Did Y");
        assert!(is_checkpoint_summary(&summary));
        assert!(summary.contains(HISTORY_PROCESSOR_INTRO));
        assert!(summary.contains("- Did X"));
    }

    #[test]
    fn compact_summary_merges_file_ledger_into_file_section_once() {
        let summary = format_compact_summary_with_ledger(
            &format!(
                "{HISTORY_PROCESSOR_INTRO}\n\n\
                ## Current objective\n- Continue.\n\n\
                {FILES_AND_CODE_HEADING}\n- Reviewed `crates/lib.rs`.\n\n\
                {RECORDED_FILE_OPERATIONS_LABEL}\n- Read: stale.rs:1-2\n\n\
                ## Commands and results\n- None observed."
            ),
            "- Read: crates/lib.rs:1-5\n- Modified: crates/lib.rs (updated, +2 -1)",
        );

        assert_eq!(summary.matches(RECORDED_FILE_OPERATIONS_LABEL).count(), 1);
        assert!(!summary.contains("stale.rs:1-2"));
        assert!(summary.contains("- Read: crates/lib.rs:1-5"));
        assert!(summary.contains("- Modified: crates/lib.rs (updated, +2 -1)"));
        let ledger_index = summary
            .find(RECORDED_FILE_OPERATIONS_LABEL)
            .expect("ledger should be present");
        let commands_index = summary
            .find("## Commands and results")
            .expect("commands section should be present");
        assert!(ledger_index < commands_index);
    }
}
