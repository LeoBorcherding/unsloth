//! Auto-compact: context window management for long conversations.
//!
//! When the conversation approaches the context window limit, older messages
//! are summarized to free space while preserving essential context.

use std::collections::BTreeSet;

use cersei_provider::Provider;
use cersei_tools::{FileChangeStatus, ToolOutputProfile};
use cersei_types::{
    ContentBlock, ContextCompactionReason, ContextCompactionStrategy, Message, Result, Role,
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
    pub recent_start: usize,
    pub file_ledger: Option<String>,
}

/// Prior compaction context for repeated summarization.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactContext {
    pub compact_start: usize,
    pub previous_summary: Option<String>,
    pub previous_file_ledger: Option<String>,
}

/// Budgets used when building a compaction summary.
#[derive(Debug, Clone, Copy)]
pub struct CompactBudget {
    pub recent_token_budget: u64,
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

/// Returns where the token-budgeted recent slice should start.
#[must_use]
pub fn recent_messages_start_for_token_budget(messages: &[Message], token_budget: u64) -> usize {
    let Some(mut start) = protected_recent_start(messages) else {
        return 0;
    };
    let mut tokens = estimate_messages_tokens(&messages[start..]);

    while start > 0 {
        let candidate = start - 1;
        let candidate_tokens = estimate_tokens(&messages[candidate].model_text());
        if tokens.saturating_add(candidate_tokens) > token_budget {
            break;
        }
        tokens = tokens.saturating_add(candidate_tokens);
        start = candidate;
    }

    while start > 0 && !is_safe_split_boundary(messages, start) {
        start -= 1;
    }

    start
}

/// Returns a safe suffix start inside the active turn for split-turn compaction.
#[must_use]
pub fn split_turn_recent_start_for_token_budget(
    messages: &[Message],
    token_budget: u64,
) -> Option<usize> {
    let active_start = latest_user_message_index(messages)?;
    let mut start = split_turn_protected_suffix_start(messages)?;
    if start <= active_start || !is_safe_split_boundary(messages, start) {
        return None;
    }

    while let Some(candidate) = previous_safe_split_boundary(messages, active_start, start) {
        if estimate_messages_tokens(&messages[candidate..]) > token_budget {
            break;
        }
        start = candidate;
    }

    (start > active_start).then_some(start)
}

/// Returns why an empty compaction result could not safely compact.
#[must_use]
pub fn empty_compaction_reason(
    messages: &[Message],
    recent_token_budget: u64,
) -> ContextCompactionReason {
    let normal_start = recent_messages_start_for_token_budget(messages, recent_token_budget);
    if normal_start == 0
        && latest_user_message_index(messages).is_some()
        && split_turn_recent_start_for_token_budget(messages, recent_token_budget).is_none()
    {
        return ContextCompactionReason::NoSafeCompactionBoundary;
    }
    ContextCompactionReason::NoCompactableHistory
}

fn protected_recent_start(messages: &[Message]) -> Option<usize> {
    if messages.is_empty() {
        return None;
    }

    let tail_start = trailing_tool_round_start(messages).unwrap_or(messages.len() - 1);
    messages[..=tail_start]
        .iter()
        .rposition(|message| message.role() == Role::User)
        .or(Some(tail_start))
}

fn latest_user_message_index(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .rposition(|message| message.role() == Role::User)
}

fn split_turn_protected_suffix_start(messages: &[Message]) -> Option<usize> {
    if messages.is_empty() {
        return None;
    }
    trailing_tool_round_start(messages).or_else(|| messages.len().checked_sub(1))
}

fn previous_safe_split_boundary(
    messages: &[Message],
    active_start: usize,
    before: usize,
) -> Option<usize> {
    (active_start + 1..before)
        .rev()
        .find(|boundary| is_safe_split_boundary(messages, *boundary))
}

fn is_safe_split_boundary(messages: &[Message], boundary: usize) -> bool {
    if boundary == 0 || boundary >= messages.len() {
        return false;
    }
    if matches!(messages.get(boundary), Some(Message::ToolResult(_))) {
        return false;
    }
    !messages
        .get(boundary - 1)
        .is_some_and(|message| message.role() == Role::Assistant && message.has_tool_call())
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
        .filter(|idx| messages[*idx].role() == Role::Assistant && messages[*idx].has_tool_call())
}

/// Calculate how many messages to keep given a token budget.
#[must_use]
pub fn calculate_messages_to_keep_index(messages: &[Message], token_budget: u64) -> usize {
    let mut total: u64 = 0;
    for (i, msg) in messages.iter().rev().enumerate() {
        total += estimate_tokens(&msg.model_text());
        if total > token_budget {
            return messages.len() - i;
        }
    }
    0 // keep all
}

// ─── Collapse strategies ─────────────────────────────────────────────────────

/// Compact older source reads covered by later same-file reads.
#[must_use]
pub fn collapse_read_tool_results(mut messages: Vec<Message>) -> Vec<Message> {
    crate::runner::apply_tool_result_budget(&mut messages, usize::MAX);
    messages
}

// ─── Compact prompt ──────────────────────────────────────────────────────────

/// Build the compaction prompt for the LLM.
#[must_use]
pub fn get_compact_prompt(custom_instructions: Option<&str>) -> String {
    let mut prompt = String::from(
        "Summarize the conversation so far. Focus on:\n\
        1. Key decisions made and their rationale\n\
        2. Files that were read, created, or modified (with paths)\n\
        3. Tool results that are still relevant\n\
        4. Outstanding tasks or next steps\n\
        5. Any errors encountered and how they were resolved\n\n\
        Be concise but preserve all actionable information. \
        Use bullet points. Include file paths verbatim.",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str("\n\nAdditional context: ");
        prompt.push_str(instructions);
    }
    prompt
}

/// Build the compaction prompt for an active-turn prefix.
#[must_use]
pub fn get_split_turn_compact_prompt(custom_instructions: Option<&str>) -> String {
    let mut prompt = String::from(
        "Summarize the older prefix of the current user turn. \
        The recent suffix will remain verbatim after this summary. Focus on:\n\
        1. The user's active request and constraints\n\
        2. Tool calls already made and the results that matter for the kept suffix\n\
        3. Files that were read, created, or modified (with paths and ranges)\n\
        4. Decisions, errors, and unresolved next steps\n\n\
        Be concise but preserve all actionable information. \
        Use bullet points. Include file paths verbatim.",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str("\n\nAdditional context: ");
        prompt.push_str(instructions);
    }
    prompt
}

/// Format raw compact output into a summary message.
#[must_use]
pub fn format_compact_summary(raw: &str) -> String {
    format_compact_summary_with_ledger(raw, "")
}

fn format_compact_summary_with_ledger(raw: &str, ledger: &str) -> String {
    let mut body = raw.trim().to_string();
    let ledger = ledger.trim();
    if !ledger.is_empty() {
        if !body.is_empty() {
            body.push_str("\n\n");
        }
        body.push_str("File operation ledger:\n");
        body.push_str(ledger);
    }
    format!(
        "<context_summary>\n\
        The following is a summary of the conversation so far:\n\n\
        {body}\n\
        </context_summary>"
    )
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
                ToolOutputProfile::FileRead {
                    path,
                    start_line,
                    end_line,
                    ..
                } => {
                    ledger.reads.insert(read_hint(&path, start_line, end_line));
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
    truncate_middle_chars(&old_text, char_budget)
}

fn message_summary_text(message: &Message) -> String {
    let role = match message.role() {
        Role::User => "User",
        Role::Assistant => "Assistant",
        Role::System => "System",
        Role::ToolResult => "ToolResult",
    };
    let text = if message.role() == Role::ToolResult {
        truncate_end_chars(&message.model_text(), TOOL_RESULT_SUMMARY_CHAR_LIMIT)
    } else {
        message.model_text()
    };
    format!("{role}: {text}")
}

fn truncate_end_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let omitted = "\n[... tool result truncated for compaction summary ...]";
    let keep_chars = max_chars.saturating_sub(omitted.chars().count());
    let mut truncated = text.chars().take(keep_chars).collect::<String>();
    truncated.push_str(omitted);
    truncated
}

fn truncate_middle_chars(text: &str, max_chars: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }

    let omitted = "\n[... old conversation omitted for compaction summary ...]\n";
    let omitted_chars = omitted.chars().count();
    if max_chars <= omitted_chars {
        return omitted.trim().to_string();
    }

    let keep_chars = max_chars - omitted_chars;
    let head_chars = keep_chars / 2;
    let tail_chars = keep_chars - head_chars;
    let head = text.chars().take(head_chars).collect::<String>();
    let tail = text
        .chars()
        .rev()
        .take(tail_chars)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<String>();
    format!("{head}{omitted}{tail}")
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

    if messages.is_empty() {
        return Ok(CompactResult {
            messages_before,
            messages_after: messages_before,
            tokens_before,
            tokens_after: tokens_before,
            strategy: ContextCompactionStrategy::LlmSummary,
            summary: String::new(),
            recent_start: 0,
            file_ledger: None,
        });
    }

    let split_idx = recent_messages_start_for_token_budget(messages, budget.recent_token_budget);
    let recent_tokens = estimate_messages_tokens(&messages[split_idx..]);
    if (split_idx <= context.compact_start || recent_tokens > budget.recent_token_budget)
        && let Some(split_turn_idx) =
            split_turn_recent_start_for_token_budget(messages, budget.recent_token_budget)
        && split_turn_idx > context.compact_start
    {
        let input = SummaryInput {
            provider,
            messages,
            model,
            budget,
            context: &context,
            custom_instructions,
        };
        return summarize_prefix(
            &input,
            split_turn_idx,
            ContextCompactionStrategy::SplitTurnLlmSummary,
        )
        .await;
    }

    if split_idx <= context.compact_start {
        return Ok(CompactResult {
            messages_before,
            messages_after: messages_before,
            tokens_before,
            tokens_after: tokens_before,
            strategy: ContextCompactionStrategy::LlmSummary,
            summary: String::new(),
            recent_start: 0,
            file_ledger: None,
        });
    }
    let input = SummaryInput {
        provider,
        messages,
        model,
        budget,
        context: &context,
        custom_instructions,
    };
    summarize_prefix(&input, split_idx, ContextCompactionStrategy::LlmSummary).await
}

struct SummaryInput<'a> {
    provider: &'a dyn Provider,
    messages: &'a [Message],
    model: &'a str,
    budget: CompactBudget,
    context: &'a CompactContext,
    custom_instructions: Option<&'a str>,
}

async fn summarize_prefix(
    input: &SummaryInput<'_>,
    split_idx: usize,
    strategy: ContextCompactionStrategy,
) -> Result<CompactResult> {
    let old_messages = &input.messages[input.context.compact_start..split_idx];
    let recent_messages = &input.messages[split_idx..];
    let ledger =
        merged_file_operation_ledger(input.context.previous_file_ledger.as_deref(), old_messages)?;
    let summary_text = match strategy {
        ContextCompactionStrategy::SplitTurnLlmSummary => {
            summarize_split_turn_prefix(input, split_idx).await?
        }
        ContextCompactionStrategy::LlmSummary => {
            let old_text = serialize_messages_for_summary(
                old_messages,
                input.budget.summary_input_char_budget,
            );
            complete_summary(
                input.provider,
                input.model,
                "conversation history",
                &old_text,
                input.context.previous_summary.as_deref(),
                &get_compact_prompt(input.custom_instructions),
                input.budget.summary_max_tokens,
            )
            .await?
        }
    };

    let formatted_summary = format_compact_summary_with_ledger(&summary_text, &ledger);
    let file_ledger = (!ledger.trim().is_empty()).then_some(ledger);
    let messages_after = 1 + recent_messages.len();
    let tokens_after = estimate_tokens(&formatted_summary)
        .saturating_add(estimate_messages_tokens(recent_messages));

    Ok(CompactResult {
        messages_before: input.messages.len(),
        messages_after,
        tokens_before: estimate_messages_tokens(input.messages),
        tokens_after,
        strategy,
        summary: formatted_summary,
        recent_start: split_idx,
        file_ledger,
    })
}

async fn summarize_split_turn_prefix(input: &SummaryInput<'_>, split_idx: usize) -> Result<String> {
    let compact_start = input.context.compact_start;
    let previous_summary = input.context.previous_summary.as_deref();
    let active_turn_start = input.messages[compact_start..split_idx]
        .iter()
        .rposition(|message| message.role() == Role::User)
        .map_or(compact_start, |index| compact_start + index);
    if previous_summary.is_none() && active_turn_start <= compact_start {
        let turn_text = serialize_messages_for_summary(
            &input.messages[compact_start..split_idx],
            input.budget.summary_input_char_budget,
        );
        return complete_summary(
            input.provider,
            input.model,
            "older prefix of the current turn",
            &turn_text,
            None,
            &get_split_turn_compact_prompt(input.custom_instructions),
            input.budget.summary_max_tokens,
        )
        .await;
    }

    if active_turn_start >= split_idx {
        let history_text = serialize_messages_for_summary(
            &input.messages[compact_start..split_idx],
            input.budget.summary_input_char_budget,
        );
        return complete_summary(
            input.provider,
            input.model,
            "conversation history",
            &history_text,
            previous_summary,
            &get_compact_prompt(input.custom_instructions),
            input.budget.summary_max_tokens,
        )
        .await;
    }

    let per_summary_max_tokens = (input.budget.summary_max_tokens / 2).max(128);
    let history_text = serialize_messages_for_summary(
        &input.messages[compact_start..active_turn_start],
        input.budget.summary_input_char_budget,
    );
    let turn_prefix_text = serialize_messages_for_summary(
        &input.messages[active_turn_start..split_idx],
        input.budget.summary_input_char_budget,
    );
    let history_summary = complete_summary(
        input.provider,
        input.model,
        "conversation history",
        &history_text,
        previous_summary,
        &get_compact_prompt(input.custom_instructions),
        per_summary_max_tokens,
    )
    .await?;
    let turn_summary = complete_summary(
        input.provider,
        input.model,
        "older prefix of the current turn",
        &turn_prefix_text,
        None,
        &get_split_turn_compact_prompt(input.custom_instructions),
        per_summary_max_tokens,
    )
    .await?;

    Ok(format!(
        "History summary:\n{}\n\n---\n\nTurn context (split turn):\n{}",
        history_summary.trim(),
        turn_summary.trim()
    ))
}

async fn complete_summary(
    provider: &dyn Provider,
    model: &str,
    history_label: &str,
    old_text: &str,
    previous_summary: Option<&str>,
    compact_prompt: &str,
    max_tokens: u32,
) -> Result<String> {
    let request_text =
        summary_request_text(history_label, old_text, previous_summary, compact_prompt);
    let request = cersei_provider::CompletionRequest {
        model: model.to_string(),
        messages: vec![Message::user(request_text)],
        system: Some("You are a conversation summarizer. Be concise and preserve all actionable information.".into()),
        tools: Vec::new(),
        max_tokens,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: cersei_provider::ProviderOptions::default(),
    };

    let stream = provider.complete(request).await?;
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
        return format!(
            "Update the existing summary using the new {history_label} segment.\n\n\
            <previous-summary>\n{previous_summary}\n</previous-summary>\n\n\
            <conversation>\n{old_text}\n</conversation>\n\n\
            Incorporate only new information from <conversation> while preserving still-relevant \
            information from <previous-summary>.\n\n\
            {compact_prompt}"
        );
    }

    format!("Here is the {history_label} to summarize:\n\n{old_text}\n\n{compact_prompt}")
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent, Usage};
    use std::sync::{Arc, Mutex};

    fn make_messages(n: usize) -> Vec<Message> {
        (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    Message::user(format!("User message {i}"))
                } else {
                    Message::assistant(format!("Assistant response {i} with some longer text to simulate real content that takes up tokens in the context window."))
                }
            })
            .collect()
    }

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
    fn token_budget_recent_slice_preserves_final_user_request() {
        let messages = make_messages(6);
        let start = recent_messages_start_for_token_budget(&messages, 0);

        assert_eq!(messages[start].role(), Role::User);
        assert!(start > 0);
    }

    #[test]
    fn token_budget_recent_slice_never_starts_at_tool_result() {
        let messages = vec![
            Message::user("inspect files"),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "open_1".to_string(),
                name: "open".to_string(),
                arguments: serde_json::json!({ "file_path": "src/lib.rs", "payload": "x".repeat(20_000) }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("open_1", "open", "ok", false),
            Message::user("latest request"),
        ];
        let budget = estimate_messages_tokens(&messages[2..]);

        let start = recent_messages_start_for_token_budget(&messages, budget);

        assert_eq!(start, 1);
        assert!(messages[start].has_tool_call());
    }

    #[test]
    fn summary_serializer_caps_tool_results() {
        let messages = vec![Message::tool_result(
            "call-1",
            "open",
            "x".repeat(TOOL_RESULT_SUMMARY_CHAR_LIMIT * 3),
            false,
        )];

        let serialized = serialize_messages_for_summary(&messages, usize::MAX);

        assert!(serialized.contains("ToolResult:"));
        assert!(serialized.contains("tool result truncated"));
        assert!(serialized.len() < TOOL_RESULT_SUMMARY_CHAR_LIMIT * 2);
    }

    #[test]
    fn split_turn_recent_slice_starts_at_safe_tool_call_batch() {
        let messages = vec![
            Message::user("inspect files"),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "old_open".to_string(),
                name: "open".to_string(),
                arguments: serde_json::json!({ "file_path": "src/old.rs" }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("old_open", "open", "old result ".repeat(100), false),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "latest_open".to_string(),
                name: "open".to_string(),
                arguments: serde_json::json!({ "file_path": "src/latest.rs" }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("latest_open", "open", "latest result ".repeat(100), false),
        ];

        let start = split_turn_recent_start_for_token_budget(&messages, 0)
            .expect("active turn should have a safe split boundary");

        assert_eq!(start, 3);
        assert_eq!(messages[start].role(), Role::Assistant);
        assert!(messages[start].has_tool_call());
        assert_eq!(messages[start + 1].role(), Role::ToolResult);
    }

    #[test]
    fn file_operation_ledger_uses_structured_tool_profiles() {
        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: "crates/read.rs".to_string(),
            anchors: None,
            start_line: Some(10),
            end_line: Some(20),
            total_lines: None,
            lines_returned: None,
            requested_offset: None,
            requested_limit: None,
        }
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
                "open",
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
            Message::user("<context_summary>OLD SUMMARY UNIQUE</context_summary>"),
            Message::user("new compacted history ".repeat(1_000)),
            Message::user("recent request"),
        ];

        let result = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                recent_token_budget: estimate_messages_tokens(&messages[2..]),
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
        assert!(requests[0].contains("Update the existing summary"));
        assert!(requests[0].contains("<previous-summary>"));
        assert!(requests[0].contains("OLD SUMMARY UNIQUE"));
        assert!(requests[0].contains("<conversation>"));
        assert!(requests[0].contains("new compacted history"));
        assert!(
            !text_between(&requests[0], "<conversation>", "</conversation>")
                .contains("OLD SUMMARY UNIQUE")
        );
        assert_eq!(result.recent_start, 2);
    }

    #[tokio::test]
    async fn split_turn_repeated_compaction_uses_previous_summary_only_for_history() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user("<context_summary>OLD SUMMARY UNIQUE</context_summary>"),
            Message::user("inspect current implementation"),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "old_read".to_string(),
                name: "open".to_string(),
                arguments: serde_json::json!({ "file_path": "src/old.rs" }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("old_read", "open", "old result ".repeat(1_000), false),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "latest_read".to_string(),
                name: "open".to_string(),
                arguments: serde_json::json!({ "file_path": "src/latest.rs" }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result("latest_read", "open", "latest result ".repeat(1_000), false),
        ];

        let result = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                recent_token_budget: 0,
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
        .expect("split-turn repeated compaction should summarize");

        let requests = provider.requests();
        assert_eq!(
            result.strategy,
            ContextCompactionStrategy::SplitTurnLlmSummary
        );
        assert_eq!(requests.len(), 2);
        assert!(requests[0].contains("<previous-summary>"));
        assert!(requests[0].contains("OLD SUMMARY UNIQUE"));
        assert!(!requests[1].contains("<previous-summary>"));
        assert!(!requests[1].contains("OLD SUMMARY UNIQUE"));
    }

    #[tokio::test]
    async fn malformed_previous_file_ledger_fails_strictly() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user("<context_summary>old summary</context_summary>"),
            Message::user("new compacted history ".repeat(1_000)),
            Message::user("recent request"),
        ];

        let error = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                recent_token_budget: estimate_messages_tokens(&messages[2..]),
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
            Message::user("<context_summary>old summary</context_summary>"),
            Message::user("recent request"),
        ];

        let error = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                recent_token_budget: u64::MAX,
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
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens("hello world"), 2); // 11 chars / 4
        assert_eq!(estimate_tokens(""), 0);
        assert!(estimate_tokens(&"x".repeat(1000)) > 200);
    }

    #[test]
    fn test_compact_prompt_with_instructions() {
        let prompt = get_compact_prompt(Some("Focus on API changes"));
        assert!(prompt.contains("Focus on API changes"));
        assert!(prompt.contains("Summarize"));
    }

    #[test]
    fn test_format_compact_summary() {
        let summary = format_compact_summary("- Did X\n- Did Y");
        assert!(summary.contains("<context_summary>"));
        assert!(summary.contains("- Did X"));
    }

    #[test]
    fn test_calculate_messages_to_keep_index() {
        let messages = make_messages(20);
        let idx = calculate_messages_to_keep_index(&messages, 100);
        assert!(idx > 0);
        assert!(idx < 20);
    }

    #[test]
    fn test_messages_to_keep_all_fit() {
        let messages = make_messages(3);
        let idx = calculate_messages_to_keep_index(&messages, 100_000);
        assert_eq!(idx, 0); // keep all
    }
}
