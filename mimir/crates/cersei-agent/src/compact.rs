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
    pub replacement_messages: Vec<Message>,
    pub retained_message_count: usize,
    pub retained_token_estimate: u64,
    pub file_ledger: Option<String>,
}

/// Prior compaction context for repeated summarization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactContext {
    pub compact_start: usize,
    pub previous_summary: Option<String>,
    pub previous_retained_user_context: Vec<Message>,
    pub previous_file_ledger: Option<String>,
}

/// Budgets used when building a compaction summary.
#[derive(Debug, Clone, Copy)]
pub struct CompactBudget {
    pub retained_user_context_token_budget: u64,
    pub summary_input_char_budget: usize,
    pub summary_max_tokens: u32,
    pub min_tokens_saved: u64,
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
const PREVIOUS_RETAINED_USER_CONTEXT_HEADER: &str = "[PREVIOUS_RETAINED_USER_CONTEXT]";
const NEW_SEGMENT_HEADER_PREFIX: &str = "[NEW_SEGMENT:";
const RETAINED_USER_CONTEXT_OMISSION: &str =
    "\n[... retained user context omitted during compaction ...]\n";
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
        The resulting structured summary plus a small separately-retained set of user-origin \
        messages will be the only historical context after compaction. Do not rely on raw \
        assistant turns, tool calls, tool results, shell output, or a preserved conversation \
        tail surviving after this summary.\n\n",
    );
    push_structured_summary_contract(&mut prompt);
    prompt.push_str(
        "\nRepeated compaction: if the input includes an earlier compressed summary or retained \
        user context, treat those as already-compressed continuation context. Preserve \
        still-relevant facts, remove stale facts, and incorporate only new facts from the new \
        segment.",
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
        the next agent to reopen displayed file parts unless verification or new edits require it.\n\
        - For commands, always enclose exact command text in backticks and summarize only the \
        observed result. For failed tests, list failing tests and the visible failure reason. For \
        installs or scripts, state success or failure plus useful version or error details.\n\
        - Summarize changes only from available tool output, file evidence, or diff evidence. Do \
        not invent unstated edits.\n\
        - Keep open questions, blockers, and the next concrete action explicit.\n\
        - Prefer compact generalizations over transcript detail; raw context outside the retained \
        user messages will be discarded after compaction.\n\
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

/// Select bounded user-origin context to replay before a checkpoint summary.
#[must_use]
pub fn retained_user_context_messages(messages: &[Message], token_budget: u64) -> Vec<Message> {
    if token_budget == 0 {
        return Vec::new();
    }

    let mut selected = Vec::new();
    let mut remaining_tokens = token_budget;
    for message in messages
        .iter()
        .rev()
        .filter(|message| is_retainable_user_context(message))
    {
        let text = message.model_text();
        if text.trim().is_empty() {
            continue;
        }

        let message_tokens = estimate_tokens(&text).max(1);
        if message_tokens <= remaining_tokens {
            selected.push(Message::user(text));
            remaining_tokens = remaining_tokens.saturating_sub(message_tokens);
            continue;
        }

        let marker_tokens = estimate_tokens(RETAINED_USER_CONTEXT_OMISSION).max(1);
        if remaining_tokens >= marker_tokens {
            let truncated = truncate_user_context_to_tokens(&text, remaining_tokens);
            if !truncated.trim().is_empty() {
                selected.push(Message::user(truncated));
            }
        }
        break;
    }

    selected.reverse();
    selected
}

fn is_retainable_user_context(message: &Message) -> bool {
    message.role() == Role::User && !is_checkpoint_summary(&message.model_text())
}

fn truncate_user_context_to_tokens(text: &str, token_budget: u64) -> String {
    let max_chars = tokens_to_chars(token_budget);
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }

    let marker_chars = RETAINED_USER_CONTEXT_OMISSION.chars().count();
    if max_chars <= marker_chars {
        return RETAINED_USER_CONTEXT_OMISSION.trim().to_string();
    }

    let keep_chars = max_chars - marker_chars;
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
    format!("{head}{RETAINED_USER_CONTEXT_OMISSION}{tail}")
}

fn tokens_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(4)).unwrap_or(usize::MAX)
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
        return Ok(CompactResult {
            messages_before,
            messages_after: messages_before,
            tokens_before,
            tokens_after: tokens_before,
            strategy: ContextCompactionStrategy::LlmSummary,
            summary: String::new(),
            replacement_messages: Vec::new(),
            retained_message_count: 0,
            retained_token_estimate: 0,
            file_ledger: None,
        });
    }

    let compactable_messages = &messages[context.compact_start..];
    let ledger = merged_file_operation_ledger(
        context.previous_file_ledger.as_deref(),
        compactable_messages,
    )?;
    let old_text =
        serialize_messages_for_summary(compactable_messages, budget.summary_input_char_budget);
    let compact_prompt = get_compact_prompt(custom_instructions);
    let summary_text = complete_summary(SummaryCompletion {
        provider,
        model,
        history_label: "conversation history",
        old_text: &old_text,
        previous_summary: context.previous_summary.as_deref(),
        previous_retained_user_context: &context.previous_retained_user_context,
        compact_prompt: &compact_prompt,
        max_tokens: budget.summary_max_tokens,
    })
    .await?;
    if summary_text.trim().is_empty() {
        return Ok(CompactResult {
            messages_before,
            messages_after: messages_before,
            tokens_before,
            tokens_after: tokens_before,
            strategy: ContextCompactionStrategy::LlmSummary,
            summary: String::new(),
            replacement_messages: Vec::new(),
            retained_message_count: 0,
            retained_token_estimate: 0,
            file_ledger: None,
        });
    }

    let formatted_summary = format_compact_summary_with_ledger(&summary_text, &ledger);
    let retained_user_context =
        retained_user_context_messages(messages, budget.retained_user_context_token_budget);
    let retained_token_estimate = estimate_messages_tokens(&retained_user_context);
    let retained_message_count = retained_user_context.len();
    let mut replacement_messages = retained_user_context;
    replacement_messages.push(Message::user(&formatted_summary));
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
        retained_message_count,
        retained_token_estimate,
        file_ledger,
    })
}

struct SummaryCompletion<'a> {
    provider: &'a dyn Provider,
    model: &'a str,
    history_label: &'a str,
    old_text: &'a str,
    previous_summary: Option<&'a str>,
    previous_retained_user_context: &'a [Message],
    compact_prompt: &'a str,
    max_tokens: u32,
}

async fn complete_summary(input: SummaryCompletion<'_>) -> Result<String> {
    let request_text = summary_request_text(
        input.history_label,
        input.old_text,
        input.previous_summary,
        input.previous_retained_user_context,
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
    previous_retained_user_context: &[Message],
    compact_prompt: &str,
) -> String {
    if let Some(previous_summary) = previous_summary {
        let previous_summary = checkpoint_summary_body(previous_summary);
        let previous_retained =
            serialize_messages_for_summary(previous_retained_user_context, usize::MAX);
        let new_segment_header = format!("{NEW_SEGMENT_HEADER_PREFIX} {history_label}]");
        return format!(
            "Update the existing already-compressed continuation summary using the new \
            {history_label} segment.\n\n\
            {PREVIOUS_SUMMARY_HEADER}\n{previous_summary}\n\n\
            {PREVIOUS_RETAINED_USER_CONTEXT_HEADER}\n{previous_retained}\n\n\
            {new_segment_header}\n{old_text}\n\n\
            Preserve still-relevant facts from {PREVIOUS_SUMMARY_HEADER} and \
            {PREVIOUS_RETAINED_USER_CONTEXT_HEADER}. Remove stale facts. Incorporate only new \
            information from {new_segment_header}; do not resummarize the previous summary as if \
            it were raw transcript and do not stack older summaries.\n\n\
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
    fn retained_user_context_selects_newest_users_chronologically() {
        let messages = vec![
            Message::user("old request ".repeat(200)),
            Message::assistant("old answer"),
            Message::user("middle request"),
            Message::user("latest request"),
        ];

        let retained = retained_user_context_messages(&messages, 8);

        assert_eq!(
            retained
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            ["middle request", "latest request"]
        );
    }

    #[test]
    fn retained_user_context_excludes_checkpoint_summaries() {
        let checkpoint = format_compact_summary("old summary");
        let messages = vec![
            Message::user("old request"),
            Message::user(checkpoint),
            Message::user("latest request"),
        ];

        let retained = retained_user_context_messages(&messages, 1_000);

        assert_eq!(retained.len(), 2);
        assert_eq!(retained[0].display_text(), "old request");
        assert_eq!(retained[1].display_text(), "latest request");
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
            Message::user(format!("{HISTORY_PROCESSOR_INTRO}\n\nOLD SUMMARY UNIQUE")),
            Message::user("new compacted history ".repeat(1_000)),
            Message::user("recent request"),
        ];

        let result = compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                retained_user_context_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
                min_tokens_saved: 1,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("OLD SUMMARY UNIQUE".to_string()),
                previous_retained_user_context: vec![Message::user("previous retained request")],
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
        assert!(requests[0].contains(PREVIOUS_RETAINED_USER_CONTEXT_HEADER));
        assert!(requests[0].contains("previous retained request"));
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
            matches!(result.replacement_messages.last(), Some(message) if is_checkpoint_summary(&message.model_text()))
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
                retained_user_context_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
                min_tokens_saved: 1,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("old summary".to_string()),
                previous_retained_user_context: Vec::new(),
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
                retained_user_context_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
                min_tokens_saved: 1,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some("old summary".to_string()),
                previous_retained_user_context: Vec::new(),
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
        assert!(prompt.contains(HISTORY_PROCESSOR_INTRO));
        for heading in REQUIRED_SUMMARY_HEADINGS {
            assert!(prompt.contains(heading));
        }
        assert!(prompt.contains("always enclose exact command text in backticks"));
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
