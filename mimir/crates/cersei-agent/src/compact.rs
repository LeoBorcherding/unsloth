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

// ─── Constants ───────────────────────────────────────────────────────────────

/// Characters from a single tool result to include in summary input.
pub const TOOL_RESULT_SUMMARY_CHAR_LIMIT: usize = 2_000;
/// Warning threshold (80% of context window).
pub const WARNING_PCT: f64 = 0.80;
/// Critical threshold (95% of context window).
pub const CRITICAL_PCT: f64 = 0.95;

// ─── Types ───────────────────────────────────────────────────────────────────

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
    pub kept_start: Option<usize>,
    pub kept_message_count: usize,
    pub kept_token_estimate: u64,
    pub file_ledger: Option<String>,
    pub reason: Option<ContextCompactionReason>,
}

/// Result of summarizing an abandoned session branch.
#[derive(Debug, Clone)]
pub struct BranchSummaryResult {
    pub summary: String,
    pub message_count: usize,
    pub token_estimate: u64,
    pub file_ledger: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompactPolicy {
    #[default]
    AutoStrict,
    ManualCheckpoint,
}

/// Prior compaction context for repeated summarization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactContext {
    pub compact_start: usize,
    pub previous_summary: Option<String>,
    pub previous_file_ledger: Option<String>,
    pub policy: CompactPolicy,
}

/// Budgets used when building a compaction summary.
#[derive(Debug, Clone, Copy)]
pub struct CompactBudget {
    pub kept_suffix_token_budget: u64,
    pub summary_input_char_budget: usize,
    pub summary_max_tokens: u32,
}

struct PreparedCompaction<'a> {
    kept_start: Option<usize>,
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

/// Returns why an empty compaction result could not compact.
#[must_use]
pub const fn empty_compaction_reason() -> ContextCompactionReason {
    ContextCompactionReason::NoSafeCompletedHistory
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
        - Preserve verbatim file paths, symbols, line ranges, and latest-known file/code state \
        only for source spans visible in the supplied history segment. If tool output says source \
        was previewed, hidden, or omitted, summarize only the visible spans and explicit reread \
        instructions; do not claim omitted ranges were inspected. Fully displayed code spans \
        reflect the latest known version after all observed changes.\n\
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
    compact_conversation_with_summary_messages(
        provider,
        messages,
        messages,
        model,
        budget,
        context,
        custom_instructions,
    )
    .await
}

/// Compact the conversation, summarizing context-framed messages.
///
/// The persisted messages remain the mutation target; `summary_messages` are
/// only the provider-visible view used as summary input.
pub(crate) async fn compact_conversation_with_summary_messages(
    provider: &dyn Provider,
    persisted_messages: &[Message],
    summary_messages: &[Message],
    model: &str,
    budget: CompactBudget,
    context: CompactContext,
    custom_instructions: Option<&str>,
) -> Result<CompactResult> {
    if context.compact_start > persisted_messages.len()
        || context.compact_start > summary_messages.len()
    {
        return Err(cersei_types::CerseiError::Config(format!(
            "Compaction start {} exceeds message count {}/{}",
            context.compact_start,
            persisted_messages.len(),
            summary_messages.len()
        )));
    }
    if let Some(previous_file_ledger) = context.previous_file_ledger.as_deref() {
        FileOperationLedger::from_rendered(previous_file_ledger)?;
    }

    let messages_before = persisted_messages.len();
    let tokens_before = estimate_messages_tokens(summary_messages);

    if persisted_messages.is_empty()
        || summary_messages.is_empty()
        || context.compact_start >= persisted_messages.len()
        || context.compact_start >= summary_messages.len()
    {
        return Ok(empty_compaction_result(
            messages_before,
            tokens_before,
            ContextCompactionReason::NothingNew,
        ));
    }

    let prepared_summary =
        match prepare_compaction_with_policy(summary_messages, &context, &budget, context.policy) {
            Ok(prepared) => prepared,
            Err(reason) => {
                return Ok(empty_compaction_result(
                    messages_before,
                    tokens_before,
                    reason,
                ));
            }
        };
    let kept_start = match prepared_summary.kept_start {
        Some(index) => index.min(persisted_messages.len()),
        None => persisted_messages.len(),
    };
    let compact_start = context.compact_start.min(kept_start);

    let ledger = merged_file_operation_ledger(
        context.previous_file_ledger.as_deref(),
        &persisted_messages[compact_start..kept_start],
    )?;
    let old_text = serialize_messages_for_summary(
        prepared_summary.compactable_messages,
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
        return Ok(empty_compaction_result(
            messages_before,
            tokens_before,
            ContextCompactionReason::SummaryModelFailed,
        ));
    }

    let formatted_summary = format_compact_summary_with_ledger(&summary_text, &ledger);
    let kept_token_estimate = estimate_messages_tokens(prepared_summary.kept_suffix);
    let kept_message_count = prepared_summary
        .kept_start
        .map_or(0, |_| persisted_messages.len().saturating_sub(kept_start));
    let replacement = replacement_messages(&formatted_summary, &persisted_messages[kept_start..]);
    let framed_replacement_messages =
        replacement_messages(&formatted_summary, prepared_summary.kept_suffix);
    let tokens_after = estimate_messages_tokens(&framed_replacement_messages);
    let file_ledger = (!ledger.trim().is_empty()).then_some(ledger);

    Ok(CompactResult {
        messages_before,
        messages_after: replacement.len(),
        tokens_before,
        tokens_after,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: formatted_summary,
        replacement_messages: replacement,
        kept_start: prepared_summary.kept_start.map(|_| kept_start),
        kept_message_count,
        kept_token_estimate,
        file_ledger,
        reason: None,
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
        kept_start: Some(kept_start),
        compactable_messages: &messages[context.compact_start..kept_start],
        kept_suffix: &messages[kept_start..],
    })
}

fn prepare_compaction_with_policy<'a>(
    messages: &'a [Message],
    context: &CompactContext,
    budget: &CompactBudget,
    policy: CompactPolicy,
) -> std::result::Result<PreparedCompaction<'a>, ContextCompactionReason> {
    let segment = compactable_segment(messages, context)?;
    if only_active_or_pending_turn(segment) {
        return Err(ContextCompactionReason::ActiveTurnOnly);
    }
    if has_incomplete_tool_protocol_tail(segment) {
        return Err(ContextCompactionReason::NoSafeCompletedHistory);
    }
    if let Some(prepared) = prepare_compaction(messages, context, budget) {
        return Ok(prepared);
    }
    match policy {
        CompactPolicy::AutoStrict => Err(ContextCompactionReason::NoSafeCompletedHistory),
        CompactPolicy::ManualCheckpoint => Ok(PreparedCompaction {
            kept_start: None,
            compactable_messages: segment,
            kept_suffix: &[],
        }),
    }
}

fn compactable_segment<'a>(
    messages: &'a [Message],
    context: &CompactContext,
) -> std::result::Result<&'a [Message], ContextCompactionReason> {
    if messages.is_empty() || context.compact_start >= messages.len() {
        return Err(ContextCompactionReason::NothingNew);
    }
    Ok(&messages[context.compact_start..])
}

fn only_active_or_pending_turn(messages: &[Message]) -> bool {
    matches!(messages, [message] if message.role() == Role::User)
}

fn has_incomplete_tool_protocol_tail(messages: &[Message]) -> bool {
    let mut pending = BTreeSet::new();
    for message in messages {
        for block in message.get_tool_call_blocks() {
            if let ContentBlock::ToolCall { id, .. } = block {
                pending.insert(id.as_str());
            }
        }
        if let Some(result) = message.as_tool_result() {
            pending.remove(result.tool_call_id.as_str());
        }
    }
    !pending.is_empty()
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

fn empty_compaction_result(
    messages_before: usize,
    tokens_before: u64,
    reason: ContextCompactionReason,
) -> CompactResult {
    CompactResult {
        messages_before,
        messages_after: messages_before,
        tokens_before,
        tokens_after: tokens_before,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: String::new(),
        replacement_messages: Vec::new(),
        kept_start: None,
        kept_message_count: 0,
        kept_token_estimate: 0,
        file_ledger: None,
        reason: Some(reason),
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

    #[tokio::test]
    async fn auto_strict_requires_safe_suffix() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format_compact_summary("previous summary")),
            Message::assistant("completed answer after checkpoint ".repeat(200)),
        ];

        let result = compact_conversation_with_summary_messages(
            &provider,
            &messages,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_ledger: None,
                policy: CompactPolicy::AutoStrict,
            },
            None,
        )
        .await
        .expect("strict compaction should return a skip result");

        assert_eq!(provider.requests().len(), 0);
        assert!(result.summary.is_empty());
        assert_eq!(
            result.reason,
            Some(ContextCompactionReason::NoSafeCompletedHistory)
        );
    }

    #[tokio::test]
    async fn manual_checkpoint_allows_summary_only_without_suffix() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format_compact_summary("previous summary")),
            Message::assistant("completed answer after checkpoint ".repeat(200)),
        ];

        let result = compact_conversation_with_summary_messages(
            &provider,
            &messages,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_ledger: None,
                policy: CompactPolicy::ManualCheckpoint,
            },
            None,
        )
        .await
        .expect("manual compaction should summarize completed no-suffix history");

        assert_eq!(provider.requests().len(), 1);
        assert_eq!(result.kept_start, None);
        assert_eq!(result.kept_message_count, 0);
        assert_eq!(result.replacement_messages.len(), 1);
        assert!(!result.summary.is_empty());
    }

    #[tokio::test]
    async fn manual_checkpoint_skips_pending_user_turn() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format_compact_summary("previous summary")),
            Message::user("active request"),
        ];

        let result = compact_conversation_with_summary_messages(
            &provider,
            &messages,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_ledger: None,
                policy: CompactPolicy::ManualCheckpoint,
            },
            None,
        )
        .await
        .expect("pending user turn should produce a skip result");

        assert_eq!(provider.requests().len(), 0);
        assert_eq!(result.reason, Some(ContextCompactionReason::ActiveTurnOnly));
    }

    #[tokio::test]
    async fn manual_checkpoint_skips_incomplete_tool_tail() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user(format_compact_summary("previous summary")),
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "read".to_string(),
                arguments: serde_json::Value::Null,
                provider_data: serde_json::Value::Null,
            }]),
        ];

        let result = compact_conversation_with_summary_messages(
            &provider,
            &messages,
            &messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1_000,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_ledger: None,
                policy: CompactPolicy::ManualCheckpoint,
            },
            None,
        )
        .await
        .expect("incomplete tool tail should produce a skip result");

        assert_eq!(provider.requests().len(), 0);
        assert_eq!(
            result.reason,
            Some(ContextCompactionReason::NoSafeCompletedHistory)
        );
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
                ..Default::default()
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
    async fn compaction_summary_uses_framed_messages_not_raw_history() {
        let provider = CapturingProvider::default();
        let raw_messages = vec![
            Message::user("please inspect the file"),
            Message::tool_result(
                "read-1",
                cersei_tools::tool_names::READ_FILE,
                "VISIBLE PREVIEW\nHIDDEN_SENTINEL_FULL_SOURCE",
                false,
            ),
            Message::user("recent request"),
        ];
        let framed_messages = vec![
            raw_messages[0].clone(),
            Message::tool_result(
                "read-1",
                cersei_tools::tool_names::READ_FILE,
                "VISIBLE PREVIEW\n[... source omitted for context ...]",
                false,
            ),
            raw_messages[2].clone(),
        ];

        compact_conversation_with_summary_messages(
            &provider,
            &raw_messages,
            &framed_messages,
            "model",
            CompactBudget {
                kept_suffix_token_budget: 1,
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext::default(),
            None,
        )
        .await
        .expect("compaction should summarize framed messages");

        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("VISIBLE PREVIEW"));
        assert!(requests[0].contains("source omitted for context"));
        assert!(!requests[0].contains("HIDDEN_SENTINEL_FULL_SOURCE"));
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
                ..Default::default()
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
                ..Default::default()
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
