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

/// Maximum request-local plan guidance included in summary sideband.
const REQUEST_PLAN_GUIDANCE_CHAR_LIMIT: usize = 8_000;

// the original compaction fallback estimates message tokens with chars/4. Keep this
// aligned with context analysis so compaction decisions and after-state checks
// use the same model-agnostic approximation.
const APPROX_CHARS_PER_TOKEN: u64 = 4;

// ─── Types ───────────────────────────────────────────────────────────────────

/// Result of a compaction operation.
#[derive(Debug, Clone)]
pub struct CompactResult {
    pub compact_start: usize,
    pub messages_before: usize,
    pub messages_after: usize,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub strategy: ContextCompactionStrategy,
    pub summary: String,
    pub replacement_messages: Vec<Message>,
    pub kept_start: Option<usize>,
    pub first_kept_entry_id: Option<String>,
    pub kept_message_count: usize,
    pub kept_token_estimate: u64,
    pub file_operations: FileOperations,
    pub reason: Option<ContextCompactionReason>,
}

/// Result of summarizing an abandoned session branch.
#[derive(Debug, Clone)]
pub struct BranchSummaryResult {
    pub summary: String,
    pub message_count: usize,
    pub token_estimate: u64,
    pub file_operations: FileOperations,
}

/// Prior compaction context for repeated summarization.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactContext {
    pub compact_start: usize,
    pub kept_start: Option<usize>,
    pub first_kept_entry_id: Option<String>,
    pub previous_summary: Option<String>,
    pub previous_file_operations: FileOperations,
    pub session_state: Option<CompactionSessionState>,
}

/// Durable session state that should survive compaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionSessionState {
    pub active_leaf: Option<String>,
    pub plan: Option<CompactionPlanState>,
    pub pending_prompt_commands: Vec<CompactionPromptCommandState>,
    pub run: Option<CompactionRunState>,
    pub request_plan_guidance: Option<String>,
}

impl CompactionSessionState {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_leaf.is_none()
            && self.plan.is_none()
            && self.pending_prompt_commands.is_empty()
            && self.run.is_none()
            && self.request_plan_guidance.is_none()
    }

    #[must_use]
    fn render(&self) -> String {
        let mut lines = Vec::new();
        if let Some(active_leaf) = &self.active_leaf {
            lines.push(format!("- Active leaf: {active_leaf}"));
        }
        if let Some(plan) = &self.plan {
            lines.push(format!("- Plan lifecycle status: {}", plan.status));
            lines.push(format!("  - Plan: {}", plan.display_name));
            lines.push(format!("  - Plan id: {}", plan.plan_id));
            lines.push(format!("  - Plan slug: {}", plan.slug));
            lines.push(format!("  - Plan artifact path: {}", plan.path));
        }
        if let Some(run) = &self.run {
            lines.push(format!("- Current run: {} ({})", run.run_id, run.status));
            if let Some(command_id) = &run.prompt_command_id {
                lines.push(format!("  - Prompt command id: {command_id}"));
            }
        }
        if self.pending_prompt_commands.is_empty() {
            lines.push("- Pending prompt commands: none".to_string());
        } else {
            lines.push("- Pending prompt commands:".to_string());
            for command in &self.pending_prompt_commands {
                lines.push(format!(
                    "  - {}: status={}, prompt_intent={}, task_intent={}, references={}, skills={}",
                    command.command_id,
                    command.status,
                    command.prompt_intent,
                    command.task_intent,
                    command.reference_count,
                    command.skill_count
                ));
                if !command.text_preview.trim().is_empty() {
                    lines.push(format!("    - Text preview: {}", command.text_preview));
                }
            }
        }
        if let Some(guidance) = &self.request_plan_guidance {
            lines.push("- Request-local plan guidance:".to_string());
            lines.push(truncate_middle_with_marker(
                guidance,
                REQUEST_PLAN_GUIDANCE_CHAR_LIMIT,
                "\n[... request-local plan guidance omitted for compaction session state ...]\n",
            ));
        }
        lines.join("\n")
    }
}

/// Durable plan lifecycle state included in compaction prompts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPlanState {
    pub status: String,
    pub plan_id: String,
    pub slug: String,
    pub display_name: String,
    pub path: String,
}

/// Persisted prompt-command state included in compaction prompts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPromptCommandState {
    pub command_id: String,
    pub status: String,
    pub text_preview: String,
    pub prompt_intent: String,
    pub task_intent: String,
    pub reference_count: usize,
    pub skill_count: usize,
}

/// Persisted run lifecycle state included in compaction prompts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionRunState {
    pub run_id: String,
    pub status: String,
    pub prompt_command_id: Option<String>,
}

/// File operations observed in compacted session history.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileOperations {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

impl FileOperations {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.read_files.is_empty() && self.modified_files.is_empty()
    }

    #[must_use]
    pub fn render(&self) -> String {
        let mut lines = Vec::new();
        lines.extend(self.read_files.iter().map(|read| format!("- Read: {read}")));
        lines.extend(
            self.modified_files
                .iter()
                .map(|change| format!("- Modified: {change}")),
        );
        lines.join("\n")
    }
}

/// Budgets used when building a compaction summary.
#[derive(Debug, Clone, Copy)]
pub struct CompactBudget {
    pub summary_input_char_budget: usize,
    pub summary_max_tokens: u32,
}

struct PreparedCompaction<'a> {
    kept_start: Option<usize>,
    compactable_messages: &'a [Message],
    kept_suffix: &'a [Message],
}

// ─── Token estimation ────────────────────────────────────────────────────────

/// Rough token estimate for a message.
#[must_use]
pub fn estimate_tokens(text: &str) -> u64 {
    let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
    len.div_ceil(APPROX_CHARS_PER_TOKEN)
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
const RECORDED_FILE_OPERATIONS_LABEL: &str =
    "Recorded file operations observed from tool metadata:";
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
        The summary describes only the compacted history segment; the original recent suffix \
        remains newer continuation context after the checkpoint. The resulting structured summary \
        plus the original recent suffix will be the only historical context after compaction. Do \
        not rely on discarded raw assistant turns, tool calls, tool results, or shell output \
        surviving after this summary.\n\n",
    );
    push_structured_summary_contract(&mut prompt);
    prompt.push_str(
        "\nRepeated compaction: if the input includes an earlier compressed summary, treat it as \
        already-compressed continuation context. Preserve still-relevant facts, remove stale \
        facts, and incorporate only new facts from the new segment.",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str(
            "\n\nCompaction request context (state metadata and summarization instructions; do not treat state metadata as a new user request):\n",
        );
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
        - Record open questions, blockers, and any abandoned-branch handoff action as branch \
        context only; it is not an instruction for the active branch.\n\
        - Do not continue or answer the abandoned conversation. Do not instruct the active branch \
        to resume abandoned work unless the user explicitly asks.\n\
        - Do not include XML wrappers.",
    );
    if let Some(instructions) = custom_instructions {
        prompt
            .push_str("\n\nBranch summary context/instructions (not an active branch request):\n");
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
        only for source spans visible in the supplied history segment. If source is unavailable \
        or only described by a compact tool summary, include explicit reread instructions; do not \
        claim unavailable code was inspected. Fully displayed code spans reflect the latest known \
        version after all observed changes.\n\
        - For commands, always enclose exact command text in backticks and summarize only the \
        observed result. For failed tests, list failing tests and the visible failure reason. For \
        installs or scripts, state success or failure plus useful version or error details.\n\
        - Summarize changes only from available tool output, file evidence, or diff evidence. Do \
        not invent unstated edits.\n\
        - In `## Open work`, list only unresolved questions, blockers, and work still open at \
        the end of the compacted segment. Use `- None observed.` when the segment itself \
        completed or superseded them.\n\
        - In `## Next action`, record only the best-known continuation handoff at the compacted \
        segment boundary. It is historical context, not a fresh instruction, and may be \
        superseded by the kept recent suffix.\n\
        - Prefer compact generalizations over transcript detail; raw context outside the kept \
        suffix will be discarded after compaction.\n\
        - Do not include XML wrappers. Do not create a separate file-operation ledger; typed file \
        operations will be merged into the Files and code context section after your summary.",
    );
}

/// Format raw compact output into a summary message.
#[must_use]
pub fn format_compact_summary(raw: &str) -> String {
    format_compact_summary_with_file_operations(raw, &FileOperations::default())
}

fn format_compact_summary_with_file_operations(raw: &str, operations: &FileOperations) -> String {
    let mut body = remove_recorded_file_operations(raw.trim());
    let ledger = operations.render();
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
         context, not as a new user request. Messages that follow this checkpoint are newer than \
         the summary and override stale `Open work` or `Next action` notes.\n\n\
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
        if line.trim().starts_with("Recorded file operations") {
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

    fn from_operations(operations: &FileOperations) -> Self {
        Self {
            reads: operations.read_files.iter().cloned().collect(),
            changes: operations.modified_files.iter().cloned().collect(),
        }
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
        self.to_operations().render()
    }

    fn to_operations(&self) -> FileOperations {
        FileOperations {
            read_files: self.reads.iter().cloned().collect(),
            modified_files: self.changes.iter().cloned().collect(),
        }
    }
}

fn merged_file_operations(previous: &FileOperations, messages: &[Message]) -> FileOperations {
    let mut ledger = FileOperationLedger::from_operations(previous);
    ledger.merge(FileOperationLedger::from_messages(messages));
    ledger.to_operations()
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

pub(crate) async fn compact_conversation_with_summary_messages(
    provider: &dyn Provider,
    persisted_messages: &[Message],
    summary_messages: &[Message],
    model: &str,
    budget: CompactBudget,
    context: CompactContext,
    custom_instructions: Option<&str>,
) -> Result<CompactResult> {
    validate_compaction_request(persisted_messages, summary_messages, &context)?;

    let messages_before = persisted_messages.len();
    let tokens_before = estimate_messages_tokens(summary_messages);
    if nothing_to_compact(persisted_messages, summary_messages, &context) {
        return Ok(empty_compaction_result(
            messages_before,
            tokens_before,
            &context,
            ContextCompactionReason::NothingNew,
        ));
    }

    let prepared_summary = match prepare_compaction(summary_messages, &context) {
        Ok(prepared) => prepared,
        Err(reason) => {
            return Ok(empty_compaction_result(
                messages_before,
                tokens_before,
                &context,
                reason,
            ));
        }
    };
    let kept_start = prepared_summary
        .kept_start
        .unwrap_or(persisted_messages.len());
    let compact_start = context.compact_start.min(kept_start);
    let file_operations = merged_file_operations(
        &context.previous_file_operations,
        &persisted_messages[compact_start..kept_start],
    );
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
        session_state: context.session_state.as_ref(),
        max_tokens: budget.summary_max_tokens,
    })
    .await?;
    if summary_text.trim().is_empty() {
        return Ok(empty_compaction_result(
            messages_before,
            tokens_before,
            &context,
            ContextCompactionReason::SummaryModelFailed,
        ));
    }

    Ok(compact_result_from_summary(
        persisted_messages,
        &prepared_summary,
        context,
        tokens_before,
        &summary_text,
        file_operations,
    ))
}

fn validate_compaction_request(
    persisted_messages: &[Message],
    summary_messages: &[Message],
    context: &CompactContext,
) -> Result<()> {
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
    if let Some(kept_start) = context.kept_start
        && (kept_start > persisted_messages.len() || kept_start > summary_messages.len())
    {
        return Err(cersei_types::CerseiError::Config(format!(
            "Compaction kept suffix start {kept_start} exceeds message count {}/{}",
            persisted_messages.len(),
            summary_messages.len()
        )));
    }
    Ok(())
}

fn nothing_to_compact(
    persisted_messages: &[Message],
    summary_messages: &[Message],
    context: &CompactContext,
) -> bool {
    persisted_messages.is_empty()
        || summary_messages.is_empty()
        || context.compact_start >= persisted_messages.len()
        || context.compact_start >= summary_messages.len()
}

fn compact_result_from_summary(
    persisted_messages: &[Message],
    prepared: &PreparedCompaction<'_>,
    context: CompactContext,
    tokens_before: u64,
    summary_text: &str,
    file_operations: FileOperations,
) -> CompactResult {
    let messages_before = persisted_messages.len();
    let kept_start = prepared.kept_start.unwrap_or(messages_before);
    let formatted_summary =
        format_compact_summary_with_file_operations(summary_text, &file_operations);
    let kept_token_estimate = estimate_messages_tokens(prepared.kept_suffix);
    let kept_message_count = prepared
        .kept_start
        .map_or(0, |_| messages_before.saturating_sub(kept_start));
    let replacement = replacement_messages(&formatted_summary, &persisted_messages[kept_start..]);
    let framed_replacement_messages =
        replacement_messages(&formatted_summary, prepared.kept_suffix);
    let tokens_after = estimate_messages_tokens(&framed_replacement_messages);

    CompactResult {
        compact_start: context.compact_start,
        messages_before,
        messages_after: replacement.len(),
        tokens_before,
        tokens_after,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: formatted_summary,
        replacement_messages: replacement,
        kept_start: prepared.kept_start.map(|_| kept_start),
        first_kept_entry_id: context.first_kept_entry_id,
        kept_message_count,
        kept_token_estimate,
        file_operations,
        reason: None,
    }
}
fn prepare_compaction<'a>(
    messages: &'a [Message],
    context: &CompactContext,
) -> std::result::Result<PreparedCompaction<'a>, ContextCompactionReason> {
    let segment = compactable_segment(messages, context)?;
    match context.kept_start {
        Some(kept_start) => prepare_compaction_with_suffix(messages, context, kept_start),
        None => prepare_summary_only_compaction(segment),
    }
}
fn prepare_compaction_with_suffix<'a>(
    messages: &'a [Message],
    context: &CompactContext,
    kept_start: usize,
) -> std::result::Result<PreparedCompaction<'a>, ContextCompactionReason> {
    if kept_start <= context.compact_start || kept_start >= messages.len() {
        return Err(ContextCompactionReason::NoSafeCompletedHistory);
    }
    if !can_start_kept_suffix(&messages[kept_start]) {
        return Err(ContextCompactionReason::NoSafeCompletedHistory);
    }

    let compactable_messages = &messages[context.compact_start..kept_start];
    if has_incomplete_tool_protocol_tail(compactable_messages) {
        return Err(ContextCompactionReason::NoSafeCompletedHistory);
    }

    Ok(PreparedCompaction {
        kept_start: Some(kept_start),
        compactable_messages,
        kept_suffix: &messages[kept_start..],
    })
}

fn prepare_summary_only_compaction(
    segment: &[Message],
) -> std::result::Result<PreparedCompaction<'_>, ContextCompactionReason> {
    if only_active_or_pending_turn(segment)
        || segment
            .last()
            .is_some_and(|message| message.role() == Role::User)
    {
        return Err(ContextCompactionReason::ActiveTurnOnly);
    }
    if has_incomplete_tool_protocol_tail(segment) {
        return Err(ContextCompactionReason::NoSafeCompletedHistory);
    }
    Ok(PreparedCompaction {
        kept_start: None,
        compactable_messages: segment,
        kept_suffix: &[],
    })
}

pub(crate) fn can_start_kept_suffix(message: &Message) -> bool {
    matches!(message.role(), Role::User | Role::Assistant)
        && !is_checkpoint_summary(&message.model_text())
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
    let file_operations = merged_file_operations(&FileOperations::default(), messages);
    let mut old_text = serialize_messages_for_summary(messages, summary_input_char_budget);
    let rendered_operations = file_operations.render();
    if !rendered_operations.trim().is_empty() {
        old_text.push_str("\n\n");
        old_text.push_str(RECORDED_FILE_OPERATIONS_LABEL);
        old_text.push('\n');
        old_text.push_str(&rendered_operations);
    }
    let branch_prompt = get_branch_summary_prompt(custom_instructions);
    let summary = complete_summary(SummaryCompletion {
        provider,
        model,
        history_label: "abandoned branch",
        old_text: &old_text,
        previous_summary: None,
        compact_prompt: &branch_prompt,

        session_state: None,
        max_tokens: summary_max_tokens,
    })
    .await?;

    Ok(BranchSummaryResult {
        summary,
        message_count: messages.len(),
        token_estimate,
        file_operations,
    })
}

fn empty_compaction_result(
    messages_before: usize,
    tokens_before: u64,
    context: &CompactContext,
    reason: ContextCompactionReason,
) -> CompactResult {
    CompactResult {
        compact_start: context.compact_start,
        messages_before,
        messages_after: messages_before,
        tokens_before,
        tokens_after: tokens_before,
        strategy: ContextCompactionStrategy::LlmSummary,
        summary: String::new(),
        replacement_messages: Vec::new(),
        kept_start: None,
        first_kept_entry_id: context.first_kept_entry_id.clone(),
        kept_message_count: 0,
        kept_token_estimate: 0,
        file_operations: FileOperations::default(),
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

    session_state: Option<&'a CompactionSessionState>,
    max_tokens: u32,
}

pub(crate) async fn complete_summary(input: SummaryCompletion<'_>) -> Result<String> {
    let request_text = summary_request_text(
        input.history_label,
        input.old_text,
        input.previous_summary,
        input.compact_prompt,
        input.session_state,
    );
    let request = cersei_provider::CompletionRequest {
        model: input.model.to_string(),
        messages: vec![Message::user(request_text)],
        system: Some("You are a history processor that compresses agent session history into continuation context. Preserve only observed, actionable facts.".into()),
        request_context: None,
        tools: Vec::new(),
        max_tokens: input.max_tokens,
        temperature: Some(0.0),
        stop_sequences: Vec::new(),
        options: cersei_provider::ProviderOptions::default(),
    };

    let response = input.provider.complete(request).await?.collect().await?;
    Ok(response.message.display_text())
}

fn summary_request_text(
    history_label: &str,
    old_text: &str,
    previous_summary: Option<&str>,
    compact_prompt: &str,

    session_state: Option<&CompactionSessionState>,
) -> String {
    let session_state = session_state
        .filter(|state| !state.is_empty())
        .map(|state| format!("\n\n[SESSION_STATE]\n{}", state.render()))
        .unwrap_or_default();
    if let Some(previous_summary) = previous_summary {
        let previous_summary = checkpoint_summary_body(previous_summary);
        let new_segment_header = format!("{NEW_SEGMENT_HEADER_PREFIX} {history_label}]");
        return format!(
            "Update the existing already-compressed continuation summary using the new \
            {history_label} segment.\n\n\
            {PREVIOUS_SUMMARY_HEADER}\n{previous_summary}\n\n\
            {new_segment_header}\n{old_text}{session_state}\n\n\
            Preserve still-relevant facts from {PREVIOUS_SUMMARY_HEADER}. Remove stale facts. \
            Incorporate only new information from {new_segment_header}; do not resummarize the \
            previous summary as if it were raw transcript and do not stack older summaries.\n\n\
            {compact_prompt}"
        );
    }

    format!(
        "Here is the {history_label} to compress:\n\n{old_text}{session_state}\n\n{compact_prompt}"
    )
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

    fn error_stream(message: &'static str) -> CompletionStream {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::Error {
                    failure: cersei_types::classify_provider_stream_failure(message, false, None),
                })
                .await;
        });
        CompletionStream::new(rx)
    }

    #[derive(Clone)]
    struct ErrorProvider;

    #[async_trait]
    impl Provider for ErrorProvider {
        fn name(&self) -> &'static str {
            "error"
        }

        fn context_window(&self, _: &str) -> u64 {
            10_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
            Ok(error_stream("ChatGPT error: rejected summary request"))
        }
    }

    #[tokio::test]
    async fn complete_summary_propagates_provider_stream_errors() {
        let result = complete_summary(SummaryCompletion {
            provider: &ErrorProvider,
            model: "model",
            history_label: "conversation history",
            old_text: "old transcript",
            previous_summary: None,
            compact_prompt: "summarize",

            session_state: None,
            max_tokens: 512,
        })
        .await;

        let error = result.expect_err("provider stream error should propagate");
        assert!(error.to_string().contains("rejected summary request"));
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

    #[tokio::test]
    async fn completed_history_without_suffix_summarizes_summary_only() {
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
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,

                kept_start: None,
                first_kept_entry_id: None,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_operations: FileOperations::default(),
                session_state: None,
            },
            None,
        )
        .await
        .expect("completed no-suffix history should summarize");

        assert_eq!(provider.requests().len(), 1);
        assert_eq!(result.kept_start, None);
        assert_eq!(result.kept_message_count, 0);
        assert_eq!(result.replacement_messages.len(), 1);
        assert!(!result.summary.is_empty());
    }

    #[tokio::test]
    async fn compaction_skips_pending_user_turn() {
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
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,

                kept_start: None,
                first_kept_entry_id: None,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_operations: FileOperations::default(),
                session_state: None,
            },
            None,
        )
        .await
        .expect("pending user turn should produce a skip result");

        assert_eq!(provider.requests().len(), 0);
        assert_eq!(result.reason, Some(ContextCompactionReason::ActiveTurnOnly));
    }

    #[tokio::test]
    async fn compaction_skips_incomplete_tool_tail() {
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
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,

                kept_start: None,
                first_kept_entry_id: None,
                previous_summary: Some(format_compact_summary("previous summary")),
                previous_file_operations: FileOperations::default(),
                session_state: None,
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
            "shell",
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
                file_hash: "file-hash".to_string(),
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
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                compact_start: 1,

                kept_start: Some(2),
                first_kept_entry_id: None,
                previous_summary: Some("OLD SUMMARY UNIQUE".to_string()),
                previous_file_operations: FileOperations::default(),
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
    async fn compaction_prompt_includes_session_state_sideband() {
        let provider = CapturingProvider::default();
        let messages = vec![
            Message::user("old request ".repeat(200)),
            Message::assistant("old answer"),
            Message::user("recent request"),
        ];

        compact_conversation(
            &provider,
            &messages,
            "model",
            CompactBudget {
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                kept_start: Some(2),
                first_kept_entry_id: None,

                session_state: Some(CompactionSessionState {
                    active_leaf: Some("entry-9".to_string()),
                    plan: Some(CompactionPlanState {
                        status: "saved_stopped".to_string(),
                        plan_id: "plan-1".to_string(),
                        slug: "stabilize-compaction".to_string(),
                        display_name: "Stabilize compaction".to_string(),
                        path: "/workspace/.mimir/plans/stabilize.md".to_string(),
                    }),
                    pending_prompt_commands: vec![CompactionPromptCommandState {
                        command_id: "prompt-1".to_string(),
                        status: "queued".to_string(),
                        text_preview: "please continue".to_string(),
                        prompt_intent: "realtime_follow_up".to_string(),
                        task_intent: "auto_route".to_string(),
                        reference_count: 1,
                        skill_count: 0,
                    }],
                    run: Some(CompactionRunState {
                        run_id: "run-1".to_string(),
                        status: "started".to_string(),
                        prompt_command_id: Some("prompt-1".to_string()),
                    }),
                    request_plan_guidance: Some("Implement the accepted plan.".to_string()),
                }),
                ..CompactContext::default()
            },
            None,
        )
        .await
        .expect("compaction should summarize");

        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("[SESSION_STATE]"));
        assert!(requests[0].contains("Plan lifecycle status: saved_stopped"));
        assert!(requests[0].contains("prompt-1: status=queued"));
        assert!(requests[0].contains("Request-local plan guidance"));
    }

    #[tokio::test]
    async fn compaction_summary_uses_raw_history() {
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

        compact_conversation_with_summary_messages(
            &provider,
            &raw_messages,
            &raw_messages,
            "model",
            CompactBudget {
                summary_input_char_budget: usize::MAX,
                summary_max_tokens: 512,
            },
            CompactContext {
                kept_start: Some(2),
                ..CompactContext::default()
            },
            None,
        )
        .await
        .expect("compaction should summarize framed messages");

        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("VISIBLE PREVIEW"));
        assert!(requests[0].contains("HIDDEN_SENTINEL_FULL_SOURCE"));
        assert!(!requests[0].contains("source omitted for context"));
    }

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens("hello world"), 3); // 11 chars / 4, rounded up
        assert_eq!(estimate_tokens(""), 0);
        assert!(estimate_tokens(&"x".repeat(1000)) > 200);
    }

    #[test]
    fn test_compact_prompt_with_instructions() {
        let prompt = get_compact_prompt(Some("Focus on API changes"));
        assert!(prompt.contains("Focus on API changes"));

        assert!(prompt.contains("Compaction request context"));
        assert!(!prompt.contains("Additional context:"));
        assert!(prompt.contains(HISTORY_PROCESSOR_INTRO));
        for heading in REQUIRED_SUMMARY_HEADINGS {
            assert!(prompt.contains(heading));
        }
        assert!(prompt.contains("always enclose exact command text in backticks"));

        assert!(prompt.contains("summary describes only the compacted history segment"));
        assert!(prompt.contains("list only unresolved questions, blockers, and work still open"));
        assert!(prompt.contains("best-known continuation handoff at the compacted"));
        assert!(prompt.contains("may be superseded by the kept recent suffix"));
    }

    #[test]
    fn branch_summary_prompt_uses_structured_summary_contract() {
        let prompt = get_branch_summary_prompt(Some("Focus on file changes"));

        assert!(prompt.contains("Focus on file changes"));

        assert!(prompt.contains("Branch summary context/instructions"));
        assert!(!prompt.contains("Additional context:"));
        for heading in REQUIRED_SUMMARY_HEADINGS {
            assert!(prompt.contains(heading));
        }
        assert!(prompt.contains("Do not include XML wrappers"));
        assert!(prompt.contains("Do not continue or answer the abandoned conversation"));

        assert!(prompt.contains("abandoned-branch handoff action as branch context only"));
        assert!(prompt.contains("not an instruction for the active branch"));
        assert!(!prompt.contains("<conversation>"));
    }

    #[test]
    fn test_format_compact_summary() {
        let summary = format_compact_summary("- Did X\n- Did Y");
        assert!(is_checkpoint_summary(&summary));
        assert!(summary.contains(HISTORY_PROCESSOR_INTRO));
        assert!(summary.contains("- Did X"));

        assert!(summary.contains("Messages that follow this checkpoint are newer than"));
        assert!(summary.contains("override stale `Open work` or `Next action` notes"));
    }

    #[test]
    fn compact_summary_renders_file_operations_into_file_section_once() {
        let summary = format_compact_summary_with_file_operations(
            &format!(
                "{HISTORY_PROCESSOR_INTRO}\n\n\
                ## Current objective\n- Continue.\n\n\
                {FILES_AND_CODE_HEADING}\n- Reviewed `crates/lib.rs`.\n\n\
                {RECORDED_FILE_OPERATIONS_LABEL}\n- Read: stale.rs:1-2\n\n\
                ## Commands and results\n- None observed."
            ),
            &FileOperations {
                read_files: vec!["crates/lib.rs:1-5".to_string()],
                modified_files: vec!["crates/lib.rs (updated, +2 -1)".to_string()],
            },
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

    #[test]
    fn compact_summary_removes_stale_rendered_file_operation_sections() {
        let summary = format_compact_summary_with_file_operations(
            &format!(
                "{HISTORY_PROCESSOR_INTRO}\n\n\
                ## Current objective\n- Continue.\n\n\
                {FILES_AND_CODE_HEADING}\n- Reviewed `crates/lib.rs`.\n\n\
                Recorded file operations from tool metadata:\n- Read: stale.rs:1-2\n\n\
                ## Commands and results\n- None observed."
            ),
            &FileOperations {
                read_files: vec!["crates/lib.rs:1-5".to_string()],
                modified_files: Vec::new(),
            },
        );

        assert_eq!(summary.matches("Recorded file operations").count(), 1);
        assert!(summary.contains(RECORDED_FILE_OPERATIONS_LABEL));
        assert!(!summary.contains("stale.rs:1-2"));
        assert!(summary.contains("- Read: crates/lib.rs:1-5"));
    }
}
