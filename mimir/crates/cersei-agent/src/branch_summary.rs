//! Abandoned-branch summarization and checkpoint recognition.

use std::collections::BTreeSet;

use cersei_provider::{CompletionRequest, ProviderOptions};
use cersei_tools::{FileChangeStatus, ToolOutputProfile};
use cersei_types::{Message, Result, Role, text::truncate_middle_with_marker};

const TOOL_RESULT_CHAR_LIMIT: usize = 2_000;
const CHECKPOINT_HEADERS: [&str; 2] = ["[CONTINUATION_CHECKPOINT]", "[CONVERSATION_CHECKPOINT]"];
const REQUIRED_HEADINGS: [&str; 9] = [
    "## Current objective",
    "## User constraints and preferences",
    "## Decisions and rationale",
    "## Files and code context",
    "## Commands and results",
    "## Changes made",
    "## Errors and resolutions",
    "## Open work",
    "## Next action",
];

#[derive(Debug, Clone)]
pub(crate) struct BranchSummaryResult {
    pub(crate) summary: String,
    pub(crate) message_count: usize,
    pub(crate) token_estimate: u64,
    pub(crate) file_operations: FileOperations,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileOperations {
    read_files: Vec<String>,
    modified_files: Vec<String>,
}

impl FileOperations {
    pub(crate) fn render(&self) -> String {
        self.read_files
            .iter()
            .map(|path| format!("- Read: {path}"))
            .chain(
                self.modified_files
                    .iter()
                    .map(|path| format!("- Modified: {path}")),
            )
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub(crate) fn is_checkpoint_summary(text: &str) -> bool {
    let text = text.trim();
    CHECKPOINT_HEADERS
        .iter()
        .any(|header| text.starts_with(header))
}

#[cfg(test)]
pub(crate) fn format_checkpoint_summary(summary: &str) -> String {
    format!(
        "[CONTINUATION_CHECKPOINT]\nThis is compressed historical context, not a new user request.\n\n{summary}"
    )
}

pub(crate) async fn summarize_branch(
    summary: &crate::summary_runtime::SummaryRuntime,
    messages: &[Message],
    input_char_budget: usize,
    max_tokens: u32,
    custom_instructions: Option<&str>,
) -> Result<BranchSummaryResult> {
    let file_operations = file_operations(messages);
    let mut history = messages
        .iter()
        .map(message_summary_text)
        .collect::<Vec<_>>()
        .join("\n\n");
    history = truncate_middle_with_marker(
        &history,
        input_char_budget,
        "\n[... abandoned branch middle omitted ...]\n",
    );
    let operations = file_operations.render();
    if !operations.is_empty() {
        history.push_str("\n\nRecorded file operations observed from tool metadata:\n");
        history.push_str(&operations);
    }

    let response = summary
        .complete(CompletionRequest {
            model: String::new(),
            messages: vec![Message::user(branch_request(&history, custom_instructions))],
            system: Some(
                "You summarize abandoned coding-agent branches as factual navigation context."
                    .to_string(),
            ),
            request_context: None,
            tools: Vec::new(),
            max_tokens,
            temperature: Some(0.0),
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        })
        .await?;

    Ok(BranchSummaryResult {
        summary: response.message.display_text(),
        message_count: messages.len(),
        token_estimate: messages
            .iter()
            .map(|message| estimate_tokens(&message.model_text()))
            .sum(),
        file_operations,
    })
}

fn branch_request(history: &str, custom_instructions: Option<&str>) -> String {
    let mut prompt = String::from(
        "Summarize the abandoned branch below. The summary becomes context on another branch, not a new request.\n\nInclude these Markdown headings exactly, in this order:\n",
    );
    for heading in REQUIRED_HEADINGS {
        prompt.push_str(heading);
        prompt.push('\n');
    }
    prompt.push_str(
        "\nPreserve observed paths, symbols, commands, results, decisions, constraints, failures, and unresolved work. Use `- None observed.` for empty sections. Do not continue the abandoned request or invent edits.\n",
    );
    if let Some(instructions) = custom_instructions {
        prompt.push_str("\nBranch-specific summary instructions:\n");
        prompt.push_str(instructions);
        prompt.push('\n');
    }
    prompt.push_str("\nAbandoned branch history:\n");
    prompt.push_str(history);
    prompt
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
            TOOL_RESULT_CHAR_LIMIT,
            "\n[... tool result middle omitted ...]\n",
        )
    } else {
        message.model_text()
    };
    format!("{role}: {text}")
}

fn estimate_tokens(text: &str) -> u64 {
    u64::try_from(text.len()).unwrap_or(u64::MAX).div_ceil(4)
}

fn file_operations(messages: &[Message]) -> FileOperations {
    let mut reads = BTreeSet::new();
    let mut changes = BTreeSet::new();
    for result in messages.iter().filter_map(Message::as_tool_result) {
        let Some(profile) = ToolOutputProfile::from_details(&result.details) else {
            continue;
        };
        match profile {
            ToolOutputProfile::FileRead(profile) => {
                for file in profile.files {
                    reads.insert(read_hint(&file.path, file.start_line, file.end_line));
                }
            }
            ToolOutputProfile::FileChange(profile) => {
                for file in profile.files {
                    changes.insert(format!(
                        "{} ({}, +{} -{})",
                        file.path,
                        file_change_status(file.status),
                        file.additions,
                        file.deletions
                    ));
                }
            }
            ToolOutputProfile::Generic | ToolOutputProfile::Retrieval(_) => {}
        }
    }
    FileOperations {
        read_files: reads.into_iter().collect(),
        modified_files: changes.into_iter().collect(),
    }
}

fn read_hint(path: &str, start: Option<u64>, end: Option<u64>) -> String {
    match (start.filter(|line| *line > 0), end.filter(|line| *line > 0)) {
        (Some(start), Some(end)) if start != end => {
            format!("{}:{}-{}", path, start.min(end), start.max(end))
        }
        (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
        (None, None) => path.to_string(),
    }
}

const fn file_change_status(status: FileChangeStatus) -> &'static str {
    match status {
        FileChangeStatus::Created => "created",
        FileChangeStatus::Updated => "updated",
        FileChangeStatus::Deleted => "deleted",
    }
}
