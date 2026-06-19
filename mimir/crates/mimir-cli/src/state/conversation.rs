use std::collections::HashMap;
use std::time::Duration;

use cersei::events::{ContextCompactionResult, ToolResultCompaction};
use cersei::prelude::{ContentBlock, Message, Role};
use cersei::tools::todo_write::TodoItem;
use cersei::tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use serde_json::Value;

const TOOL_INPUT_PREVIEW_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub role: TurnRole,
    pub parts: Vec<TurnPart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "transcript state keeps tool calls inline for straightforward mutation and matching"
)]
pub enum TurnPart {
    Text(String),
    Thinking(String),
    Tool(ToolCall),
    Bash(BashTranscript),
    Compaction(ContextCompactionResult),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BashTranscript {
    pub command: String,
    pub output: String,
    pub is_error: bool,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input: ToolInput,
    pub status: ToolStatus,
    pub output_full: Option<String>,
    pub output_profile: Option<ToolOutputProfile>,
    pub presentation: ToolPresentation,
    pub model_compactions: Vec<ToolResultCompaction>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolInput {
    pub summary: String,
    pub question: Option<String>,
    pub path: Option<String>,
    pub search_path: Option<String>,
    pub glob: Option<String>,
    pub pattern: Option<String>,
    pub query: Option<String>,
    pub url: Option<String>,
    pub patch: Option<String>,
    pub patch_paths: Vec<String>,
    pub todos: Option<Vec<TodoItem>>,
    pub plan_name: Option<String>,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolStartedUpdate {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) input: ToolInput,
    pub(crate) presentation: ToolPresentation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolFinishedUpdate {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) output: String,
    pub(crate) status: ToolStatus,
    pub(crate) output_profile: Option<ToolOutputProfile>,
    pub(crate) presentation: ToolPresentation,
    pub(crate) duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Error,
}

impl Turn {
    pub fn text_content(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| match part {
                TurnPart::Text(text) => Some(text.as_str()),
                TurnPart::Thinking(_)
                | TurnPart::Tool(_)
                | TurnPart::Bash(_)
                | TurnPart::Compaction(_) => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    pub fn tool_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|part| matches!(part, TurnPart::Tool(_)))
            .count()
    }

    pub(crate) fn text(role: TurnRole, content: impl Into<String>) -> Self {
        Self {
            role,
            parts: vec![TurnPart::Text(content.into())],
        }
    }
}

impl ToolCall {
    pub(crate) fn running(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        Self::from_started(ToolStartedUpdate::from_arguments(
            id,
            name,
            arguments,
            presentation,
        ))
    }

    pub(crate) fn from_started(update: ToolStartedUpdate) -> Self {
        Self {
            id: update.id,
            name: update.name,
            input: update.input,
            status: ToolStatus::Running,
            output_full: None,
            output_profile: None,
            presentation: update.presentation,
            model_compactions: Vec::new(),
            duration_ms: None,
        }
    }

    pub(crate) fn finish(&mut self, update: &ToolFinishedUpdate) {
        self.status = update.status;
        self.output_full = Some(update.output.clone());
        self.output_profile.clone_from(&update.output_profile);
        self.presentation.clone_from(&update.presentation);
        self.duration_ms = update.duration_ms;
    }

    pub(crate) fn add_model_compaction(&mut self, compaction: ToolResultCompaction) {
        self.model_compactions.push(compaction);
    }

    pub fn output_full(&self) -> Option<&str> {
        self.output_full.as_deref()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRequest {
    tool: ToolCall,
}

impl ActiveRequest {
    pub(crate) fn from_tool_start(update: ToolStartedUpdate) -> Self {
        Self {
            tool: ToolCall::from_started(update),
        }
    }

    pub fn id(&self) -> &str {
        &self.tool.id
    }

    pub fn tool(&self) -> &ToolCall {
        &self.tool
    }
}

impl ToolInput {
    pub(crate) fn from_arguments(arguments: &Value) -> Self {
        let patch = string_argument(arguments, "patch");
        let question = string_argument(arguments, "question");
        let tool_path_arg =
            string_argument(arguments, "file_path").or_else(|| string_argument(arguments, "path"));
        let search_path = string_argument(arguments, "path");
        let glob = string_argument(arguments, "glob");
        let pattern = string_argument(arguments, "pattern");
        let query = string_argument(arguments, "query");
        let url = string_argument(arguments, "url");
        let plan_name = string_argument(arguments, "name");
        let todos = todo_items_argument(arguments);
        let summary = patch
            .as_deref()
            .and_then(summarize_patch_input)
            .or_else(|| {
                [
                    "command",
                    "file_path",
                    "path",
                    "pattern",
                    "query",
                    "qualified_name",
                    "function_name",
                    "name_pattern",
                    "url",
                    "glob",
                    "name",
                    "question",
                ]
                .iter()
                .find_map(|key| string_argument(arguments, key))
                .map(|value| truncate_chars(&value, TOOL_INPUT_PREVIEW_CHARS))
            })
            .unwrap_or_else(|| truncate_chars(&arguments.to_string(), TOOL_INPUT_PREVIEW_CHARS));
        let patch_paths = patch.as_deref().map(patch_paths).unwrap_or_default();

        Self {
            summary,
            question,
            path: tool_path_arg,
            search_path,
            glob,
            pattern,
            query,
            url,
            patch,
            patch_paths,
            todos,
            plan_name,
            offset: usize_argument(arguments, "offset"),
            limit: usize_argument(arguments, "limit"),
        }
    }
}

impl ToolStartedUpdate {
    pub(crate) fn from_arguments(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            input: ToolInput::from_arguments(arguments),
            presentation,
        }
    }

    pub(crate) const fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }
}

impl ToolFinishedUpdate {
    pub(crate) fn from_event(
        id: impl Into<String>,
        name: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        output_profile: ToolOutputProfile,
        presentation: ToolPresentation,
        duration: Option<Duration>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            output: output.into(),
            status: if is_error {
                ToolStatus::Error
            } else {
                ToolStatus::Done
            },
            output_profile: Some(output_profile),
            presentation,
            duration_ms: duration.map(duration_millis),
        }
    }

    pub(crate) const fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }
}

pub(crate) fn turns_from_messages(messages: &[Message]) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut tool_locations = HashMap::new();

    for message in messages {
        match message.role() {
            Role::User => push_text_message_turn(&mut turns, TurnRole::User, message),
            Role::System => push_text_message_turn(&mut turns, TurnRole::System, message),
            Role::Assistant => {
                let parts = assistant_parts_from_message(message);
                if parts.is_empty() {
                    continue;
                }

                let turn_index = turns.len();
                for (part_index, part) in parts.iter().enumerate() {
                    if let TurnPart::Tool(tool) = part {
                        tool_locations.insert(tool.id.clone(), (turn_index, part_index));
                    }
                }
                turns.push(Turn {
                    role: TurnRole::Assistant,
                    parts,
                });
            }
            Role::ToolResult => apply_tool_result_message(message, &mut turns, &tool_locations),
        }
    }

    turns
}

pub(crate) fn push_text_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Text(existing)) => existing.push_str(text),
        Some(
            TurnPart::Thinking(_) | TurnPart::Tool(_) | TurnPart::Bash(_) | TurnPart::Compaction(_),
        )
        | None => {
            parts.push(TurnPart::Text(text.to_string()));
        }
    }
}

pub(crate) fn push_thinking_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Thinking(existing)) => existing.push_str(text),
        Some(
            TurnPart::Text(_) | TurnPart::Tool(_) | TurnPart::Bash(_) | TurnPart::Compaction(_),
        )
        | None => {
            parts.push(TurnPart::Thinking(text.to_string()));
        }
    }
}

pub(crate) fn find_tool_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
    name: &str,
) -> Option<&'a mut ToolCall> {
    let exact_match = (!id.is_empty()).then(|| find_tool_index_rev(parts, |tool| tool.id == id));
    let pending_empty_id_match = find_tool_index(parts, |tool| {
        tool.id.is_empty() && tool.name == name && tool.status == ToolStatus::Running
    });
    let completed_empty_id_match = id
        .is_empty()
        .then(|| find_tool_index_rev(parts, |tool| tool.id.is_empty() && tool.name == name));

    let index = exact_match
        .flatten()
        .or(pending_empty_id_match)
        .or_else(|| completed_empty_id_match.flatten())?;
    tool_at_mut(parts, index)
}

pub(crate) fn find_tool_by_id_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
) -> Option<&'a mut ToolCall> {
    find_tool_matching_mut(parts, |tool| tool.id == id)
}

fn find_tool_matching_mut(
    parts: &mut [TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<&mut ToolCall> {
    let index = find_tool_index_rev(parts, matches_tool)?;
    tool_at_mut(parts, index)
}

fn find_tool_index(parts: &[TurnPart], matches_tool: impl Fn(&ToolCall) -> bool) -> Option<usize> {
    parts.iter().position(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Bash(_) | TurnPart::Compaction(_) => {
            false
        }
    })
}

fn find_tool_index_rev(
    parts: &[TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<usize> {
    parts.iter().rposition(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Bash(_) | TurnPart::Compaction(_) => {
            false
        }
    })
}

fn tool_at_mut(parts: &mut [TurnPart], index: usize) -> Option<&mut ToolCall> {
    match parts.get_mut(index) {
        Some(TurnPart::Tool(tool)) => Some(tool),
        Some(
            TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Bash(_) | TurnPart::Compaction(_),
        )
        | None => None,
    }
}

fn push_text_message_turn(turns: &mut Vec<Turn>, role: TurnRole, message: &Message) {
    let content = message.display_text();
    if !content.is_empty() {
        turns.push(Turn::text(role, content));
    }
}

fn assistant_parts_from_message(message: &Message) -> Vec<TurnPart> {
    let mut parts = Vec::new();
    for block in message.content_blocks() {
        match block {
            ContentBlock::Text { text } => push_text_part(&mut parts, &text),
            ContentBlock::Thinking { thinking, .. } => push_thinking_part(&mut parts, &thinking),
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => parts.push(TurnPart::Tool(ToolCall::running(
                id,
                name,
                &arguments,
                ToolPresentation::default(),
            ))),
            ContentBlock::Image { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => {}
        }
    }
    parts
}

fn apply_tool_result_message(
    message: &Message,
    turns: &mut [Turn],
    tool_locations: &HashMap<String, (usize, usize)>,
) {
    let Some(tool_result) = message.as_tool_result() else {
        return;
    };
    let Some((turn_index, part_index)) = tool_locations.get(&tool_result.tool_call_id) else {
        return;
    };
    let Some(TurnPart::Tool(tool)) = turns
        .get_mut(*turn_index)
        .and_then(|turn| turn.parts.get_mut(*part_index))
    else {
        return;
    };

    let status = if tool_result.is_error {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    tool.finish(&ToolFinishedUpdate {
        id: tool_result.tool_call_id.clone(),
        name: tool.name.clone(),
        output: message.display_text(),
        status,
        output_profile: ToolOutputProfile::from_details(&tool_result.details),
        presentation: ToolPresentation::from_details(&tool_result.details).unwrap_or_default(),
        duration_ms: duration_ms_from_details(&tool_result.details),
    });
}

fn duration_ms_from_details(details: &Value) -> Option<u64> {
    const DURATION_KEYS: &[&str] = &["duration_ms", "durationMs", "elapsed_ms", "elapsedMs"];

    DURATION_KEYS
        .iter()
        .find_map(|key| details.get(*key).and_then(Value::as_u64))
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn summarize_patch_input(patch: &str) -> Option<String> {
    patch_paths(patch)
        .into_iter()
        .next()
        .or_else(|| Some("unified diff".to_string()))
}

fn patch_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        let Some(file_path) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "))
            .map(clean_patch_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
        else {
            continue;
        };
        if !paths.iter().any(|existing| existing == file_path) {
            paths.push(file_path.to_string());
        }
    }
    paths
}

fn clean_patch_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

fn string_argument(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn usize_argument(arguments: &Value, key: &str) -> Option<usize> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn todo_items_argument(arguments: &Value) -> Option<Vec<TodoItem>> {
    serde_json::from_value(arguments.get("todos")?.clone()).ok()
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_) => {
                panic!("expected tool part");
            }
        }
    }

    #[test]
    fn turns_from_messages_pairs_tool_result_to_original_tool_call() {
        let turns = turns_from_messages(&[
            Message::assistant_blocks(vec![
                ContentBlock::Text {
                    text: "before".to_string(),
                },
                ContentBlock::ToolCall {
                    id: "tool-1".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "echo ok" }),
                    provider_data: serde_json::Value::Null,
                },
                ContentBlock::Text {
                    text: "after".to_string(),
                },
            ]),
            Message::tool_result("tool-1", "Bash", "ok", false),
        ]);

        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].parts.len(), 3);
        assert!(matches!(turns[0].parts[0], TurnPart::Text(_)));
        let tool = tool_part(&turns[0].parts[1]);
        assert_eq!(tool.input.summary, "echo ok");
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("ok"));
        assert!(matches!(turns[0].parts[2], TurnPart::Text(_)));
    }

    #[test]
    fn tool_input_keeps_structured_todo_preview() {
        let turns =
            turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "todo-1".to_string(),
                name: cersei::tools::tool_names::TODO_WRITE.to_string(),
                arguments: serde_json::json!({
                    "todos": [
                        {
                            "content": "Inspect Python package",
                            "status": "in_progress",
                            "activeForm": "Inspecting Python package"
                        }
                    ]
                }),
                provider_data: serde_json::Value::Null,
            }])]);

        let tool = tool_part(&turns[0].parts[0]);
        let todos = tool
            .input
            .todos
            .as_ref()
            .expect("todo input should be parsed");
        assert_eq!(todos.len(), 1);
        assert_eq!(todos[0].content, "Inspect Python package");
    }

    #[test]
    fn user_messages_replay_verbatim() {
        let turns = turns_from_messages(&[Message::user(
            "tell me about this\n\n[system hint: old polluted analysis guidance]",
        )]);

        assert_eq!(
            turns[0].text_content(),
            "tell me about this\n\n[system hint: old polluted analysis guidance]"
        );
    }
}
