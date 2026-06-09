use std::collections::HashMap;

use cersei::prelude::{ContentBlock, Message, Role};
use serde_json::Value;

pub(crate) const TOOL_OUTPUT_PREVIEW_CHARS: usize = 200;
const TOOL_INPUT_PREVIEW_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub role: TurnRole,
    pub parts: Vec<TurnPart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPart {
    Text(String),
    Thinking(String),
    Tool(ToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input_summary: String,
    pub status: ToolStatus,
    pub output_full: Option<String>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
                TurnPart::Thinking(_) | TurnPart::Tool(_) => None,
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
        input_summary: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            input_summary: input_summary.into(),
            status: ToolStatus::Running,
            output_full: None,
            duration_ms: None,
        }
    }

    pub(crate) fn finish(&mut self, status: ToolStatus, output: &str, duration_ms: Option<u64>) {
        self.status = status;
        self.output_full = Some(output.to_string());
        self.duration_ms = duration_ms;
    }

    pub fn output_preview(&self) -> Option<String> {
        self.output_full
            .as_deref()
            .map(|output| truncate_chars(output, TOOL_OUTPUT_PREVIEW_CHARS))
    }

    pub fn output_is_truncated(&self) -> bool {
        self.output_full
            .as_deref()
            .is_some_and(|output| output.chars().nth(TOOL_OUTPUT_PREVIEW_CHARS).is_some())
    }

    pub fn output_full(&self) -> Option<&str> {
        self.output_full.as_deref()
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
        Some(TurnPart::Thinking(_) | TurnPart::Tool(_)) | None => {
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
        Some(TurnPart::Text(_) | TurnPart::Tool(_)) | None => {
            parts.push(TurnPart::Thinking(text.to_string()));
        }
    }
}

pub(crate) fn find_tool_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
    name: &str,
) -> Option<&'a mut ToolCall> {
    parts.iter_mut().rev().find_map(|part| match part {
        TurnPart::Tool(tool) if tool.id == id || (tool.id.is_empty() && tool.name == name) => {
            Some(tool)
        }
        TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Tool(_) => None,
    })
}

pub(crate) fn tool_input_summary(input: &Value) -> String {
    const SUMMARY_KEYS: &[&str] = &[
        "command",
        "file_path",
        "path",
        "pattern",
        "query",
        "url",
        "glob",
    ];

    SUMMARY_KEYS
        .iter()
        .find_map(|key| input.get(*key).and_then(Value::as_str))
        .map_or_else(
            || truncate_chars(&input.to_string(), TOOL_INPUT_PREVIEW_CHARS),
            |value| truncate_chars(value, TOOL_INPUT_PREVIEW_CHARS),
        )
}

pub(crate) fn latest_truncated_transcript_tool<'a>(
    turns: &'a [Turn],
    streaming_parts: &'a [TurnPart],
) -> Option<&'a ToolCall> {
    latest_truncated_tool(streaming_parts)
        .or_else(|| turns.iter().rev().find_map(latest_truncated_turn_tool))
}

fn push_text_message_turn(turns: &mut Vec<Turn>, role: TurnRole, message: &Message) {
    let content = message.get_all_text();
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
            } => parts.push(TurnPart::Tool(ToolCall::running(
                id,
                name,
                tool_input_summary(&arguments),
            ))),
            ContentBlock::Image { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Opaque => {}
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
    tool.finish(
        status,
        &message.get_all_text(),
        duration_ms_from_details(&tool_result.details),
    );
}

fn duration_ms_from_details(details: &Value) -> Option<u64> {
    const DURATION_KEYS: &[&str] = &["duration_ms", "durationMs", "elapsed_ms", "elapsedMs"];

    DURATION_KEYS
        .iter()
        .find_map(|key| details.get(*key).and_then(Value::as_u64))
}

fn latest_truncated_tool(parts: &[TurnPart]) -> Option<&ToolCall> {
    parts.iter().rev().find_map(|part| match part {
        TurnPart::Tool(tool) if tool.output_is_truncated() => Some(tool),
        TurnPart::Text(_) | TurnPart::Thinking(_) | TurnPart::Tool(_) => None,
    })
}

fn latest_truncated_turn_tool(turn: &Turn) -> Option<&ToolCall> {
    latest_truncated_tool(&turn.parts)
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
            TurnPart::Text(_) | TurnPart::Thinking(_) => {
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
        assert_eq!(tool.input_summary, "echo ok");
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("ok"));
        assert!(matches!(turns[0].parts[2], TurnPart::Text(_)));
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

    #[test]
    fn latest_truncated_tool_prefers_streaming_output() {
        let committed = vec![Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(ToolCall {
                id: "old".to_string(),
                name: "Bash".to_string(),
                input_summary: String::new(),
                status: ToolStatus::Done,
                output_full: Some("x".repeat(TOOL_OUTPUT_PREVIEW_CHARS + 1)),
                duration_ms: None,
            })],
        }];
        let streaming = vec![TurnPart::Tool(ToolCall {
            id: "new".to_string(),
            name: "Bash".to_string(),
            input_summary: String::new(),
            status: ToolStatus::Done,
            output_full: Some("y".repeat(TOOL_OUTPUT_PREVIEW_CHARS + 1)),
            duration_ms: None,
        })];

        let latest = latest_truncated_transcript_tool(&committed, &streaming)
            .expect("truncated streaming tool should be selected");

        assert_eq!(latest.id, "new");
    }
}
