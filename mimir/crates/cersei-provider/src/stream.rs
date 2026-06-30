//! Stream accumulator: collects SSE stream events into a complete response.

use crate::tool_args::parse_tool_arguments;
use cersei_types::{
    ContentBlock, Message, MessageContent, MessageMetadata, Result, StopReason, StreamEvent,
    ThinkingKind, Usage,
};
use std::{
    collections::{BTreeSet, HashMap},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_GENERATED_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// Accumulates streaming events into content blocks.
pub struct StreamAccumulator {
    content_blocks: Vec<ContentBlock>,
    partial_text: HashMap<usize, String>,
    partial_json: HashMap<usize, String>,
    partial_thinking: HashMap<usize, String>,
    partial_thinking_kinds: HashMap<usize, ThinkingKind>,
    partial_thinking_signatures: HashMap<usize, String>,
    block_types: HashMap<usize, String>,
    tool_call_ids: HashMap<usize, String>,
    tool_call_names: HashMap<usize, String>,
    provider_data: HashMap<usize, serde_json::Value>,
    stop_reason: Option<StopReason>,
    usage: Usage,
    model: Option<String>,
    message_id: Option<String>,
}

impl StreamAccumulator {
    #[must_use]
    pub fn new() -> Self {
        Self {
            content_blocks: Vec::new(),
            partial_text: HashMap::new(),
            partial_json: HashMap::new(),
            partial_thinking: HashMap::new(),
            partial_thinking_kinds: HashMap::new(),
            partial_thinking_signatures: HashMap::new(),
            block_types: HashMap::new(),
            tool_call_ids: HashMap::new(),
            tool_call_names: HashMap::new(),
            provider_data: HashMap::new(),
            stop_reason: None,
            usage: Usage::default(),
            model: None,
            message_id: None,
        }
    }

    pub fn process_event(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::MessageStart { id, model } => {
                self.message_id = Some(id);
                self.model = Some(model);
            }
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                provider_data,
            } => {
                self.block_types.insert(index, block_type);
                if !provider_data.is_null() {
                    self.provider_data.insert(index, provider_data);
                }
                if let Some(id) = id {
                    self.tool_call_ids.insert(index, id);
                }
                if let Some(name) = name {
                    self.tool_call_names.insert(index, name);
                }
            }
            StreamEvent::TextDelta { index, text } => {
                self.partial_text.entry(index).or_default().push_str(&text);
            }
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => {
                self.partial_json
                    .entry(index)
                    .or_default()
                    .push_str(&partial_json);
            }
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.push_thinking(index, &thinking, kind),
            StreamEvent::ThinkingSignatureDelta { index, signature } => {
                self.partial_thinking_signatures
                    .entry(index)
                    .or_default()
                    .push_str(&signature);
            }
            StreamEvent::ContentBlockStop { index } => {
                let block = self.finish_content_block(index);
                while self.content_blocks.len() <= index {
                    self.content_blocks.push(ContentBlock::Text {
                        text: String::new(),
                    });
                }
                self.content_blocks[index] = block;
            }
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(sr) = stop_reason {
                    self.stop_reason = Some(sr);
                }
                if let Some(u) = usage {
                    self.usage.merge(&u);
                }
            }
            StreamEvent::MessageStop | StreamEvent::Ping | StreamEvent::Error { .. } => {}
        }
    }

    fn push_thinking(&mut self, index: usize, thinking: &str, kind: ThinkingKind) {
        match self.partial_thinking_kinds.get(&index).copied() {
            Some(ThinkingKind::Summary) if kind == ThinkingKind::Hidden => {}
            Some(ThinkingKind::Hidden) if kind == ThinkingKind::Summary => {
                self.partial_thinking.insert(index, thinking.to_string());
                self.partial_thinking_kinds.insert(index, kind);
            }
            _ => {
                self.partial_thinking
                    .entry(index)
                    .or_default()
                    .push_str(thinking);
                self.partial_thinking_kinds.entry(index).or_insert(kind);
            }
        }
    }

    fn finish_content_block(&mut self, index: usize) -> ContentBlock {
        let block_type = self.block_types.get(&index).cloned().unwrap_or_default();
        match block_type.as_str() {
            "text" => ContentBlock::Text {
                text: self.partial_text.remove(&index).unwrap_or_default(),
            },
            "tool_use" => {
                let json_str = self.partial_json.remove(&index).unwrap_or_default();
                let arguments = parse_tool_arguments(&json_str);
                ContentBlock::ToolCall {
                    id: self.tool_call_id(index),
                    name: self.tool_call_names.remove(&index).unwrap_or_default(),
                    arguments,
                    provider_data: self
                        .provider_data
                        .remove(&index)
                        .unwrap_or(serde_json::Value::Null),
                }
            }
            "thinking" => ContentBlock::Thinking {
                thinking: self.partial_thinking.remove(&index).unwrap_or_default(),
                signature: self
                    .partial_thinking_signatures
                    .remove(&index)
                    .unwrap_or_default(),
                kind: self
                    .partial_thinking_kinds
                    .remove(&index)
                    .unwrap_or_default(),
            },
            "redacted_thinking" | "redactedThinking" => ContentBlock::RedactedThinking {
                data: self.redacted_thinking_data(index),
            },
            _ => ContentBlock::Unknown {
                block_type,
                data: self.unknown_block_data(index),
            },
        }
    }

    fn tool_call_id(&mut self, index: usize) -> String {
        self.tool_call_ids
            .remove(&index)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| generated_tool_call_id(index))
    }

    fn redacted_thinking_data(&mut self, index: usize) -> String {
        self.provider_data
            .remove(&index)
            .and_then(|value| match value {
                serde_json::Value::Object(mut map) => map.remove("data"),
                _ => None,
            })
            .and_then(|value| value.as_str().map(ToString::to_string))
            .unwrap_or_default()
    }

    /// Build the final completion response.
    ///
    /// # Errors
    ///
    /// Returns an error if message construction rejects the accumulated content.
    pub fn into_response(self) -> Result<super::CompletionResponse> {
        let content = if self.content_blocks.is_empty() {
            MessageContent::Text(String::new())
        } else {
            MessageContent::Blocks(self.content_blocks)
        };
        let provider_data = self.message_id.filter(|id| !id.is_empty()).map_or(
            serde_json::Value::Null,
            |id| serde_json::json!({ "providerMessageId": id }),
        );
        let message = Message::assistant_with_metadata(
            content,
            MessageMetadata {
                model: self.model,
                usage: Some(self.usage.clone()),
                stop_reason: self.stop_reason.clone(),
                provider_data,
            },
        );

        Ok(super::CompletionResponse {
            message,
            usage: self.usage,
            stop_reason: self.stop_reason.unwrap_or(StopReason::EndTurn),
        })
    }

    /// Build a cancelled response from the stream content accumulated so far.
    ///
    /// # Errors
    ///
    /// Returns an error if message construction rejects the accumulated content.
    pub fn into_cancelled_response(
        mut self,
        fallback_model: &str,
    ) -> Result<super::CompletionResponse> {
        self.finish_open_blocks();
        self.discard_tool_call_blocks();
        if self.model.is_none() && !fallback_model.is_empty() {
            self.model = Some(fallback_model.to_string());
        }
        self.stop_reason = Some(StopReason::Cancelled);
        self.into_response()
    }

    /// Get accumulated text so far (for streaming display).
    #[must_use]
    pub fn current_text(&self) -> String {
        self.partial_text.values().cloned().collect()
    }

    fn finish_open_blocks(&mut self) {
        let mut pending = BTreeSet::new();
        pending.extend(self.block_types.keys().copied());
        pending.extend(self.partial_text.keys().copied());
        pending.extend(self.partial_json.keys().copied());
        pending.extend(self.partial_thinking.keys().copied());
        pending.extend(self.partial_thinking_signatures.keys().copied());

        for index in pending {
            let has_pending_content = self.partial_text.contains_key(&index)
                || self.partial_json.contains_key(&index)
                || self.partial_thinking.contains_key(&index)
                || self.partial_thinking_signatures.contains_key(&index);
            let has_final_block = self.content_blocks.get(index).is_some();
            if has_final_block && !has_pending_content {
                continue;
            }

            let block = self.finish_content_block(index);
            while self.content_blocks.len() <= index {
                self.content_blocks.push(ContentBlock::Text {
                    text: String::new(),
                });
            }
            self.content_blocks[index] = block;
        }
    }

    fn discard_tool_call_blocks(&mut self) {
        self.content_blocks
            .retain(|block| !matches!(block, ContentBlock::ToolCall { .. }));
    }

    fn unknown_block_data(&mut self, index: usize) -> serde_json::Map<String, serde_json::Value> {
        let mut data = self
            .provider_data
            .remove(&index)
            .and_then(|value| match value {
                serde_json::Value::Object(map) => Some(map),
                _ => None,
            })
            .unwrap_or_default();

        if let Some(text) = self.partial_text.remove(&index) {
            data.insert("text".into(), serde_json::Value::String(text));
        }
        if let Some(partial_json) = self.partial_json.remove(&index) {
            data.insert(
                "partialJson".into(),
                serde_json::Value::String(partial_json),
            );
        }
        if let Some(thinking) = self.partial_thinking.remove(&index) {
            data.insert("thinking".into(), serde_json::Value::String(thinking));
        }
        if let Some(signature) = self.partial_thinking_signatures.remove(&index) {
            data.insert("signature".into(), serde_json::Value::String(signature));
        }

        data
    }
}

fn generated_tool_call_id(index: usize) -> String {
    let sequence = NEXT_GENERATED_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    format!("generated-tool-{timestamp}-{sequence}-{index}")
}

impl Default for StreamAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_block_preserves_provider_data() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("gemini-tool-0".into()),
            name: Some("Read".into()),
            provider_data: serde_json::json!({
                "gemini": {
                    "functionCallId": "fc-1",
                    "thoughtSignature": "sig-1"
                }
            }),
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall {
            id, provider_data, ..
        } = &blocks[0]
        else {
            panic!("expected tool call");
        };
        assert_eq!(id, "gemini-tool-0");
        assert_eq!(provider_data["gemini"]["functionCallId"], "fc-1");
    }

    #[test]
    fn tool_call_block_gets_unique_generated_id_when_provider_omits_id() {
        let (id, name) = tool_call_with_provider_id(3, Some(String::new()));
        assert!(id.starts_with("generated-tool-"));
        assert!(id.ends_with("-3"));
        assert_eq!(name, "read_file");

        let (next_id, _) = tool_call_with_provider_id(3, None);
        assert_ne!(id, next_id);
    }

    #[test]
    fn tool_call_block_normalizes_null_arguments() {
        let arguments = tool_call_arguments_from("null");

        assert_eq!(arguments, serde_json::json!({}));
    }

    #[test]
    fn tool_call_block_normalizes_invalid_arguments() {
        let arguments = tool_call_arguments_from("{");

        assert_eq!(arguments, serde_json::json!({}));
    }

    #[test]
    fn cancelled_response_drops_unexecuted_tool_calls() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::TextDelta {
            index: 0,
            text: "before tool".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "tool_use".into(),
            id: Some("call-1".into()),
            name: Some("submit".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 1,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 1 });

        let response = accumulator.into_cancelled_response("test-model").unwrap();

        assert_eq!(response.stop_reason, StopReason::Cancelled);
        assert_eq!(response.message.display_text(), "before tool");
        assert!(!response.message.has_tool_call());
    }

    fn tool_call_arguments_from(partial_json: &str) -> serde_json::Value {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".into(),
            id: Some("call-1".into()),
            name: Some("Write".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: partial_json.into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall { arguments, .. } = &blocks[0] else {
            panic!("expected tool call");
        };
        arguments.clone()
    }

    fn tool_call_with_provider_id(index: usize, id: Option<String>) -> (String, String) {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index,
            block_type: "tool_use".into(),
            id,
            name: Some("read_file".into()),
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::InputJsonDelta {
            index,
            partial_json: "{}".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::ToolCall { id, name, .. } = &blocks[index] else {
            panic!("expected tool call");
        };
        (id.clone(), name.clone())
    }

    #[test]
    fn thinking_block_preserves_signature() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "thinking".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.process_event(StreamEvent::ThinkingSignatureDelta {
            index: 0,
            signature: "sig-1".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
            } if thinking == "reasoning" && signature == "sig-1" && *kind == ThinkingKind::Hidden
        ));
    }

    #[test]
    fn summary_thinking_replaces_hidden_reasoning_for_same_block() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "thinking".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "raw hidden chain".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "**Looking up context**\n\nNeed the second file.".into(),
            kind: ThinkingKind::Summary,
        });
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: " more raw hidden chain".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, kind, .. }
                if thinking == "**Looking up context**\n\nNeed the second file."
                    && *kind == ThinkingKind::Summary
        ));
    }

    #[test]
    fn redacted_thinking_block_preserves_data() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "redacted_thinking".into(),
            id: None,
            name: None,
            provider_data: serde_json::json!({
                "type": "redacted_thinking",
                "data": "encrypted-payload"
            }),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::RedactedThinking { data } if data == "encrypted-payload"
        ));
    }

    #[test]
    fn unknown_stream_block_preserves_raw_data() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "provider_block".into(),
            id: None,
            name: None,
            provider_data: serde_json::json!({
                "type": "provider_block",
                "providerField": true
            }),
        });
        accumulator.process_event(StreamEvent::TextDelta {
            index: 0,
            text: "payload".into(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        let ContentBlock::Unknown { block_type, data } = &blocks[0] else {
            panic!("expected unknown block");
        };
        assert_eq!(block_type, "provider_block");
        assert_eq!(data["providerField"], true);
        assert_eq!(data["text"], "payload");
    }
}
