//! Stream accumulator: collects SSE stream events into a complete response.

use cersei_types::*;
use std::collections::HashMap;

/// Accumulates streaming events into content blocks.
pub struct StreamAccumulator {
    content_blocks: Vec<ContentBlock>,
    partial_text: HashMap<usize, String>,
    partial_json: HashMap<usize, String>,
    partial_thinking: HashMap<usize, String>,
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
    pub fn new() -> Self {
        Self {
            content_blocks: Vec::new(),
            partial_text: HashMap::new(),
            partial_json: HashMap::new(),
            partial_thinking: HashMap::new(),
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
            StreamEvent::ThinkingDelta { index, thinking } => {
                self.partial_thinking
                    .entry(index)
                    .or_default()
                    .push_str(&thinking);
            }
            StreamEvent::ContentBlockStop { index } => {
                let block_type = self.block_types.get(&index).cloned().unwrap_or_default();
                let block = match block_type.as_str() {
                    "text" => ContentBlock::Text {
                        text: self.partial_text.remove(&index).unwrap_or_default(),
                    },
                    "tool_use" => {
                        let json_str = self.partial_json.remove(&index).unwrap_or_default();
                        let arguments =
                            serde_json::from_str(&json_str).unwrap_or(serde_json::Value::Null);
                        ContentBlock::ToolCall {
                            id: self.tool_call_ids.remove(&index).unwrap_or_default(),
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
                        signature: String::new(),
                    },
                    _ => ContentBlock::Text {
                        text: self.partial_text.remove(&index).unwrap_or_default(),
                    },
                };
                // Ensure we have enough slots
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
            StreamEvent::MessageStop => {}
            StreamEvent::Ping => {}
            StreamEvent::Error { .. } => {}
        }
    }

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

    /// Get accumulated text so far (for streaming display).
    pub fn current_text(&self) -> String {
        self.partial_text.values().cloned().collect()
    }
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
}
