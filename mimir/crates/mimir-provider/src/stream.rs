//! Stream accumulator: collects SSE stream events into a complete response.

use crate::tool_args::parse_tool_arguments;
use mimir_types::{
    ContentBlock, Message, MessageContent, MessageMetadata, ProviderMetadata, Result, StopReason,
    StreamEvent, ThinkingKind, Usage,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

static NEXT_GENERATED_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// MiniMax's internal channel delimiter must never appear in assistant text.
const MINIMAX_CONTROL_DELIMITER: &str = "]<]minimax[>[";

/// User-facing explanation for a leaked MiniMax control frame.
const MINIMAX_PROTOCOL_ERROR_TEXT: &str = "Provider returned malformed MiniMax tool-call protocol instead of a structured tool call or final response.";

/// Maximum raw MiniMax protocol characters retained in persisted diagnostics.
///
/// This keeps a malformed response from being duplicated without bound while retaining enough
/// provider output to diagnose framing failures. Unicode scalar values cap the encoded payload at
/// roughly 16 KiB.
const MINIMAX_PROTOCOL_DIAGNOSTIC_CHAR_LIMIT: usize = 4_096;

/// Characters retained before the first leaked MiniMax delimiter.
///
/// Keeping a small leading window provides framing context while reserving most of the diagnostic
/// budget for the malformed payload that follows the delimiter.
const MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS: usize = 512;

#[derive(Debug, PartialEq, Eq)]
struct MiniMaxProtocolDiagnostic {
    raw_text: String,
    original_char_count: usize,
    truncated: bool,
}

/// Accumulates streaming events into content blocks.
pub struct StreamAccumulator {
    content_blocks: BTreeMap<usize, ContentBlock>,
    partial_text: HashMap<usize, String>,
    partial_json: HashMap<usize, String>,
    partial_thinking: HashMap<usize, String>,
    partial_thinking_kinds: HashMap<usize, ThinkingKind>,
    partial_thinking_signatures: HashMap<usize, String>,
    thinking_started_at: HashMap<usize, Instant>,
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
            content_blocks: BTreeMap::new(),
            partial_text: HashMap::new(),
            partial_json: HashMap::new(),
            partial_thinking: HashMap::new(),
            partial_thinking_kinds: HashMap::new(),
            partial_thinking_signatures: HashMap::new(),
            thinking_started_at: HashMap::new(),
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
                if self
                    .block_types
                    .get(&index)
                    .is_some_and(|kind| kind == "thinking")
                {
                    self.thinking_started_at
                        .entry(index)
                        .or_insert_with(Instant::now);
                }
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
                if let Some(block) = self.finish_content_block(index) {
                    self.content_blocks.insert(index, block);
                }
            }
            StreamEvent::MessageDelta { stop_reason, usage } => {
                if let Some(sr) = stop_reason {
                    self.stop_reason = Some(sr);
                }
                if let Some(u) = usage {
                    self.usage.merge(&u);
                }
            }
            StreamEvent::MessageStop
            | StreamEvent::Ping
            | StreamEvent::CacheDecision(_)
            | StreamEvent::Error { .. } => {}
        }
    }

    fn push_thinking(&mut self, index: usize, thinking: &str, kind: ThinkingKind) {
        self.block_types
            .entry(index)
            .or_insert_with(|| "thinking".to_string());
        self.thinking_started_at
            .entry(index)
            .or_insert_with(Instant::now);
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

    fn finish_content_block(&mut self, index: usize) -> Option<ContentBlock> {
        let block_type = self.block_types.remove(&index).unwrap_or_default();
        match block_type.as_str() {
            "text" => Some(ContentBlock::Text {
                text: self.partial_text.remove(&index).unwrap_or_default(),
                provider_metadata: self.take_provider_metadata(index).0,
            }),
            "tool_use" => {
                let json_str = self.partial_json.remove(&index).unwrap_or_default();
                let arguments = parse_tool_arguments(&json_str);
                let (provider_metadata, provider_data) = self.take_provider_metadata(index);
                Some(ContentBlock::ToolCall {
                    invocation: None,
                    id: self.tool_call_id(index),
                    name: self.tool_call_names.remove(&index).unwrap_or_default(),
                    arguments,
                    provider_data,
                    provider_metadata,
                })
            }
            "thinking" => Some(ContentBlock::Thinking {
                thinking: self.partial_thinking.remove(&index).unwrap_or_default(),
                signature: self
                    .partial_thinking_signatures
                    .remove(&index)
                    .unwrap_or_default(),
                kind: self
                    .partial_thinking_kinds
                    .remove(&index)
                    .unwrap_or_default(),
                duration_ms: self.take_thinking_duration_ms(index),
                provider_metadata: self.take_provider_metadata(index).0,
            }),
            "redacted_thinking" | "redactedThinking" => Some(ContentBlock::RedactedThinking {
                data: self.redacted_thinking_data(index),
            }),
            _ => {
                self.partial_text.remove(&index);
                self.partial_json.remove(&index);
                self.partial_thinking.remove(&index);
                self.partial_thinking_kinds.remove(&index);
                self.partial_thinking_signatures.remove(&index);
                self.thinking_started_at.remove(&index);
                self.tool_call_ids.remove(&index);
                self.tool_call_names.remove(&index);
                self.provider_data.remove(&index);
                None
            }
        }
    }

    fn take_thinking_duration_ms(&mut self, index: usize) -> u64 {
        self.thinking_started_at
            .remove(&index)
            .map_or(0, |started_at| {
                u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
            })
    }

    fn tool_call_id(&mut self, index: usize) -> String {
        self.tool_call_ids
            .remove(&index)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| generated_tool_call_id(index))
    }
    fn take_provider_metadata(&mut self, index: usize) -> (ProviderMetadata, serde_json::Value) {
        let provider_data = self
            .provider_data
            .remove(&index)
            .unwrap_or(serde_json::Value::Null);
        match serde_json::from_value::<ProviderMetadata>(provider_data.clone()) {
            Ok(metadata) if !metadata.is_empty() => (metadata, serde_json::Value::Null),
            _ => (ProviderMetadata::default(), provider_data),
        }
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
    pub fn into_response(mut self) -> Result<super::CompletionResponse> {
        self.finish_open_blocks();
        let mut content_blocks = std::mem::take(&mut self.content_blocks)
            .into_values()
            .collect::<Vec<_>>();
        let protocol_diagnostic = minimax_protocol_diagnostic(&content_blocks);
        if protocol_diagnostic.is_some() {
            content_blocks = vec![ContentBlock::Text {
                text: MINIMAX_PROTOCOL_ERROR_TEXT.to_string(),
                provider_metadata: ProviderMetadata::default(),
            }];
            if self.stop_reason != Some(StopReason::Cancelled) {
                self.stop_reason = Some(StopReason::Error);
            }
        }
        let content = if content_blocks.is_empty() {
            MessageContent::Text(String::new())
        } else {
            MessageContent::Blocks(content_blocks)
        };
        let mut provider_data = serde_json::Map::new();
        if let Some(id) = self.message_id.filter(|id| !id.is_empty()) {
            provider_data.insert("providerMessageId".to_string(), id.into());
        }
        if let Some(diagnostic) = protocol_diagnostic {
            provider_data.insert(
                "providerProtocolError".to_string(),
                serde_json::json!({
                    "kind": "minimaxControlDelimiter",
                    "rawText": diagnostic.raw_text,
                    "originalCharCount": diagnostic.original_char_count,
                    "truncated": diagnostic.truncated,
                }),
            );
        }
        let provider_data = if provider_data.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::Object(provider_data)
        };
        let response_stop_reason = self.stop_reason.clone().unwrap_or(StopReason::EndTurn);
        let message = Message::assistant_with_metadata(
            content,
            MessageMetadata {
                model: self.model,
                usage: Some(self.usage.clone()),

                request_token_anchor: None,
                stop_reason: self.stop_reason.clone(),
                provider_data,
            },
        );

        Ok(super::CompletionResponse {
            message,
            usage: self.usage,
            stop_reason: response_stop_reason,
        })
    }
    /// Returns usage observed so far without consuming incomplete stream content.
    #[must_use]
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    #[must_use]
    pub fn has_output(&self) -> bool {
        !self.content_blocks.is_empty()
            || !self.partial_text.is_empty()
            || !self.partial_thinking.is_empty()
            || !self.partial_thinking_signatures.is_empty()
            || !self.thinking_started_at.is_empty()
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
            let has_final_block = self.content_blocks.contains_key(&index);
            if has_final_block && !has_pending_content {
                continue;
            }

            if let Some(block) = self.finish_content_block(index) {
                self.content_blocks.insert(index, block);
            }
        }
    }

    fn discard_tool_call_blocks(&mut self) {
        self.content_blocks
            .retain(|_, block| !matches!(block, ContentBlock::ToolCall { .. }));
    }
}

fn minimax_protocol_diagnostic(
    content_blocks: &[ContentBlock],
) -> Option<MiniMaxProtocolDiagnostic> {
    let delimiter_chars = MINIMAX_CONTROL_DELIMITER.chars().count();
    let mut leading_context = VecDeque::with_capacity(MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS);
    let mut raw_text: Option<String> = None;
    let mut raw_char_count = 0;
    let mut original_char_count = 0;

    for character in content_blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .flat_map(str::chars)
    {
        original_char_count += 1;

        if let Some(text) = raw_text.as_mut() {
            if raw_char_count < MINIMAX_PROTOCOL_DIAGNOSTIC_CHAR_LIMIT {
                text.push(character);
                raw_char_count += 1;
            }
            continue;
        }

        leading_context.push_back(character);
        if leading_context.len() > MINIMAX_PROTOCOL_DIAGNOSTIC_LEADING_CHARS {
            leading_context.pop_front();
        }

        let delimiter_found = leading_context.len() >= delimiter_chars
            && leading_context
                .iter()
                .rev()
                .take(delimiter_chars)
                .copied()
                .eq(MINIMAX_CONTROL_DELIMITER.chars().rev());
        if delimiter_found {
            raw_char_count = leading_context.len();
            raw_text = Some(leading_context.iter().collect::<String>());
        }
    }

    raw_text.map(|raw_text| MiniMaxProtocolDiagnostic {
        raw_text,
        original_char_count,
        truncated: raw_char_count < original_char_count,
    })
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
    fn malformed_tool_call_arguments_normalize_to_empty_object() {
        for partial_json in ["null", "{"] {
            assert_eq!(
                tool_call_arguments_from(partial_json),
                serde_json::json!({}),
                "partial JSON: {partial_json}"
            );
        }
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

    #[test]
    fn leaked_minimax_control_protocol_is_not_a_completed_turn() {
        let text = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"shell\">\n]<]minimax[>[</tool_call>";

        let response = text_response(text);

        assert_eq!(response.stop_reason, StopReason::Error);
        assert_eq!(response.message.display_text(), MINIMAX_PROTOCOL_ERROR_TEXT);
        assert!(!response.message.display_text().contains(text));
        assert_eq!(
            response.message.metadata().and_then(|metadata| {
                metadata.provider_data["providerProtocolError"]["rawText"]
                    .as_str()
                    .map(ToString::to_string)
            }),
            Some(text.to_string())
        );
        assert_eq!(
            response.message.metadata().map(|metadata| {
                metadata.provider_data["providerProtocolError"]["truncated"].clone()
            }),
            Some(serde_json::json!(false))
        );
        assert_eq!(
            response
                .message
                .metadata()
                .expect("assistant response should have metadata")
                .stop_reason,
            Some(StopReason::Error)
        );
    }

    #[test]
    fn minimax_protocol_diagnostic_is_bounded_around_the_delimiter() {
        let text = format!(
            "{}{}{}",
            "before".repeat(2_000),
            MINIMAX_CONTROL_DELIMITER,
            "after".repeat(2_000)
        );

        let response = text_response(&text);
        let diagnostic = &response
            .message
            .metadata()
            .expect("assistant response should have metadata")
            .provider_data["providerProtocolError"];
        let raw_text = diagnostic["rawText"]
            .as_str()
            .expect("protocol diagnostic should retain a raw-text preview");

        assert!(raw_text.contains(MINIMAX_CONTROL_DELIMITER));
        assert!(raw_text.chars().count() <= MINIMAX_PROTOCOL_DIAGNOSTIC_CHAR_LIMIT);
        assert_eq!(diagnostic["truncated"], true);
        assert_eq!(diagnostic["originalCharCount"], text.chars().count());
    }

    #[test]
    fn ordinary_xml_tool_call_text_remains_a_valid_completed_turn() {
        let text = "The provider documentation uses `<tool_call>...</tool_call>` as an example.";

        let response = text_response(text);

        assert_eq!(response.stop_reason, StopReason::EndTurn);
        assert_eq!(response.message.display_text(), text);
    }

    fn text_response(text: &str) -> crate::CompletionResponse {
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
            text: text.to_string(),
        });
        accumulator.process_event(StreamEvent::ContentBlockStop { index: 0 });
        accumulator.process_event(StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::EndTurn),
            usage: None,
        });
        accumulator.into_response().unwrap()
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
        let ContentBlock::ToolCall { id, name, .. } = &blocks[0] else {
            panic!("expected tool call");
        };
        (id.clone(), name.clone())
    }

    #[test]
    fn response_settles_unstopped_thinking_with_required_duration() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.thinking_started_at.insert(
            0,
            Instant::now()
                .checked_sub(std::time::Duration::from_millis(1_250))
                .unwrap(),
        );

        let response = accumulator.into_response().unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { duration_ms, .. } if *duration_ms >= 1_250
        ));
    }

    #[test]
    fn cancelled_response_settles_unstopped_thinking_with_required_duration() {
        let mut accumulator = StreamAccumulator::new();
        accumulator.process_event(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "reasoning".into(),
            kind: ThinkingKind::Hidden,
        });
        accumulator.thinking_started_at.insert(
            0,
            Instant::now()
                .checked_sub(std::time::Duration::from_millis(1_250))
                .unwrap(),
        );

        let response = accumulator.into_cancelled_response("test-model").unwrap();
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("expected block content");
        };
        assert_eq!(response.stop_reason, StopReason::Cancelled);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { duration_ms, .. } if *duration_ms >= 1_250
        ));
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
                ..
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
}
