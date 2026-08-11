//! GoogleGenerativeAi stream parsing helpers.

use crate::{
    sse::{SseByteStream, SseRead},
    tool_names::ProviderToolNameMapper,
};
use cersei_types::{StopReason, StreamEvent, Usage};
use std::time::Duration;
use tokio::sync::mpsc;

use crate::STREAM_IDLE_TIMEOUT;

pub(crate) async fn run(
    client: reqwest::Client,
    req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
) {
    let Some(response) =
        crate::provider_http::execute_stream_request(&client, req, &tx, "GoogleGenerativeAi").await
    else {
        return;
    };
    if !response.status().is_success() {
        crate::provider_http::send_http_error(
            &tx,
            response,
            crate::provider_http::provider_response_failure,
        )
        .await;
        return;
    }

    let _ = tx
        .send(StreamEvent::MessageStart {
            id: String::new(),
            model: String::new(),
        })
        .await;
    parse_response(response, tx).await;
}

async fn parse_response(response: reqwest::Response, tx: mpsc::Sender<StreamEvent>) {
    parse_response_with_idle_timeout(response, tx, STREAM_IDLE_TIMEOUT).await;
}

async fn parse_response_with_idle_timeout(
    response: reqwest::Response,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) {
    parse_byte_stream_with_idle_timeout(response.bytes_stream(), tx, idle_timeout).await;
}

async fn parse_byte_stream_with_idle_timeout<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut lines = SseByteStream::new(stream, idle_timeout, "GoogleGenerativeAi");
    let mut state = GeminiStreamState::default();

    loop {
        let data = match lines.next_data_line(&tx).await {
            SseRead::Item(data) => data,
            SseRead::End => break,
            SseRead::Failed => return,
        };

        if data.is_empty() {
            continue;
        }
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data) {
            handle_chunk(&tx, &json, &mut state).await;
        }
    }

    let _ = tx.send(StreamEvent::MessageStop).await;
}

#[derive(Default)]
struct GeminiStreamState {
    block_index: usize,
    total_input_tokens: u64,
    total_output_tokens: u64,

    reasoning_tokens: u64,
    provider_total_tokens: u64,
    cache_read_tokens: u64,
    usage_metadata: serde_json::Value,
    saw_function_calls: bool,
}

async fn handle_chunk(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut GeminiStreamState,
) {
    if let Some(metadata) = json.get("usageMetadata") {
        state.usage_metadata = metadata.clone();
        state.total_input_tokens = metadata
            .get("promptTokenCount")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(state.total_input_tokens);
        state.total_output_tokens = metadata
            .get("candidatesTokenCount")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(state.total_output_tokens);

        state.reasoning_tokens = metadata
            .get("thoughtsTokenCount")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(state.reasoning_tokens);
        state.provider_total_tokens = metadata
            .get("totalTokenCount")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(state.provider_total_tokens);
        state.cache_read_tokens = metadata
            .get("cachedContentTokenCount")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(state.cache_read_tokens);
    }

    if let Some(candidates) = json.get("candidates").and_then(|value| value.as_array()) {
        for candidate in candidates {
            if let Some(parts) = candidate
                .get("content")
                .and_then(|content| content.get("parts"))
                .and_then(|parts| parts.as_array())
            {
                for part in parts {
                    handle_part(tx, part, state).await;
                }
            }

            let finish_reason = candidate
                .get("finishReason")
                .and_then(|value| value.as_str());
            if let Some(reason) = finish_reason {
                let stop = if state.saw_function_calls {
                    StopReason::ToolUse
                } else {
                    match reason {
                        "MAX_TOKENS" => StopReason::MaxTokens,
                        _ => StopReason::EndTurn,
                    }
                };
                let _ = tx
                    .send(StreamEvent::MessageDelta {
                        stop_reason: Some(stop),
                        usage: Some(Usage {
                            input_tokens: state.total_input_tokens,
                            output_tokens: state.total_output_tokens,
                            reasoning_tokens: state.reasoning_tokens,
                            cache_read_tokens: state.cache_read_tokens,
                            total_tokens: if state.provider_total_tokens > 0 {
                                state.provider_total_tokens
                            } else {
                                state
                                    .total_input_tokens
                                    .saturating_add(state.total_output_tokens)
                                    .saturating_add(state.reasoning_tokens)
                            },
                            provider_usage: gemini_usage_metadata(state),
                            ..Default::default()
                        }),
                    })
                    .await;
            }
        }
    }
}

fn gemini_usage_metadata(state: &GeminiStreamState) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if state.total_input_tokens > 0 {
        provider_usage.insert(
            "cache_prompt_tokens".to_string(),
            state.total_input_tokens.into(),
        );
    }
    if state.cache_read_tokens > 0 {
        provider_usage.insert(
            "cache_read_tokens".to_string(),
            state.cache_read_tokens.into(),
        );
    }
    if !state.usage_metadata.is_null() {
        provider_usage.insert("gemini".to_string(), state.usage_metadata.clone());
    }
    serde_json::Value::Object(provider_usage)
}

async fn handle_part(
    tx: &mpsc::Sender<StreamEvent>,
    part: &serde_json::Value,
    state: &mut GeminiStreamState,
) {
    if let Some(text) = part.get("text").and_then(|value| value.as_str()) {
        let index = state.block_index;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "text".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index,
                text: text.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
        state.block_index += 1;
    }

    if let Some(function_call) = part.get("functionCall") {
        state.saw_function_calls = true;
        let name = function_call
            .get("name")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string();
        let name = ProviderToolNameMapper::to_original_name(&name);
        let args = function_call
            .get("args")
            .cloned()
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let provider_data = gemini_provider_data(function_call, part);
        let index = state.block_index;
        let tool_id = gemini_function_call_id(function_call).map(ToOwned::to_owned);

        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "tool_use".into(),
                id: tool_id,
                name: Some(name),
                provider_data,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index,
                partial_json: serde_json::to_string(&args).unwrap_or_default(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
        state.block_index += 1;
    }
}

fn gemini_provider_data(
    function_call: &serde_json::Value,
    part: &serde_json::Value,
) -> serde_json::Value {
    let thought_signature = part
        .get("thoughtSignature")
        .and_then(|value| value.as_str())
        .unwrap_or("");
    let mut gemini_data = serde_json::Map::new();
    if let Some(fc_id) = gemini_function_call_id(function_call) {
        gemini_data.insert(
            "functionCallId".into(),
            serde_json::Value::String(fc_id.to_string()),
        );
    }
    if !thought_signature.is_empty() {
        gemini_data.insert(
            "thoughtSignature".into(),
            serde_json::Value::String(thought_signature.to_string()),
        );
    }
    if gemini_data.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!({ "gemini": gemini_data })
    }
}

fn gemini_function_call_id(function_call: &serde_json::Value) -> Option<&str> {
    function_call
        .get("id")
        .and_then(serde_json::Value::as_str)
        .filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[tokio::test]
    async fn function_call_names_decode_from_provider_safe_names() {
        let (tx, mut rx) = mpsc::channel(8);
        let mut state = GeminiStreamState::default();
        let provider_name = ProviderToolNameMapper::to_provider_name("Search-Files.v2");

        handle_part(
            &tx,
            &serde_json::json!({
                "functionCall": {
                    "name": provider_name,
                    "args": {"query": "needle"}
                }
            }),
            &mut state,
        )
        .await;
        drop(tx);

        let event = rx
            .recv()
            .await
            .expect("content block start should be emitted");
        let StreamEvent::ContentBlockStart { name, .. } = event else {
            panic!("expected content block start");
        };
        assert_eq!(name.as_deref(), Some("Search-Files.v2"));
    }
    #[tokio::test]
    async fn function_call_ids_follow_provider_presence_matrix() {
        let cases = [
            (
                "function_call_omits_synthetic_id_when_provider_has_no_id",
                serde_json::json!({
                    "functionCall": { "name": "read_file", "args": {} }
                }),
                None,
            ),
            (
                "function_call_uses_provider_id_when_present",
                serde_json::json!({
                    "functionCall": { "id": "fc-123", "name": "read_file", "args": {} }
                }),
                Some("fc-123"),
            ),
        ];

        for (label, part, expected_id) in cases {
            let (tx, mut rx) = mpsc::channel(8);
            let mut state = GeminiStreamState::default();
            handle_part(&tx, &part, &mut state).await;
            drop(tx);

            let event = rx
                .recv()
                .await
                .unwrap_or_else(|| panic!("{label}: content block start should be emitted"));
            let StreamEvent::ContentBlockStart { id, .. } = event else {
                panic!("{label}: expected content block start");
            };
            assert_eq!(id.as_deref(), expected_id, "{label}");
        }
    }

    #[tokio::test]
    async fn usage_metadata_extracts_cached_content_tokens() {
        let (tx, mut rx) = mpsc::channel(8);
        let mut state = GeminiStreamState::default();

        handle_chunk(
            &tx,
            &serde_json::json!({
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 4,
                    "thoughtsTokenCount": 3,
                    "totalTokenCount": 17,
                    "cachedContentTokenCount": 6
                },
                "candidates": [{
                    "finishReason": "STOP"
                }]
            }),
            &mut state,
        )
        .await;
        drop(tx);

        let Some(StreamEvent::MessageDelta {
            usage: Some(usage), ..
        }) = rx.recv().await
        else {
            panic!("usage delta should be emitted");
        };
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 4);

        assert_eq!(usage.reasoning_tokens, 3);
        assert_eq!(usage.total_tokens, 17);
        assert_eq!(usage.cache_read_tokens, 6);
        assert_eq!(usage.provider_usage["cache_prompt_tokens"], 10);
        assert_eq!(usage.provider_usage["gemini"]["cachedContentTokenCount"], 6);
    }

    #[tokio::test]
    async fn idle_stream_returns_retryable_error() {
        let stream = futures::stream::iter([Ok::<_, String>(
            b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n".to_vec(),
        )])
        .chain(futures::stream::pending());
        let (tx, mut rx) = mpsc::channel(8);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_millis(20)).await;

        let mut saw_text = false;
        let mut saw_timeout = false;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::TextDelta { text, .. } if text == "hi" => saw_text = true,
                StreamEvent::Error { failure }
                    if failure.message.contains("timed out") && failure.is_retryable() =>
                {
                    saw_timeout = true;
                }
                _ => {}
            }
        }

        assert!(saw_text);
        assert!(saw_timeout);
    }
}
