//! OpenAI stream parsing helpers.

use cersei_types::{StopReason, StreamEvent, Usage};
use futures::StreamExt;
use tokio::sync::mpsc;

pub(crate) fn spawn(client: reqwest::Client, req: reqwest::Request, tx: mpsc::Sender<StreamEvent>) {
    tokio::spawn(async move {
        match client.execute(req).await {
            Ok(response) => {
                if !response.status().is_success() {
                    let status = response.status().as_u16();
                    let body = response.text().await.unwrap_or_default();
                    let _ = tx
                        .send(StreamEvent::Error {
                            message: format!("HTTP {status}: {body}"),
                        })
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
            Err(error) => {
                let _ = tx
                    .send(StreamEvent::Error {
                        message: error.to_string(),
                    })
                    .await;
            }
        }
    });
}

async fn parse_response(response: reqwest::Response, tx: mpsc::Sender<StreamEvent>) {
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut text_started = false;
    let mut tool_calls = std::collections::HashMap::<usize, (String, String, String)>::new();
    let mut has_tool_calls = false;
    let mut stop_reason = None;

    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) => {
                buffer.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(pos) = buffer.find('\n') {
                    let line = buffer[..pos].to_string();
                    buffer = buffer[pos + 1..].to_string();

                    if let Some(data) = line.strip_prefix("data: ") {
                        let data = data.trim();
                        if data == "[DONE]" {
                            finish_stream(
                                &tx,
                                &tool_calls,
                                text_started,
                                has_tool_calls,
                                stop_reason,
                            )
                            .await;
                            return;
                        }

                        if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                            if let Some(reason) =
                                handle_chunk(&tx, &json, &mut text_started, &mut tool_calls).await
                            {
                                stop_reason = Some(reason);
                            }
                            if json["choices"][0]["delta"]["tool_calls"].is_array() {
                                has_tool_calls = true;
                            }
                        }
                    }
                }
            }
            Err(error) => {
                let _ = tx
                    .send(StreamEvent::Error {
                        message: error.to_string(),
                    })
                    .await;
                return;
            }
        }
    }
}

async fn finish_stream(
    tx: &mpsc::Sender<StreamEvent>,
    tool_calls: &std::collections::HashMap<usize, (String, String, String)>,
    text_started: bool,
    has_tool_calls: bool,
    stop_reason: Option<StopReason>,
) {
    let base_index = usize::from(text_started);
    let mut tool_calls = tool_calls.iter().collect::<Vec<_>>();
    tool_calls.sort_by_key(|(idx, _)| *idx);

    for (idx, (id, name, args)) in tool_calls {
        let index = base_index + *idx;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "tool_use".into(),
                id: Some(id.clone()),
                name: Some(name.clone()),
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index,
                partial_json: args.clone(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }

    if text_started {
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
    }

    let stop = stop_reason.unwrap_or({
        if has_tool_calls {
            StopReason::ToolUse
        } else {
            StopReason::EndTurn
        }
    });
    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: Some(stop),
            usage: None,
        })
        .await;
    let _ = tx.send(StreamEvent::MessageStop).await;
}

async fn handle_chunk(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    text_started: &mut bool,
    tool_calls: &mut std::collections::HashMap<usize, (String, String, String)>,
) -> Option<StopReason> {
    let delta = &json["choices"][0]["delta"];
    let finish_reason = json["choices"][0]["finish_reason"]
        .as_str()
        .and_then(openai_stop_reason);

    if let Some(text) = delta["content"].as_str() {
        if !*text_started {
            *text_started = true;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
        }
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: text.to_string(),
            })
            .await;
    }

    if let Some(tc_array) = delta["tool_calls"].as_array() {
        for tool_call in tc_array {
            let idx = tool_call["index"]
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0);
            let entry = tool_calls.entry(idx).or_default();
            if let Some(id) = tool_call["id"].as_str() {
                entry.0 = id.to_string();
            }
            if let Some(name) = tool_call["function"]["name"].as_str() {
                entry.1 = name.to_string();
            }
            if let Some(args) = tool_call["function"]["arguments"].as_str() {
                entry.2.push_str(args);
            }
        }
    }

    if let Some(usage) = json["usage"].as_object() {
        let input_tokens = usage
            .get("prompt_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let output_tokens = usage
            .get("completion_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: finish_reason.clone(),
                usage: Some(Usage {
                    input_tokens,
                    output_tokens,
                    ..Default::default()
                }),
            })
            .await;
    }

    finish_reason
}

fn openai_stop_reason(reason: &str) -> Option<StopReason> {
    match reason {
        "stop" => Some(StopReason::EndTurn),
        "tool_calls" => Some(StopReason::ToolUse),
        "length" => Some(StopReason::MaxTokens),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn finish_reason_is_returned_without_usage_chunk() {
        let (tx, _rx) = mpsc::channel(4);
        let mut text_started = false;
        let mut tool_calls = std::collections::HashMap::new();
        let reason = handle_chunk(
            &tx,
            &serde_json::json!({
                "choices": [{
                    "delta": {},
                    "finish_reason": "length"
                }]
            }),
            &mut text_started,
            &mut tool_calls,
        )
        .await;

        assert_eq!(reason, Some(StopReason::MaxTokens));
    }
}
