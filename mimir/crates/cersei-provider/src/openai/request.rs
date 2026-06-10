//! OpenAI request construction helpers.

use crate::Auth;
use crate::CompletionRequest;
use cersei_types::{ContentBlock, Message, MessageContent, ToolResultContent};

pub(crate) fn build_body(request: &CompletionRequest, model: &str) -> serde_json::Value {
    let mut api_messages = Vec::new();

    if let Some(system) = &request.system {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));
    }

    for msg in &request.messages {
        match msg {
            Message::User(_) => {
                api_messages.push(serde_json::json!({
                    "role": "user",
                    "content": msg.get_all_text(),
                }));
            }
            Message::Assistant(message) => {
                let tool_calls = assistant_tool_calls(&message.content);
                if tool_calls.is_empty() {
                    api_messages.push(serde_json::json!({
                        "role": "assistant",
                        "content": msg.get_all_text(),
                    }));
                } else {
                    let mut assistant_message = serde_json::json!({
                        "role": "assistant",
                        "tool_calls": tool_calls,
                    });
                    let text = msg.get_all_text();
                    if !text.is_empty() {
                        assistant_message["content"] = serde_json::json!(text);
                    }
                    api_messages.push(assistant_message);
                }
            }
            Message::System(_) => {
                api_messages.push(serde_json::json!({
                    "role": "system",
                    "content": msg.get_all_text(),
                }));
            }
            Message::ToolResult(message) => {
                api_messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": tool_result_content_text(&message.content),
                }));
            }
        }
    }

    let use_new_param =
        model.starts_with("gpt-5") || model.starts_with("o1") || model.starts_with("o3");
    let token_field = if use_new_param {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };

    let mut body = serde_json::json!({
        "model": model,
        "messages": api_messages,
        token_field: request.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    if let Some(temp) = request.temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    }
                })
            })
            .collect::<Vec<_>>();
        body["tools"] = serde_json::Value::Array(tools);
    }

    body
}

pub(crate) fn auth_header(auth: &Auth) -> String {
    match auth {
        Auth::ApiKey(key) | Auth::Bearer(key) => format!("Bearer {key}"),
        Auth::OAuth { token, .. } => format!("Bearer {}", token.access_token),
        Auth::Custom(_) => String::new(),
    }
}

fn assistant_tool_calls(content: &MessageContent) -> Vec<serde_json::Value> {
    let MessageContent::Blocks(blocks) = content else {
        return Vec::new();
    };

    blocks
        .iter()
        .filter_map(|block| {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } = block
            {
                Some(serde_json::json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments.to_string(),
                    }
                }))
            } else {
                None
            }
        })
        .collect()
}

fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| {
                if let ContentBlock::Text { text } = block {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}
