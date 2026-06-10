//! Gemini request construction helpers.

use crate::CompletionRequest;
use cersei_types::{ContentBlock, Message, MessageContent, ToolResultContent};
use std::collections::HashMap;

pub(crate) fn build_body(request: &CompletionRequest) -> serde_json::Value {
    let tool_name_map = tool_name_map(&request.messages);
    let mut contents = Vec::new();

    for msg in &request.messages {
        match msg {
            Message::User(_) => push_user(msg, &mut contents),
            Message::Assistant(_) => push_assistant(msg, &mut contents),
            Message::System(_) => {}
            Message::ToolResult(tool_result) => {
                let func_name = tool_name_map
                    .get(&tool_result.tool_call_id)
                    .cloned()
                    .unwrap_or_else(|| tool_result.tool_name.clone());
                contents.push(serde_json::json!({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": func_name,
                            "response": {
                                "content": tool_result_content_text(&tool_result.content),
                            },
                        },
                    }],
                }));
            }
        }
    }

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": request.max_tokens,
        },
    });

    if let Some(system) = &request.system {
        body["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system }],
        });
    }

    if let Some(temp) = request.temperature {
        body["generationConfig"]["temperature"] = serde_json::json!(temp);
    }

    if !request.stop_sequences.is_empty() {
        body["generationConfig"]["stopSequences"] = serde_json::json!(request.stop_sequences);
    }

    if !request.tools.is_empty() {
        let function_declarations = request
            .tools
            .iter()
            .map(|tool| {
                serde_json::json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                })
            })
            .collect::<Vec<_>>();
        body["tools"] = serde_json::json!([{
            "functionDeclarations": function_declarations,
        }]);
    }

    body["safetySettings"] = serde_json::json!([
        { "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH" },
    ]);

    body
}

fn tool_name_map(messages: &[Message]) -> HashMap<String, String> {
    messages
        .iter()
        .flat_map(|message| match message.content() {
            Some(MessageContent::Blocks(blocks)) => blocks
                .iter()
                .filter_map(|block| {
                    if let ContentBlock::ToolCall { id, name, .. } = block {
                        Some((id.clone(), name.clone()))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

fn push_user(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            if let ContentBlock::Text { text } = block {
                parts.push(serde_json::json!({ "text": text }));
            }
        }
    } else {
        parts.push(serde_json::json!({ "text": message.get_all_text() }));
    }

    if !parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": parts,
        }));
    }
}

fn push_assistant(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            match block {
                ContentBlock::Text { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::ToolCall {
                    name,
                    arguments,
                    provider_data,
                    ..
                } => parts.push(function_call_part(name, arguments, provider_data)),
                _ => {}
            }
        }
    } else {
        parts.push(serde_json::json!({ "text": message.get_all_text() }));
    }

    if !parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "model",
            "parts": parts,
        }));
    }
}

fn function_call_part(
    name: &str,
    arguments: &serde_json::Value,
    provider_data: &serde_json::Value,
) -> serde_json::Value {
    let mut function_call = serde_json::json!({
        "name": name,
        "args": arguments,
    });
    let mut part_obj = serde_json::Map::new();
    let gemini_data = provider_data.get("gemini");
    if let Some(fc_id) = gemini_data
        .and_then(|data| data.get("functionCallId"))
        .and_then(serde_json::Value::as_str)
    {
        function_call["id"] = serde_json::Value::String(fc_id.to_string());
    }
    part_obj.insert("functionCall".to_string(), function_call);
    if let Some(thought_signature) = gemini_data
        .and_then(|data| data.get("thoughtSignature"))
        .and_then(serde_json::Value::as_str)
    {
        part_obj.insert(
            "thoughtSignature".to_string(),
            serde_json::Value::String(thought_signature.to_string()),
        );
    }
    serde_json::Value::Object(part_obj)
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
