//! GoogleGenerativeAi request construction helpers.

use crate::CompletionRequest;
use crate::tool_names::ProviderToolNameMapper;
use cersei_types::{ContentBlock, ImageSource, Message, MessageContent, ToolResultMessage};
use std::collections::HashMap;

pub(crate) fn build_body(request: &CompletionRequest) -> serde_json::Value {
    let tool_name_map = tool_name_map(&request.messages);
    let contents = gemini_contents(&request.messages, &tool_name_map);

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": request.max_tokens,
        },
    });

    if let Some(system) = system_with_request_context(request) {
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
                    "name": ProviderToolNameMapper::to_provider_name(&tool.name),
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

fn system_with_request_context(request: &CompletionRequest) -> Option<String> {
    let system = request.system.as_deref().unwrap_or_default();
    let context = request.request_context_text();
    match (system.trim().is_empty(), context) {
        (true, None) => None,
        (false, None) => Some(system.to_string()),
        (true, Some(context)) => Some(context),
        (false, Some(context)) => Some(format!("{system}\n\n{context}")),
    }
}

fn gemini_contents(
    messages: &[Message],
    tool_name_map: &HashMap<String, String>,
) -> Vec<serde_json::Value> {
    let mut contents = Vec::new();
    let mut index = 0usize;
    while let Some(message) = messages.get(index) {
        if matches!(message, Message::ToolResult(_)) {
            let mut parts = Vec::new();
            while let Some(Message::ToolResult(tool_result)) = messages.get(index) {
                parts.push(function_response_part(tool_result, tool_name_map));
                index = index.saturating_add(1);
            }
            contents.push(serde_json::json!({
                "role": "user",
                "parts": parts,
            }));
            continue;
        }

        match message {
            Message::User(_) => push_user(message, &mut contents),
            Message::Assistant(_) => push_assistant(message, &mut contents),
            Message::System(_) | Message::ToolResult(_) => {}
        }
        index = index.saturating_add(1);
    }
    contents
}

fn function_response_part(
    tool_result: &ToolResultMessage,
    tool_name_map: &HashMap<String, String>,
) -> serde_json::Value {
    let func_name = tool_name_map
        .get(&tool_result.tool_call_id)
        .cloned()
        .unwrap_or_else(|| ProviderToolNameMapper::to_provider_name(&tool_result.tool_name));
    serde_json::json!({
        "functionResponse": {
            "name": func_name,
            "response": {
                "content": tool_result.model_content_text(),
            },
        },
    })
}

fn tool_name_map(messages: &[Message]) -> HashMap<String, String> {
    messages
        .iter()
        .flat_map(|message| match message.content() {
            Some(MessageContent::Blocks(blocks)) => blocks
                .iter()
                .filter_map(|block| {
                    if let ContentBlock::ToolCall { id, name, .. } = block {
                        Some((id.clone(), ProviderToolNameMapper::to_provider_name(name)))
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
            match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::Image { source } => {
                    if let Some(part) = image_part(source) {
                        parts.push(part);
                    }
                }
                ContentBlock::DisplayText { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => {}
            }
        }
    } else {
        parts.push(serde_json::json!({ "text": message.model_text() }));
    }

    if !parts.is_empty() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": parts,
        }));
    }
}

fn image_part(source: &ImageSource) -> Option<serde_json::Value> {
    if let Some(data) = source.data.as_deref().filter(|data| !data.is_empty()) {
        return Some(serde_json::json!({
            "inlineData": {
                "mimeType": crate::multimodal::image_source_media_type(source),
                "data": data,
            },
        }));
    }
    source
        .url
        .as_deref()
        .filter(|url| !url.is_empty())
        .map(|url| {
            serde_json::json!({
                "fileData": {
                    "mimeType": crate::multimodal::image_source_media_type(source),
                    "fileUri": url,
                },
            })
        })
}

fn push_assistant(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            match block {
                ContentBlock::Text { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::DisplayText { .. } => {}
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
        parts.push(serde_json::json!({ "text": message.model_text() }));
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
        "name": ProviderToolNameMapper::to_provider_name(name),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_definitions_and_replayed_calls_use_provider_safe_names() {
        let mut request = CompletionRequest::new("gemini");
        request.tools.push(cersei_types::ToolDefinition {
            name: "Search-Files.v2".to_string(),
            description: "Search files".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        request
            .messages
            .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "Search-Files.v2".to_string(),
                arguments: serde_json::json!({"query": "needle"}),
                provider_data: serde_json::Value::Null,
            }]));
        request.messages.push(Message::tool_result(
            "call-1",
            "Search-Files.v2",
            "ok",
            false,
        ));

        let body = build_body(&request);
        let declaration = body["tools"][0]["functionDeclarations"][0]["name"]
            .as_str()
            .expect("declaration name should exist");
        let replayed_call = body["contents"][0]["parts"][0]["functionCall"]["name"]
            .as_str()
            .expect("function call name should exist");
        let response = body["contents"][1]["parts"][0]["functionResponse"]["name"]
            .as_str()
            .expect("function response name should exist");

        assert_eq!(declaration, replayed_call);
        assert_eq!(replayed_call, response);
        assert_eq!(
            ProviderToolNameMapper::to_original_name(declaration),
            "Search-Files.v2"
        );
    }

    #[test]
    fn user_image_blocks_are_sent_as_inline_data_parts() {
        let mut request = CompletionRequest::new("gemini");
        request.messages.push(Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::ModelContext {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::Image {
                source: ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("abc123".to_string()),
                    url: None,
                },
            },
        ]));

        let body = build_body(&request);

        assert_eq!(body["contents"][0]["parts"][0]["text"], "look [Image #1]");
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(
            body["contents"][0]["parts"][1]["inlineData"]["data"],
            "abc123"
        );
    }

    #[test]
    fn parallel_tool_results_share_one_function_response_turn() {
        let mut request = CompletionRequest::new("gemini");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "a.rs"}),
                provider_data: serde_json::Value::Null,
            },
            ContentBlock::ToolCall {
                id: "call-2".to_string(),
                name: "grep".to_string(),
                arguments: serde_json::json!({"pattern": "needle"}),
                provider_data: serde_json::Value::Null,
            },
        ]));
        request.messages.push(Message::tool_result(
            "call-1",
            "read_file",
            "file output",
            false,
        ));
        request
            .messages
            .push(Message::tool_result("call-2", "grep", "grep output", false));

        let body = build_body(&request);
        let contents = body["contents"]
            .as_array()
            .expect("contents should be an array");

        assert_eq!(contents.len(), 2);
        assert_eq!(contents[0]["role"], "model");
        assert_eq!(contents[1]["role"], "user");
        let parts = contents[1]["parts"]
            .as_array()
            .expect("tool results should share one user turn");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["functionResponse"]["name"], "read_file");
        assert_eq!(parts[1]["functionResponse"]["name"], "grep");
    }
}
