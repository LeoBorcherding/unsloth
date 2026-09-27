//! GoogleGenerativeAi request construction helpers.

use crate::CompletionRequest;
use crate::body_params::apply_body_params;
use crate::registry::{ReasoningEffort, ThinkingLevelMap};
use crate::tool_names::ProviderToolNameMapper;
use mimir_types::{ContentBlock, ImageSource, Message, MessageContent, ToolResultMessage};
use std::collections::HashMap;

pub(crate) fn build_body(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let tool_name_map = tool_name_map(&request.messages);
    let mut contents = gemini_contents(&request.messages, &tool_name_map);
    if let Some(context) = request.request_local_instructions() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": [{ "text": context }],
        }));
    }

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": request.max_tokens,
        },
    });

    if let Some(system) = request.instructions.stable.as_deref() {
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

    if let Some(thinking_config) = thinking_config(request, thinking_level_map, thinking_toggle) {
        body["generationConfig"]["thinkingConfig"] = thinking_config;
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
        match request.options.tool_choice {
            crate::ToolChoice::Auto => {}
            crate::ToolChoice::None => {
                body["toolConfig"] = serde_json::json!({
                    "functionCallingConfig": { "mode": "NONE" }
                });
            }
            crate::ToolChoice::Required => {
                body["toolConfig"] = serde_json::json!({
                    "functionCallingConfig": { "mode": "ANY" }
                });
            }
        }
    }

    body["safetySettings"] = serde_json::json!([
        { "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH" },
        { "category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH" },
    ]);

    apply_google_body_params(&mut body, body_params);
    body
}

fn thinking_config(
    request: &CompletionRequest,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) -> Option<serde_json::Value> {
    let requested = request.options.reasoning_effort;
    let mapped_budget = requested.and_then(|effort| thinking_level_map?.budget(effort));
    let budget = mapped_budget.or(request.options.thinking_budget);
    let level = requested.and_then(|effort| thinking_level_map?.map(effort));
    let mut config = serde_json::Map::new();
    if requested == Some(ReasoningEffort::Off) {
        // Omission leaves Google's default thinking active; zero actually disables it.
        if thinking_toggle || mapped_budget == Some(0) {
            config.insert("thinkingBudget".into(), serde_json::json!(0));
        } else if let Some(level) = level {
            config.insert("thinkingLevel".into(), level);
        }
    } else if let Some(level) = level {
        config.insert("thinkingLevel".into(), level);
        config.insert("includeThoughts".into(), serde_json::json!(true));
    } else if let Some(budget) = budget {
        config.insert("thinkingBudget".into(), serde_json::json!(budget));
        config.insert("includeThoughts".into(), serde_json::json!(budget != 0));
    } else if thinking_toggle && requested.is_some() {
        config.insert("thinkingBudget".into(), serde_json::json!(-1));
        config.insert("includeThoughts".into(), serde_json::json!(true));
    }

    (!config.is_empty()).then_some(serde_json::Value::Object(config))
}

fn apply_google_body_params(
    body: &mut serde_json::Value,
    params: &serde_json::Map<String, serde_json::Value>,
) {
    let mut top_level_params = serde_json::Map::new();
    for (key, value) in params {
        if key == "generationConfig" {
            if let Some(params) = value.as_object() {
                apply_body_params(
                    &mut body["generationConfig"],
                    params,
                    GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS,
                );
            }
        } else if GOOGLE_GENERATION_CONFIG_BODY_PARAMS.contains(&key.as_str()) {
            let mut params = serde_json::Map::new();
            params.insert(key.clone(), value.clone());
            apply_body_params(
                &mut body["generationConfig"],
                &params,
                GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS,
            );
        } else {
            top_level_params.insert(key.clone(), value.clone());
        }
    }
    apply_body_params(body, &top_level_params, GOOGLE_RESERVED_BODY_PARAMS);
}

const GOOGLE_RESERVED_BODY_PARAMS: &[&str] = &[
    "contents",
    "systemInstruction",
    "tools",
    "toolConfig",
    "safetySettings",
    "generationConfig",
];

const GOOGLE_GENERATION_CONFIG_RESERVED_PARAMS: &[&str] =
    &["maxOutputTokens", "temperature", "stopSequences"];

const GOOGLE_GENERATION_CONFIG_BODY_PARAMS: &[&str] = &[
    "thinkingConfig",
    "topP",
    "topK",
    "candidateCount",
    "responseMimeType",
    "responseSchema",
];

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
                parts.extend(function_response_parts(tool_result, tool_name_map));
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
            // Gemini only supports system instructions outside history. Host
            // updates must retain their position after the stable prefix.
            Message::System(_) => contents.push(serde_json::json!({
                "role": "user",
                "parts": [{ "text": message.model_text() }],
            })),
            Message::ToolResult(_) => {}
        }
        index = index.saturating_add(1);
    }
    contents
}

fn function_response_parts(
    tool_result: &ToolResultMessage,
    tool_name_map: &HashMap<String, String>,
) -> Vec<serde_json::Value> {
    let func_name = tool_name_map
        .get(&tool_result.tool_call_id)
        .cloned()
        .unwrap_or_else(|| ProviderToolNameMapper::to_provider_name(&tool_result.tool_name));
    let mut parts = vec![serde_json::json!({
        "functionResponse": {
            "name": func_name,
            "response": {
                "content": tool_result.model_content_text(),
            },
        },
    })];
    if tool_result.has_model_images() {
        parts.extend(
            tool_result
                .model_content_blocks()
                .into_iter()
                .filter_map(|block| {
                    if let ContentBlock::Image { source } = block {
                        image_part(&source)
                    } else {
                        None
                    }
                }),
        );
    }
    parts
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
                ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::Image { source } => {
                    if let Some(part) = image_part(source) {
                        parts.push(part);
                    }
                    // Omit malformed images rather than failing the entire request
                }
                ContentBlock::DisplayText { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {}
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

/// Serializes image part for Gemini API.
/// Returns None for malformed or unprepared image sources.
/// No fileData URL fallback - only properly prepared base64 data is serialized.
fn image_part(source: &ImageSource) -> Option<serde_json::Value> {
    let media_type = crate::multimodal::image_source_media_type(source)?;
    let data = source.data.as_deref().filter(|data| !data.is_empty())?;

    Some(serde_json::json!({
        "inlineData": {
            "mimeType": media_type,
            "data": data,
        },
    }))
}

fn push_assistant(message: &Message, contents: &mut Vec<serde_json::Value>) {
    let mut parts = Vec::new();
    if let Some(MessageContent::Blocks(blocks)) = message.content() {
        for block in blocks {
            match block {
                ContentBlock::Text { text, .. } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::ModelContext { text } => {
                    parts.push(serde_json::json!({ "text": text }));
                }
                ContentBlock::DisplayText { .. } => {}
                ContentBlock::ToolCall {
                    name,
                    arguments,
                    raw_arguments,
                    provider_data,
                    ..
                } => parts.push(function_call_part(
                    name,
                    &crate::tool_args::tool_arguments_value(arguments, raw_arguments.as_deref()),
                    provider_data,
                )),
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
    fn reasoning_controls_do_not_confuse_omission_with_disabled() {
        use crate::registry::ThinkingLevelValue;
        let mut request = CompletionRequest::new("gemini");
        request.options.reasoning_effort = Some(ReasoningEffort::High);
        assert_eq!(thinking_config(&request, None, false), None);
        assert_eq!(
            thinking_config(&request, None, true).unwrap()["thinkingBudget"],
            -1
        );
        request.options.reasoning_effort = Some(ReasoningEffort::Off);
        assert_eq!(thinking_config(&request, None, false), None);
        assert_eq!(
            thinking_config(&request, None, true).unwrap()["thinkingBudget"],
            0
        );
        let mut map = ThinkingLevelMap::new(
            None,
            None,
            None,
            None,
            Some(ThinkingLevelValue::Budget(1234)),
            None,
            None,
        );
        request.options.reasoning_effort = Some(ReasoningEffort::High);
        let config = thinking_config(&request, Some(&map), false).unwrap();
        assert_eq!(config["thinkingBudget"], 1234);
        assert!(config.get("thinkingLevel").is_none());
        map.high = Some(ThinkingLevelValue::label("high"));
        let config = thinking_config(&request, Some(&map), false).unwrap();
        assert_eq!(config["thinkingLevel"], "high");
        assert!(config.get("thinkingBudget").is_none());
    }

    use mimir_types::ProviderMetadata;

    #[test]
    fn retained_system_context_preserves_the_chronological_prefix() {
        let mut request = CompletionRequest::new("gemini");
        request.instructions.stable = Some("stable instructions".into());
        request.messages = vec![Message::user("task"), Message::system("runtime baseline")];
        let first = build_test_body(&request);
        request.messages.extend([
            Message::assistant("working"),
            Message::system("runtime delta"),
        ]);
        let second = build_test_body(&request);
        assert_eq!(first["systemInstruction"], second["systemInstruction"]);
        assert!(
            second["contents"]
                .as_array()
                .unwrap()
                .starts_with(first["contents"].as_array().unwrap())
        );
        assert_eq!(second["contents"][1]["role"], "user");
        assert_eq!(
            second["contents"][1]["parts"][0]["text"],
            "runtime baseline"
        );
        assert_eq!(second["contents"][3]["parts"][0]["text"], "runtime delta");
    }

    fn build_test_body(request: &CompletionRequest) -> serde_json::Value {
        build_body(request, None, false, &serde_json::Map::new())
    }

    #[test]
    fn tool_definitions_and_replayed_calls_use_provider_safe_names() {
        let mut request = CompletionRequest::new("gemini");
        request.tools.push(mimir_types::ToolDefinition {
            name: "Search-Files.v2".to_string(),
            description: "Search files".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        request
            .messages
            .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: "call-1".to_string(),
                name: "Search-Files.v2".to_string(),
                arguments: serde_json::json!({"query": "needle"}),
                provider_data: serde_json::Value::Null,

                provider_metadata: ProviderMetadata::default(),
            }]));
        request.messages.push(Message::tool_result(
            "call-1",
            "Search-Files.v2",
            "ok",
            false,
        ));

        let body = build_test_body(&request);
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
    fn disabled_tool_invocation_keeps_the_declared_schema() {
        let mut request = CompletionRequest::new("gemini");
        request.tools.push(mimir_types::ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        request.options.tool_choice = crate::ToolChoice::None;

        let body = build_test_body(&request);

        assert_eq!(body["toolConfig"]["functionCallingConfig"]["mode"], "NONE");
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "read_file"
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

                    detail: Some(mimir_types::ImageDetail::High),
                },
            },
        ]));

        let body = build_test_body(&request);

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
                raw_arguments: None,
                invocation: None,
                id: "call-1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "a.rs"}),
                provider_data: serde_json::Value::Null,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: "call-2".to_string(),
                name: "grep".to_string(),
                arguments: serde_json::json!({"pattern": "needle"}),
                provider_data: serde_json::Value::Null,

                provider_metadata: ProviderMetadata::default(),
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

        let body = build_test_body(&request);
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

    #[test]
    fn thinking_level_map_emits_google_thinking_config() {
        let mut request = CompletionRequest::new("gemini");
        request.options.reasoning_effort = Some(ReasoningEffort::High);
        let map = ThinkingLevelMap::from_effort_values(["low", "medium", "high"]);

        let body = build_body(&request, Some(&map), false, &serde_json::Map::new());

        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "high"
        );
    }

    #[test]
    fn thinking_budget_emits_google_thinking_budget_without_effort_map() {
        let mut request = CompletionRequest::new("gemini");
        request.options.thinking_budget = Some(16_000);

        let body = build_body(&request, None, false, &serde_json::Map::new());

        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            16_000
        );
    }

    #[test]
    fn google_body_params_merge_generation_config_without_overriding_core_fields() {
        let request = CompletionRequest::new("gemini");
        let mut params = serde_json::Map::new();
        params.insert("maxOutputTokens".to_string(), serde_json::json!(1));
        params.insert(
            "thinkingConfig".to_string(),
            serde_json::json!({ "includeThoughts": true, "thinkingLevel": "high" }),
        );
        params.insert("cachedContent".to_string(), serde_json::json!("cache/123"));

        let body = build_body(&request, None, false, &params);

        assert_eq!(
            body["generationConfig"]["maxOutputTokens"],
            request.max_tokens
        );
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "high"
        );
        assert_eq!(body["cachedContent"], "cache/123");
    }
}
