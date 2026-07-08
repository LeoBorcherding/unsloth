//! `OpenAI` request construction helpers.

use crate::registry::{ReasoningEffort, ThinkingLevelMap};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use crate::{Auth, CompletionRequest};
use cersei_types::{ContentBlock, Message, MessageContent};

use super::{supports_glm52_reasoning_effort, supports_reasoning_effort};

#[cfg(test)]
pub(crate) fn build_body(
    request: &CompletionRequest,
    model: &str,
    replay_reasoning_content: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) -> serde_json::Value {
    build_body_with_params(
        request,
        model,
        replay_reasoning_content,
        thinking_level_map,
        thinking_toggle,
        &serde_json::Map::new(),
    )
}

pub(crate) fn build_body_with_params(
    request: &CompletionRequest,
    model: &str,
    replay_reasoning_content: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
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
                    "content": user_content(msg),
                }));
            }
            Message::Assistant(message) => {
                let tool_calls = assistant_tool_calls(&message.content);
                let reasoning_content =
                    replay_reasoning_content.then(|| assistant_reasoning(&message.content));
                if tool_calls.is_empty() {
                    let mut assistant_message = serde_json::json!({
                        "role": "assistant",
                        "content": msg.model_text(),
                    });
                    if let Some(reasoning) = reasoning_content.filter(|text| !text.is_empty()) {
                        assistant_message["reasoning_content"] = serde_json::json!(reasoning);
                    }
                    api_messages.push(assistant_message);
                } else {
                    let mut assistant_message = serde_json::json!({
                        "role": "assistant",
                        "tool_calls": tool_calls,
                    });
                    let text = msg.model_text();
                    if !text.is_empty() {
                        assistant_message["content"] = serde_json::json!(text);
                    }
                    if let Some(reasoning) = reasoning_content.filter(|text| !text.is_empty()) {
                        assistant_message["reasoning_content"] = serde_json::json!(reasoning);
                    }
                    api_messages.push(assistant_message);
                }
            }
            Message::System(_) => {
                api_messages.push(serde_json::json!({
                    "role": "system",
                    "content": msg.model_text(),
                }));
            }
            Message::ToolResult(message) => {
                api_messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": message.model_content_text(),
                }));
            }
        }
    }
    if let Some(context) = request.request_context_text() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": context,
        }));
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

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }

    apply_thinking_options(
        &mut body,
        request,
        model,
        thinking_level_map,
        thinking_toggle,
    );

    apply_cache_hints(&mut body, request);

    apply_tools(&mut body, request);

    apply_body_params(&mut body, body_params);

    body
}

fn apply_tools(body: &mut serde_json::Value, request: &CompletionRequest) {
    if request.tools.is_empty() {
        return;
    }
    let tools = request
        .tools
        .iter()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": ProviderToolNameMapper::to_provider_name(&tool.name),
                    "description": tool.description,
                    "parameters": tool.input_schema,
                }
            })
        })
        .collect::<Vec<_>>();
    body["tools"] = serde_json::Value::Array(tools);
}

fn apply_body_params(
    body: &mut serde_json::Value,
    params: &serde_json::Map<String, serde_json::Value>,
) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    for (key, value) in params {
        if !is_reserved_body_param(key) {
            body.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
}

fn is_reserved_body_param(key: &str) -> bool {
    matches!(
        key,
        "model"
            | "messages"
            | "max_tokens"
            | "max_completion_tokens"
            | "stream"
            | "stream_options"
            | "tools"
    )
}

fn apply_thinking_options(
    body: &mut serde_json::Value,
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
) {
    if let Some(effort) = reasoning_effort(request, model, thinking_level_map) {
        body["reasoning_effort"] = serde_json::json!(effort);
    }
    if thinking_toggle && let Some(enabled) = thinking_toggle_enabled(request) {
        body["enable_thinking"] = serde_json::json!(enabled);
    }
}

fn apply_cache_hints(body: &mut serde_json::Value, request: &CompletionRequest) {
    if let Some(cache_family) = request
        .options
        .cache_hints
        .cache_family
        .as_deref()
        .filter(|family| !family.trim().is_empty())
    {
        body["prompt_cache_key"] = serde_json::json!(cache_family);
    }

    if let Some(session_id) = request
        .options
        .cache_hints
        .provider_session_id
        .as_deref()
        .filter(|session_id| !session_id.trim().is_empty())
    {
        body["session_id"] = serde_json::json!(session_id);
    }

    if request.options.cache_hints.local_cache_prompt == Some(true) {
        body["cache_prompt"] = serde_json::json!(true);
    }
}

fn user_content(message: &Message) -> serde_json::Value {
    let Some(MessageContent::Blocks(blocks)) = message.content() else {
        return serde_json::json!(message.model_text());
    };
    let image_urls = blocks
        .iter()
        .filter_map(crate::multimodal::image_block_data_url)
        .collect::<Vec<_>>();
    if image_urls.is_empty() {
        return serde_json::json!(message.model_text());
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "text", "text": text }));
    }
    content.extend(image_urls.into_iter().map(|url| {
        serde_json::json!({
            "type": "image_url",
            "image_url": { "url": url },
        })
    }));
    serde_json::Value::Array(content)
}

fn reasoning_effort(
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<String> {
    let effort = requested_reasoning_effort(request)?;
    if let Some(map) = thinking_level_map {
        return map.map(effort);
    }

    if !supports_reasoning_effort(model) {
        return None;
    }
    let raw = if supports_glm52_reasoning_effort(model) {
        glm52_reasoning_effort_for_budget(effort)
    } else {
        openai_reasoning_effort(effort)
    }?;
    Some(raw.to_string())
}

fn requested_reasoning_effort(request: &CompletionRequest) -> Option<ReasoningEffort> {
    request.options.reasoning_effort.or_else(|| {
        request
            .options
            .thinking_budget
            .map(ReasoningEffort::from_budget_tokens)
    })
}

fn thinking_toggle_enabled(request: &CompletionRequest) -> Option<bool> {
    requested_reasoning_effort(request).map(|effort| effort != ReasoningEffort::Off)
}

fn openai_reasoning_effort(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Off => None,
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::XHigh => Some("xhigh"),
    }
}

fn glm52_reasoning_effort_for_budget(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Off => None,
        ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => Some("high"),
        ReasoningEffort::XHigh => Some("max"),
    }
}

pub(crate) fn auth_header(auth: &Auth) -> Option<String> {
    match auth {
        Auth::ApiKey(key) | Auth::Bearer(key) => Some(format!("Bearer {key}")),
        Auth::None => None,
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
                        "name": ProviderToolNameMapper::to_provider_name(name),
                        "arguments": tool_arguments_json(arguments),
                    }
                }))
            } else {
                None
            }
        })
        .collect()
}

fn assistant_reasoning(content: &MessageContent) -> String {
    let MessageContent::Blocks(blocks) = content else {
        return String::new();
    };

    blocks
        .iter()
        .filter_map(|block| {
            if let ContentBlock::Thinking { thinking, .. } = block {
                Some(thinking.as_str())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_types::{ImageSource, ThinkingKind};

    #[test]
    fn replay_reasoning_content_when_enabled() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "thinking".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
            },
        ]));

        let body = build_body(&request, "local", true, None, false);

        assert_eq!(body["messages"][0]["content"], "Hello");
        assert_eq!(body["messages"][0]["reasoning_content"], "thinking");
    }

    #[test]
    fn omit_reasoning_content_when_replay_is_disabled() {
        let mut request = CompletionRequest::new("openai");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "thinking".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
            },
        ]));

        let body = build_body(&request, "openai", false, None, false);

        assert_eq!(body["messages"][0]["content"], "Hello");
        assert!(body["messages"][0]["reasoning_content"].is_null());
    }

    #[test]
    fn tool_result_model_guidance_is_sent_to_model() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::tool_result_with_details(
            "tool-1",
            "edit_file",
            cersei_types::ToolResultContent::Text(
                "Anchor Beacon§old line no longer matches src/lib.rs.".to_string(),
            ),
            true,
            serde_json::json!({
                cersei_types::TOOL_RESULT_MODEL_GUIDANCE_KEY:
                    "Call read_file on `src/lib.rs` with include_anchors=true to get current full-line anchors.",
            }),
        ));

        let body = build_body(&request, "local", false, None, false);

        assert_eq!(
            body["messages"][0]["content"],
            "Anchor Beacon§old line no longer matches src/lib.rs.\n\nCall read_file on `src/lib.rs` with include_anchors=true to get current full-line anchors."
        );
        assert_eq!(
            request.messages[0].display_text(),
            "Anchor Beacon§old line no longer matches src/lib.rs."
        );
        assert_eq!(
            request.messages[0].model_text(),
            "Anchor Beacon§old line no longer matches src/lib.rs.\n\nCall read_file on `src/lib.rs` with include_anchors=true to get current full-line anchors."
        );
    }

    #[test]
    fn user_image_blocks_are_sent_as_chat_completion_multimodal_content() {
        let mut request = CompletionRequest::new("local");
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

        let body = build_body(&request, "gpt-4o", false, None, false);

        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(body["messages"][0]["content"][0]["text"], "look [Image #1]");
        assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,abc123"
        );
    }

    #[test]
    fn request_local_context_is_sent_after_conversation_messages() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user("hello"));
        request.request_context = Some("<runtime_awareness>now</runtime_awareness>".to_string());

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][1]["role"], "system");
        assert!(
            body["messages"][1]["content"]
                .as_str()
                .unwrap()
                .contains("<runtime_awareness>now</runtime_awareness>")
        );
    }

    #[test]
    fn reasoning_budget_sets_openai_reasoning_effort_for_supported_models() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.thinking_budget = Some(8_192);

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["reasoning_effort"], "high");
    }

    #[test]
    fn service_tier_is_sent_for_chat_completions() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.openai.service_tier = Some(crate::OpenAiServiceTier::Flex);

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["service_tier"], "flex");
    }

    #[test]
    fn body_params_are_sent_without_overriding_core_fields() {
        let mut request = CompletionRequest::new("local");
        request.temperature = Some(0.25);
        let mut params = serde_json::Map::new();
        params.insert("temperature".to_string(), serde_json::json!(0.6));
        params.insert("top_p".to_string(), serde_json::json!(0.95));
        params.insert("top_k".to_string(), serde_json::json!(20));
        params.insert("min_p".to_string(), serde_json::json!(0.0));
        params.insert("model".to_string(), serde_json::json!("wrong"));
        params.insert("max_tokens".to_string(), serde_json::json!(1));

        let body = build_body_with_params(&request, "local", false, None, false, &params);

        assert_eq!(body["model"], "local");
        assert_eq!(body["max_tokens"], request.max_tokens);
        assert_eq!(body["temperature"], 0.25);
        assert_eq!(body["top_p"], 0.95);
        assert_eq!(body["top_k"], 20);
        assert_eq!(body["min_p"], 0.0);
    }

    #[test]
    fn cache_hints_emit_session_id_and_local_cache_prompt() {
        let mut request = CompletionRequest::new("local");
        request.options.cache_hints.cache_family = Some("mimir:v1:abc123".to_string());
        request.options.cache_hints.provider_session_id = Some("mimir-session".to_string());
        request.options.cache_hints.local_cache_prompt = Some(true);

        let body = build_body(&request, "local", true, None, false);

        assert_eq!(body["prompt_cache_key"], "mimir:v1:abc123");
        assert_eq!(body["session_id"], "mimir-session");
        assert_eq!(body["cache_prompt"], true);
    }

    #[test]
    fn glm52_reasoning_budget_uses_high_and_max_efforts() {
        let mut request = CompletionRequest::new("glm-5.2-urg");

        for (budget, effort) in [(1_024, "high"), (4_096, "high"), (8_192, "high")] {
            request.options.thinking_budget = Some(budget);
            let body = build_body(&request, "glm-5.2-urg", true, None, false);
            assert_eq!(body["reasoning_effort"], effort);
        }

        request.options.thinking_budget = Some(32_768);
        let body = build_body(&request, "glm-5.2-urg", true, None, false);
        assert_eq!(body["reasoning_effort"], "max");
    }

    #[test]
    fn max_reasoning_budget_sets_xhigh_effort_for_supported_models() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.thinking_budget = Some(32_768);

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["reasoning_effort"], "xhigh");
    }

    #[test]
    fn thinking_level_map_overrides_chat_completion_effort_labels() {
        let mut request = CompletionRequest::new("openrouter/openai/gpt-5.5");
        request.options.thinking_budget = Some(32_768);
        let map = ThinkingLevelMap::new(
            None,
            Some("low".to_string()),
            Some("medium".to_string()),
            Some("high".to_string()),
            Some("max".to_string()),
        );

        let body = build_body(
            &request,
            "openrouter/openai/gpt-5.5",
            false,
            Some(&map),
            false,
        );

        assert_eq!(body["reasoning_effort"], "max");
    }

    #[test]
    fn thinking_toggle_emits_enable_thinking_without_reasoning_effort() {
        let mut request = CompletionRequest::new("qwen3.7-max");
        request.options.reasoning_effort = Some(ReasoningEffort::High);

        let body = build_body(&request, "qwen3.7-max", false, None, true);

        assert_eq!(body["enable_thinking"], true);
        assert!(body["reasoning_effort"].is_null());

        request.options.reasoning_effort = Some(ReasoningEffort::Off);
        let body = build_body(&request, "qwen3.7-max", false, None, true);

        assert_eq!(body["enable_thinking"], false);
        assert!(body["reasoning_effort"].is_null());
    }

    #[test]
    fn reasoning_budget_is_omitted_for_non_reasoning_models() {
        let mut request = CompletionRequest::new("gpt-4o");
        request.options.thinking_budget = Some(8_192);

        let body = build_body(&request, "gpt-4o", false, None, false);

        assert!(body["reasoning_effort"].is_null());
    }

    #[test]
    fn tool_definitions_use_provider_safe_names() {
        let mut request = CompletionRequest::new("local");
        request.tools.push(cersei_types::ToolDefinition {
            name: "Search-Files.v2".to_string(),
            description: "Search files".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });

        let body = build_body(&request, "local", false, None, false);
        let name = body["tools"][0]["function"]["name"]
            .as_str()
            .expect("tool name should be present");

        assert_ne!(name, "Search-Files.v2");
        assert_eq!(
            ProviderToolNameMapper::to_original_name(name),
            "Search-Files.v2"
        );
    }

    #[test]
    fn tool_call_replay_normalizes_null_arguments() {
        let mut request = CompletionRequest::new("local");
        request
            .messages
            .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "Write".to_string(),
                arguments: serde_json::Value::Null,
                provider_data: serde_json::Value::Null,
            }]));

        let body = build_body(&request, "local", false, None, false);

        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
    }

    #[test]
    fn tool_call_replay_preserves_object_arguments() {
        let mut request = CompletionRequest::new("local");
        request
            .messages
            .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "Write".to_string(),
                arguments: serde_json::json!({ "file_path": "vm.js", "content": "code" }),
                provider_data: serde_json::Value::Null,
            }]));

        let body = build_body(&request, "local", false, None, false);

        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            "{\"content\":\"code\",\"file_path\":\"vm.js\"}"
        );
    }
}
