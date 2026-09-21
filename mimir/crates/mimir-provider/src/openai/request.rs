//! `OpenAI` request construction helpers.

use crate::body_params::apply_body_params;
use crate::registry::{ReasoningEffort, ThinkingLevelMap};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use crate::{Auth, CompletionRequest, ToolChoice};
use mimir_types::{ContentBlock, Message, MessageContent};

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

fn chat_messages(
    request: &CompletionRequest,
    replay_reasoning_content: bool,
) -> Vec<serde_json::Value> {
    let mut messages = Vec::new();
    if let Some(system) = &request.instructions.stable {
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));
    }

    let mut tool_image_messages = Vec::new();
    for message in &request.messages {
        // Chat Completions requires every parallel tool result before a user message.
        if !matches!(message, Message::ToolResult(_)) {
            messages.append(&mut tool_image_messages);
        }
        match message {
            Message::User(_) => messages.push(serde_json::json!({
                "role": "user",
                "content": user_content(message),
            })),
            Message::Assistant(assistant) => {
                let tool_calls = assistant_tool_calls(&assistant.content);
                let reasoning = replay_reasoning_content
                    .then(|| assistant_reasoning(&assistant.content))
                    .filter(|text| !text.is_empty());
                let mut api_message = serde_json::json!({
                    "role": "assistant",
                    "content": message.model_text(),
                });
                if !tool_calls.is_empty() {
                    api_message["tool_calls"] = serde_json::json!(tool_calls);
                    if api_message["content"] == "" {
                        api_message
                            .as_object_mut()
                            .expect("message object")
                            .remove("content");
                    }
                }
                if let Some(reasoning) = reasoning {
                    api_message["reasoning_content"] = serde_json::json!(reasoning);
                }
                messages.push(api_message);
            }
            Message::System(_) => messages.push(serde_json::json!({
                "role": "system",
                "content": message.model_text(),
            })),
            Message::ToolResult(result) => {
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "content": result.model_content_text(),
                }));
                if let mimir_types::ToolResultContent::Blocks(blocks) = &result.content {
                    let images: Vec<_> = blocks.iter().filter_map(image_content).collect();
                    if !images.is_empty() {
                        let mut content = vec![serde_json::json!({
                            "type": "text",
                            "text": format!(
                                "Images from tool result {} ({}):",
                                result.tool_call_id, result.tool_name
                            ),
                        })];
                        content.extend(images);
                        tool_image_messages.push(serde_json::json!({
                            "role": "user",
                            "content": content,
                        }));
                    }
                }
            }
        }
    }
    messages.append(&mut tool_image_messages);
    if let Some(context) = request.request_local_instructions() {
        messages.push(serde_json::json!({
            "role": "user",
            "content": context,
        }));
    }
    messages
}

pub(crate) fn build_body_with_params(
    request: &CompletionRequest,
    model: &str,
    replay_reasoning_content: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let api_messages = chat_messages(request, replay_reasoning_content);
    let mut body = serde_json::json!({
        "model": model,
        "messages": api_messages,
        "max_tokens": request.max_tokens,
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

    apply_body_params(
        &mut body,
        body_params,
        CHAT_COMPLETIONS_RESERVED_BODY_PARAMS,
    );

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
    match request.options.tool_choice {
        ToolChoice::Auto => {}
        ToolChoice::None => body["tool_choice"] = serde_json::json!("none"),
        ToolChoice::Required => body["tool_choice"] = serde_json::json!("required"),
    }
}

const CHAT_COMPLETIONS_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "prompt_cache_key",
    "session_id",
    "cache_prompt",
];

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
    let prompt_cache_key = request
        .options
        .cache_affinity
        .prompt_cache_key
        .as_deref()
        .filter(|key| !key.trim().is_empty());

    if let Some(prompt_cache_key) = prompt_cache_key {
        body["prompt_cache_key"] = serde_json::json!(prompt_cache_key);
    }

    if let Some(session_id) = request
        .options
        .cache_affinity
        .provider_session_id
        .as_deref()
        .filter(|session_id| !session_id.trim().is_empty())
    {
        body["session_id"] = serde_json::json!(session_id);
    }

    if request.options.local_cache_prompt {
        body["cache_prompt"] = serde_json::json!(true);
    }
}

fn user_content(message: &Message) -> serde_json::Value {
    let Some(MessageContent::Blocks(blocks)) = message.content() else {
        return serde_json::json!(message.model_text());
    };
    if !blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::Image { .. }))
    {
        return serde_json::json!(message.model_text());
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "text", "text": text }));
    }
    content.extend(blocks.iter().filter_map(image_content));
    serde_json::Value::Array(content)
}

fn image_content(block: &ContentBlock) -> Option<serde_json::Value> {
    let ContentBlock::Image { source } = block else {
        return None;
    };
    let mut image_url = serde_json::json!({
        "url": crate::multimodal::image_source_data_url(source)?,
    });
    if let Some(detail) = source.detail {
        image_url["detail"] = serde_json::json!(detail.as_str());
    }
    Some(serde_json::json!({
        "type": "image_url",
        "image_url": image_url,
    }))
}

fn reasoning_effort(
    request: &CompletionRequest,
    _model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<String> {
    let effort = requested_reasoning_effort(request)?;
    thinking_level_map?.map(effort)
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
                raw_arguments,
                ..
            } = block
            {
                Some(serde_json::json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": ProviderToolNameMapper::to_provider_name(name),
                        "arguments": tool_arguments_json(arguments, raw_arguments.as_deref()),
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
    use mimir_types::{ImageSource, ProviderMetadata, ThinkingKind};

    #[test]
    fn replay_reasoning_content_when_enabled() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::Thinking {
                thinking: "thinking".to_string(),
                signature: String::new(),
                kind: ThinkingKind::Hidden,
                duration_ms: 0,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
                provider_metadata: ProviderMetadata::default(),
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
                duration_ms: 0,

                provider_metadata: ProviderMetadata::default(),
            },
            ContentBlock::Text {
                text: "Hello".to_string(),
                provider_metadata: ProviderMetadata::default(),
            },
        ]));

        let body = build_body(&request, "openai", false, None, false);

        assert_eq!(body["messages"][0]["content"], "Hello");
        assert!(body["messages"][0]["reasoning_content"].is_null());
    }

    #[test]
    fn tool_result_images_follow_all_parallel_results() {
        for following_message in [
            None,
            Some(Message::assistant("seen")),
            Some(Message::user("next")),
        ] {
            let mut request = CompletionRequest::new("local");
            request.messages.push(Message::assistant_blocks(
                ["image-1", "text-2", "image-3"]
                    .into_iter()
                    .map(|id| ContentBlock::ToolCall {
                        raw_arguments: None,
                        id: id.to_string(),
                        name: "view_image".to_string(),
                        arguments: serde_json::json!({}),
                        invocation: None,
                        provider_data: serde_json::Value::Null,
                        provider_metadata: ProviderMetadata::default(),
                    })
                    .collect(),
            ));
            for id in ["image-1", "text-2", "image-3"] {
                let content = if id == "text-2" {
                    mimir_types::ToolResultContent::Text("plain result".to_string())
                } else {
                    mimir_types::ToolResultContent::Blocks(vec![
                        ContentBlock::Text {
                            text: "image result".to_string(),
                            provider_metadata: ProviderMetadata::default(),
                        },
                        ContentBlock::Image {
                            source: ImageSource {
                                source_type: "base64".to_string(),
                                media_type: Some("image/png".to_string()),
                                data: Some(id.to_string()),
                                url: None,
                                detail: Some(mimir_types::ImageDetail::High),
                            },
                        },
                    ])
                };
                request.messages.push(Message::tool_result_with_details(
                    id, "view_image", content, false,
                    serde_json::json!({mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY: "inspect carefully"}),
                ));
            }
            if let Some(message) = following_message.clone() {
                request.messages.push(message);
            }
            let body = build_body(&request, "local", false, None, false);
            let messages = body["messages"].as_array().unwrap();
            assert_eq!(messages.len(), 6 + usize::from(following_message.is_some()));
            for (index, id) in ["image-1", "text-2", "image-3"].into_iter().enumerate() {
                assert_eq!(messages[index + 1]["role"], "tool");
                assert_eq!(messages[index + 1]["tool_call_id"], id);
                assert_eq!(
                    messages[index + 1]["content"],
                    if id == "text-2" {
                        "plain result\n\ninspect carefully"
                    } else {
                        "image result\n\ninspect carefully"
                    }
                );
            }
            for (index, id) in ["image-1", "image-3"].into_iter().enumerate() {
                let image_message = &messages[index + 4];
                assert_eq!(image_message["role"], "user");
                assert_eq!(
                    image_message["content"][0]["text"],
                    format!("Images from tool result {id} (view_image):")
                );
                assert_eq!(
                    image_message["content"][1],
                    serde_json::json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:image/png;base64,{id}"), "detail": "high"},
                    })
                );
            }
            if let Some(message) = following_message {
                assert_eq!(messages[6]["content"], message.model_text());
            }
        }
    }

    #[test]
    fn tool_result_model_guidance_is_sent_to_model() {
        let mut request = CompletionRequest::new("local");
        request.messages.push(Message::tool_result_with_details(
            "tool-1",
            "edit_file",
            mimir_types::ToolResultContent::Text(
                "Anchor Beacon§old line no longer matches src/lib.rs.".to_string(),
            ),
            true,
            serde_json::json!({
                mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY:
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

                    detail: Some(mimir_types::ImageDetail::High),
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

        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["detail"],
            "high"
        );
    }

    #[test]
    fn request_local_context_is_sent_after_conversation_messages() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user("hello"));
        request.instructions.request_local =
            Some("<execution_state>now</execution_state>".to_string());

        let body = build_body(&request, "gpt-5.5", false, None, false);

        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][1]["role"], "user");
        assert!(
            body["messages"][1]["content"]
                .as_str()
                .unwrap()
                .contains("<execution_state>now</execution_state>")
        );
    }
    #[test]
    fn ollama_flash_models_serialize_max_reasoning_effort() {
        let map = ThinkingLevelMap::from_effort_values(["low", "high", "max"]);
        for model in ["glm-5.3-flash", "deepseek-v4.1-flash"] {
            let mut request = CompletionRequest::new(model);
            request.options.reasoning_effort = Some(ReasoningEffort::Max);
            let body = build_body(&request, model, false, Some(&map), false);
            assert_eq!(body["model"], model);
            assert_eq!(body["reasoning_effort"], "max");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    fn reasoning_controls_emit_expected_chat_completion_fields_matrix() {
        #[derive(Clone, Copy)]
        enum MapKind {
            ProviderDefault,
            Canonical,
            Glm,
            Override,
            None,
        }

        struct Case {
            label: &'static str,
            request_model: &'static str,
            target_model: &'static str,
            budget: Option<u32>,
            effort: Option<ReasoningEffort>,
            map: MapKind,
            thinking_toggle: bool,
            expected_effort: Option<&'static str>,
            expected_enable_thinking: Option<bool>,
        }

        let cases = [
            Case {
                label: "reasoning_budget_sets_openai_reasoning_effort_for_supported_models",
                request_model: "gpt-5.5",
                target_model: "gpt-5.5",
                budget: Some(8_192),
                effort: None,
                map: MapKind::ProviderDefault,
                thinking_toggle: false,
                expected_effort: Some("medium"),
                expected_enable_thinking: None,
            },
            Case {
                label: "glm52_reasoning_budget_uses_high_and_max_efforts::1024",
                request_model: "glm-5.2-urg",
                target_model: "glm-5.2-urg",
                budget: Some(1_024),
                effort: None,
                map: MapKind::Glm,
                thinking_toggle: false,
                expected_effort: Some("high"),
                expected_enable_thinking: None,
            },
            Case {
                label: "glm52_reasoning_budget_uses_high_and_max_efforts::4096",
                request_model: "glm-5.2-urg",
                target_model: "glm-5.2-urg",
                budget: Some(4_096),
                effort: None,
                map: MapKind::Glm,
                thinking_toggle: false,
                expected_effort: Some("high"),
                expected_enable_thinking: None,
            },
            Case {
                label: "glm52_reasoning_budget_uses_high_and_max_efforts::8192",
                request_model: "glm-5.2-urg",
                target_model: "glm-5.2-urg",
                budget: Some(8_192),
                effort: None,
                map: MapKind::Glm,
                thinking_toggle: false,
                expected_effort: Some("high"),
                expected_enable_thinking: None,
            },
            Case {
                label: "glm52_reasoning_budget_uses_high_and_max_efforts::32768",
                request_model: "glm-5.2-urg",
                target_model: "glm-5.2-urg",
                budget: Some(32_768),
                effort: None,
                map: MapKind::Glm,
                thinking_toggle: false,
                expected_effort: Some("max"),
                expected_enable_thinking: None,
            },
            Case {
                label: "max_reasoning_budget_sets_xhigh_effort_for_supported_models",
                request_model: "gpt-5.5",
                target_model: "gpt-5.5",
                budget: Some(32_768),
                effort: None,
                map: MapKind::Canonical,
                thinking_toggle: false,
                expected_effort: Some("xhigh"),
                expected_enable_thinking: None,
            },
            Case {
                label: "thinking_level_map_overrides_chat_completion_effort_labels",
                request_model: "openrouter/openai/gpt-5.5",
                target_model: "openrouter/openai/gpt-5.5",
                budget: Some(32_768),
                effort: None,
                map: MapKind::Override,
                thinking_toggle: false,
                expected_effort: Some("max"),
                expected_enable_thinking: None,
            },
            Case {
                label: "thinking_toggle_emits_enable_thinking_without_reasoning_effort::high",
                request_model: "qwen3.7-max",
                target_model: "qwen3.7-max",
                budget: None,
                effort: Some(ReasoningEffort::High),
                map: MapKind::None,
                thinking_toggle: true,
                expected_effort: None,
                expected_enable_thinking: Some(true),
            },
            Case {
                label: "thinking_toggle_emits_enable_thinking_without_reasoning_effort::off",
                request_model: "qwen3.7-max",
                target_model: "qwen3.7-max",
                budget: None,
                effort: Some(ReasoningEffort::Off),
                map: MapKind::None,
                thinking_toggle: true,
                expected_effort: None,
                expected_enable_thinking: Some(false),
            },
            Case {
                label: "reasoning_budget_is_omitted_for_non_reasoning_models",
                request_model: "gpt-4o",
                target_model: "gpt-4o",
                budget: Some(8_192),
                effort: None,
                map: MapKind::None,
                thinking_toggle: false,
                expected_effort: None,
                expected_enable_thinking: None,
            },
        ];

        for case in cases {
            let mut request = CompletionRequest::new(case.request_model);
            request.options.thinking_budget = case.budget;
            request.options.reasoning_effort = case.effort;
            let map = match case.map {
                MapKind::ProviderDefault => Some(ThinkingLevelMap::provider_default()),
                MapKind::Canonical => Some(ThinkingLevelMap::canonical()),
                MapKind::Glm => Some(ThinkingLevelMap::from_effort_values(["high", "max"])),
                MapKind::Override => Some(ThinkingLevelMap::from_effort_values([
                    "low", "medium", "high", "max",
                ])),
                MapKind::None => None,
            };

            let body = build_body(
                &request,
                case.target_model,
                false,
                map.as_ref(),
                case.thinking_toggle,
            );
            assert_eq!(
                body.get("reasoning_effort")
                    .and_then(serde_json::Value::as_str),
                case.expected_effort,
                "{}",
                case.label
            );
            assert_eq!(
                body.get("enable_thinking")
                    .and_then(serde_json::Value::as_bool),
                case.expected_enable_thinking,
                "{}",
                case.label
            );
        }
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
        params.insert(
            "prompt_cache_key".to_string(),
            serde_json::json!("unconfigured-cache-key"),
        );
        params.insert(
            "session_id".to_string(),
            serde_json::json!("unconfigured-session"),
        );
        params.insert("cache_prompt".to_string(), serde_json::json!(true));

        let body = build_body_with_params(&request, "local", false, None, false, &params);

        assert_eq!(body["model"], "local");
        assert_eq!(body["max_tokens"], request.max_tokens);
        assert_eq!(body["temperature"], 0.25);
        assert_eq!(body["top_p"], 0.95);
        assert_eq!(body["top_k"], 20);
        assert_eq!(body["min_p"], 0.0);
        assert!(body.get("prompt_cache_key").is_none());
        assert!(body.get("session_id").is_none());
        assert!(body.get("cache_prompt").is_none());
    }

    #[test]
    fn cache_hints_keep_cache_identity_separate_from_session_affinity() {
        let mut request = CompletionRequest::new("local");
        request.options.cache_affinity.prompt_cache_key = Some("mimir-main-abc123".to_string());
        request.options.cache_affinity.provider_session_id = Some("mimir-session".to_string());
        request.options.local_cache_prompt = true;

        let body = build_body(&request, "local", true, None, false);

        assert_eq!(body["prompt_cache_key"], "mimir-main-abc123");
        assert_eq!(body["session_id"], "mimir-session");
        assert_eq!(body["cache_prompt"], true);
    }

    #[test]
    fn disabled_tool_invocation_keeps_the_declared_schema() {
        let mut request = CompletionRequest::new("local");
        request.tools.push(mimir_types::ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        request.options.tool_choice = ToolChoice::None;

        let body = build_body(&request, "local", false, None, false);

        assert_eq!(body["tool_choice"], "none");
        assert_eq!(body["tools"][0]["function"]["name"], "read_file");
    }

    #[test]
    fn session_only_cache_hints_do_not_emit_prompt_cache_key() {
        let mut request = CompletionRequest::new("local");
        request.options.cache_affinity.provider_session_id = Some("mimir-session".to_string());

        let body = build_body(&request, "local", true, None, false);

        assert!(body.get("prompt_cache_key").is_none());
        assert_eq!(body["session_id"], "mimir-session");
    }

    #[test]
    fn tool_definitions_use_provider_safe_names() {
        let mut request = CompletionRequest::new("local");
        request.tools.push(mimir_types::ToolDefinition {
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
    fn tool_call_replay_serializes_arguments_matrix() {
        let cases = [
            (
                "tool_call_replay_preserves_null_arguments",
                serde_json::Value::Null,
                serde_json::Value::Null,
            ),
            (
                "tool_call_replay_preserves_object_arguments",
                serde_json::json!({ "file_path": "vm.js", "content": "code" }),
                serde_json::json!({ "file_path": "vm.js", "content": "code" }),
            ),
        ];

        for (label, arguments, expected_wire_arguments) in cases {
            let mut request = CompletionRequest::new("local");
            request
                .messages
                .push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: "call-1".to_string(),
                    name: "Write".to_string(),
                    arguments,
                    provider_data: serde_json::Value::Null,
                    provider_metadata: ProviderMetadata::default(),
                }]));

            let body = build_body(&request, "local", false, None, false);
            let wire_arguments = body["messages"][0]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .expect("wire arguments should be JSON text");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(wire_arguments)
                    .expect("wire arguments should contain valid JSON"),
                expected_wire_arguments,
                "{label}"
            );
        }
    }
}
