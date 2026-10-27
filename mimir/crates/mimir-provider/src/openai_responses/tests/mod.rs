use super::*;

use crate::registry::{ReasoningEffort, ThinkingLevelValue};
use crate::tool_names::ProviderToolNameMapper;
use mimir_types::ImageSource;

mod errors;
mod support;
mod terminal;
mod text;
mod thinking;
mod tools;
mod upstream;

use support::{collect_response, event_stream};

#[test]
fn builds_responses_request_body() {
    let mut request = CompletionRequest::new("gpt-5.4");
    request.instructions.stable = Some("You are terse.".to_string());
    request.messages.push(Message::user("Hello"));
    request.max_tokens = 2048;
    request.temperature = Some(0.2);
    request.options.reasoning_effort = Some(ReasoningEffort::XHigh);
    request.options.openai.reasoning_summary = Some(OpenAiReasoningSummary::Concise);
    request.options.openai.service_tier = Some(OpenAiServiceTier::Flex);
    request.tools.push(ToolDefinition {
        name: "Search-Files.v2".to_string(),
        description: "Search files".to_string(),
        input_schema: serde_json::json!({"type": "object"}),
    });
    let map = ThinkingLevelMap::canonical();

    let body = build_body(
        &request,
        "gpt-5.4",
        true,
        Some(&map),
        &serde_json::Map::new(),
    );

    assert_eq!(body["model"], "gpt-5.4");
    assert_eq!(body["max_output_tokens"], 2048);
    assert_eq!(body["stream"], true);
    assert_eq!(body["store"], false);
    assert!((body["temperature"].as_f64().unwrap_or_default() - 0.2).abs() < 0.000_001);
    assert_eq!(body["reasoning"]["effort"], "xhigh");
    assert_eq!(body["reasoning"]["summary"], "concise");
    assert_eq!(body["service_tier"], "flex");
    assert_eq!(body["include"][0], "reasoning.encrypted_content");
    assert_eq!(body["input"][0]["role"], "developer");
    assert_eq!(body["input"][1]["content"][0]["text"], "Hello");
    assert_eq!(
        ProviderToolNameMapper::to_original_name(body["tools"][0]["name"].as_str().unwrap()),
        "Search-Files.v2"
    );

    assert_eq!(
        body["tools"][0].get("strict"),
        Some(&serde_json::Value::Bool(false))
    );
}

#[test]
fn disabled_tool_invocation_keeps_the_declared_schema() {
    let mut request = CompletionRequest::new("gpt-5.4");
    request.tools.push(ToolDefinition {
        name: "read_file".to_string(),
        description: "Read a file".to_string(),
        input_schema: serde_json::json!({"type": "object"}),
    });
    request.options.tool_choice = ToolChoice::None;

    let body = build_body(&request, "gpt-5.4", true, None, &serde_json::Map::new());

    assert_eq!(body["tool_choice"], "none");
    assert_eq!(body["tools"][0]["name"], "read_file");
}

#[test]
fn catalog_thinking_capability_selects_the_responses_instruction_role() {
    let mut request = CompletionRequest::new("catalog-thinking");
    request.instructions.stable = Some("Follow the instructions.".to_string());

    let mut thinking_catalog_model = crate::registry::ModelSpec::new("catalog-thinking");
    thinking_catalog_model.capabilities.thinking = true;
    let non_thinking_catalog_model = crate::registry::ModelSpec::new("catalog-nonthinking");

    let thinking_model = build_body(
        &request,
        &thinking_catalog_model.id,
        thinking_catalog_model.capabilities.thinking,
        thinking_catalog_model.thinking_level_map.as_ref(),
        &serde_json::Map::new(),
    );
    let non_thinking_model = build_body(
        &request,
        &non_thinking_catalog_model.id,
        non_thinking_catalog_model.capabilities.thinking,
        Some(&ThinkingLevelMap::canonical()),
        &serde_json::Map::new(),
    );

    assert_eq!(thinking_model["input"][0]["role"], "developer");
    assert_eq!(non_thinking_model["input"][0]["role"], "system");
}

#[test]
fn responses_user_image_blocks_are_sent_as_input_images() {
    let mut request = CompletionRequest::new("gpt-4o");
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

    let body = build_body(&request, "gpt-4o", false, None, &serde_json::Map::new());

    assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
    assert_eq!(body["input"][0]["content"][0]["text"], "look [Image #1]");
    assert_eq!(body["input"][0]["content"][1]["type"], "input_image");
    assert_eq!(
        body["input"][0]["content"][1]["image_url"],
        "data:image/png;base64,abc123"
    );

    assert_eq!(body["input"][0]["content"][1]["detail"], "high");
}

#[test]
fn explicit_thinking_map_can_override_xhigh() {
    let mut request = CompletionRequest::new("openrouter/openai/gpt-5.4");
    request.options.reasoning_effort = Some(ReasoningEffort::XHigh);
    let mut map = ThinkingLevelMap::canonical();
    map.xhigh = Some(ThinkingLevelValue::label("provider-extra-high"));

    let body = build_body(
        &request,
        "openrouter/openai/gpt-5.4",
        true,
        Some(&map),
        &serde_json::Map::new(),
    );

    assert_eq!(body["reasoning"]["effort"], "provider-extra-high");
}

#[test]
fn responses_body_params_are_sent_without_overriding_core_fields() {
    let request = CompletionRequest::new("gpt-5.4");
    let mut params = serde_json::Map::new();
    params.insert("model".to_string(), serde_json::json!("wrong-model"));
    params.insert("service_tier".to_string(), serde_json::json!("flex"));
    params.insert(
        "metadata".to_string(),
        serde_json::json!({ "mode": "fast" }),
    );

    let body = build_body(&request, "gpt-5.4", false, None, &params);

    assert_eq!(body["model"], "gpt-5.4");
    assert_eq!(body["service_tier"], "flex");
    assert_eq!(body["metadata"]["mode"], "fast");
}

#[test]
fn responses_body_params_cannot_inject_continuation() {
    let mut request = CompletionRequest::new("gpt-5.4");
    request.messages.push(Message::user("Full explicit input"));
    request.options.cache_affinity.prompt_cache_key = Some("shared-prefix".into());
    for conversation in [
        serde_json::json!("conv-config"),
        serde_json::json!({"id": "conv-config"}),
    ] {
        let params = serde_json::json!({
            "previous_response_id": "resp-config",
            "conversation": conversation,
            "prompt_cache_key": "config-cache"
        });
        let body = build_body(
            &request,
            "gpt-5.4",
            false,
            None,
            params.as_object().unwrap(),
        );
        assert!(body.get("previous_response_id").is_none());
        assert!(body.get("conversation").is_none());
        assert_eq!(body["prompt_cache_key"], "shared-prefix");
        assert_eq!(
            body["input"][0]["content"][0]["text"],
            "Full explicit input"
        );
    }
}

#[test]
fn responses_cache_hint_wire_fields_matrix() {
    let cases = [
        (
            "responses_request_includes_prompt_cache_key_hint",
            Some("mimir:v1:abc123"),
            None,
            Some("mimir:v1:abc123"),
        ),
        (
            "responses_request_keeps_cache_identity_separate_from_session_affinity",
            Some("mimir:v1:abc123"),
            Some("mimir-session"),
            Some("mimir:v1:abc123"),
        ),
        (
            "responses_session_only_cache_hints_do_not_emit_prompt_cache_key",
            None,
            Some("mimir-session"),
            None,
        ),
    ];

    for (label, cache_family, provider_session_id, expected_cache_key) in cases {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_affinity.prompt_cache_key = cache_family.map(str::to_string);
        request.options.cache_affinity.provider_session_id =
            provider_session_id.map(str::to_string);

        let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());
        assert_eq!(
            body.get("prompt_cache_key")
                .and_then(serde_json::Value::as_str),
            expected_cache_key,
            "{label}"
        );
    }
}

#[test]
fn enabled_policy_marks_only_the_stable_instruction_breakpoint_for_model_aliases() {
    let mut request = CompletionRequest::new("private-model-alias");
    request.instructions.stable = Some("stable contract".to_string());
    request.instructions.request_local = Some("current mode".to_string());
    request.messages.push(Message::user("current task"));
    request.options.cache_affinity.prompt_cache_key = Some("session-affinity".to_string());
    request.options.prompt_cache_breakpoint = true;

    let body = build_body(
        &request,
        "private-model-alias",
        true,
        None,
        &serde_json::Map::new(),
    );
    let input = body["input"].as_array().expect("input should be an array");

    assert_eq!(input[0]["role"], "developer");
    assert_eq!(
        input[0]["content"][0]["prompt_cache_breakpoint"]["mode"],
        "explicit"
    );
    assert!(
        input[1]["content"][0]
            .get("prompt_cache_breakpoint")
            .is_none()
    );
    assert!(
        input[2]["content"][0]
            .get("prompt_cache_breakpoint")
            .is_none()
    );
    assert_eq!(body["prompt_cache_key"], "session-affinity");
    assert!(body.get("prompt_cache_options").is_none());
}

#[test]
fn responses_request_includes_session_affinity_headers() {
    let mut request = CompletionRequest::new("gpt-5.4");
    request.options.cache_affinity.provider_session_id = Some("mimir-session".to_string());

    let req = apply_responses_session_headers(
        reqwest::Client::new().post("https://api.openai.com/v1/responses"),
        &request,
    )
    .build()
    .expect("request should build");

    assert_eq!(req.headers()["session_id"], "mimir-session");
    assert_ne!(req.headers()["x-client-request-id"], "mimir-session");
    assert!(uuid::Uuid::parse_str(req.headers()["x-client-request-id"].to_str().unwrap()).is_ok());
}

#[test]
fn responses_request_appends_request_local_context_to_input_tail() {
    let mut request = CompletionRequest::new("gpt-5.4");
    request.messages.push(Message::user("hello"));
    request.instructions.request_local = Some("<execution_state>now</execution_state>".to_string());

    let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());

    assert_eq!(body["input"][0]["role"], "user");
    assert_eq!(body["input"][1]["role"], "system");
    assert!(
        body["input"][1]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("<execution_state>now</execution_state>")
    );
}

#[test]
fn assistant_replay_preserves_responses_items_in_block_order() {
    let reasoning_item = serde_json::json!({
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{ "type": "summary_text", "text": "Need another lookup." }],
        "encrypted_content": "encrypted"
    });
    let mut request = CompletionRequest::new("gpt-5.5");
    request.messages.push(Message::assistant_blocks(vec![
        ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "call-1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "file_path": "a.rs" }),
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::openai_responses("fc_1", None),
        },
        ContentBlock::Thinking {
            thinking: "Need another lookup.".to_string(),
            signature: reasoning_item.to_string(),
            kind: ThinkingKind::Summary,
            duration_ms: 0,

            provider_metadata: ProviderMetadata::openai_responses("rs_1", None),
        },
        ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "call-2".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "file_path": "b.rs" }),
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::openai_responses("fc_2", None),
        },
    ]));

    let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());
    let input = body["input"].as_array().expect("input should be an array");

    assert_eq!(input[0]["type"], "function_call");
    assert_eq!(input[0]["call_id"], "call-1");
    assert_eq!(input[0]["id"], "fc_1");
    assert_eq!(input[1]["type"], "reasoning");
    assert_eq!(input[1]["id"], "rs_1");
    assert_eq!(input[2]["type"], "function_call");
    assert_eq!(input[2]["call_id"], "call-2");
    assert_eq!(input[2]["id"], "fc_2");
}

#[test]
fn standard_responses_clamps_small_output_budget_to_sixteen() {
    let mut request = CompletionRequest::new("gpt-5.5");
    request.max_tokens = 1;

    let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());

    assert_eq!(body["max_output_tokens"], 16);
}

#[test]
fn cross_model_replay_omits_paired_function_call_item_id() {
    let message = Message::assistant_with_metadata(
        MessageContent::Blocks(vec![ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({"path": "a.rs"}),
            provider_data: serde_json::Value::Null,
            provider_metadata: ProviderMetadata::openai_responses("fc_1", None),
        }]),
        MessageMetadata {
            model: Some("gpt-5.4".to_string()),
            ..MessageMetadata::default()
        },
    );
    let mut request = CompletionRequest::new("gpt-5.5");
    request.messages.push(message);

    let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());

    assert_eq!(body["input"][0]["call_id"], "call_1");
    assert!(body["input"][0].get("id").is_none());
}

#[test]
fn responses_effort_is_explicit_and_budget_does_not_guess_labels() {
    let mut request = CompletionRequest::new("glm-5.2");
    request.options.thinking_budget = Some(8_192);
    let map = ThinkingLevelMap::from_effort_values(["high", "max"]);

    let body = build_body(
        &request,
        "glm-5.2",
        true,
        Some(&map),
        &serde_json::Map::new(),
    );
    assert!(body.get("reasoning").is_none());
    request.options.reasoning_effort = Some(ReasoningEffort::High);
    let body = build_body(
        &request,
        "glm-5.2",
        true,
        Some(&map),
        &serde_json::Map::new(),
    );
    assert_eq!(body["reasoning"]["effort"], "high");

    request.options.reasoning_effort = Some(ReasoningEffort::Max);
    let body = build_body(
        &request,
        "glm-5.2",
        true,
        Some(&map),
        &serde_json::Map::new(),
    );
    assert_eq!(body["reasoning"]["effort"], "max");
}
