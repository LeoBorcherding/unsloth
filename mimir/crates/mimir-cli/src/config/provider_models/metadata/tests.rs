use super::*;
use serde_json::json;

#[test]
fn endpoint_index_preserves_ambiguity_and_exact_transport_identity() {
    let providers = json!({
        "first": {"api": "https://example.test/v1/", "npm": "@ai-sdk/openai-compatible", "models": {
            "same": {"canonical_model_id": "shared"},
            "conflict": {"canonical_model_id": "first"}
        }},
        "second": {"api": "https://example.test/v1", "npm": "@ai-sdk/openai-compatible", "models": {
            "same": {"canonical_model_id": "shared"},
            "conflict": {"canonical_model_id": "second"}
        }},
        "third": {"api": "https://example.test/v1", "npm": "@ai-sdk/openai-compatible", "models": {
            "conflict": {"canonical_model_id": "first"}
        }},
        "query": {"api": "https://example.test/v1?deployment=other", "npm": "@ai-sdk/openai-compatible", "models": {
            "same": {"canonical_model_id": "query"}
        }},
        "credentials": {"api": "https://user@example.test/v1", "npm": "@ai-sdk/openai-compatible", "models": {
            "same": {"canonical_model_id": "credentials"}
        }},
        "dialect": {"api": "https://example.test/v1", "npm": "@ai-sdk/anthropic", "models": {
            "same": {"canonical_model_id": "anthropic"}
        }}
    });
    let canonical = Map::new();
    let catalog = MetadataCatalog::new(providers.as_object().unwrap(), &canonical);
    let mut provider = empty_provider("alias");
    provider.base_url = "https://example.test/v1/".into();
    assert_eq!(
        catalog.endpoint_row(&provider, "same", ApiFormat::OpenAiChatCompletions),
        Some(&json!({"canonical_model_id": "shared"}))
    );
    assert!(
        catalog
            .endpoint_row(&provider, "conflict", ApiFormat::OpenAiChatCompletions)
            .is_none()
    );
    assert!(
        catalog
            .endpoint_row(&provider, "missing", ApiFormat::OpenAiChatCompletions)
            .is_none()
    );
    assert_eq!(
        catalog.endpoint_row(&provider, "same", ApiFormat::AnthropicMessages),
        Some(&json!({"canonical_model_id": "anthropic"}))
    );
    provider.base_url = "https://example.test/v1?deployment=other".into();
    assert_eq!(
        catalog.endpoint_row(&provider, "same", ApiFormat::OpenAiChatCompletions),
        Some(&json!({"canonical_model_id": "query"}))
    );
    provider.base_url = "https://user@example.test/v1".into();
    assert_eq!(
        catalog.endpoint_row(&provider, "same", ApiFormat::OpenAiChatCompletions),
        Some(&json!({"canonical_model_id": "credentials"}))
    );
}
