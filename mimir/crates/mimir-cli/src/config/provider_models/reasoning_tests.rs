use super::*;
use mimir_provider::registry::ReasoningEffort;
use serde_json::json;

fn model(value: &Value, api: ApiFormat) -> ModelSpec {
    let mut spec = ModelSpec::new("routed/claude-gemini-deepseek");
    apply_model_capabilities(
        &mut spec,
        value.as_object().unwrap(),
        CatalogSource::LocalModelsJson,
        ProviderCacheHintPolicy::disabled(),
        api,
    )
    .unwrap();
    spec
}

#[test]
fn capability_alone_does_not_install_controls() {
    let spec = model(
        &json!({"reasoning": true}),
        ApiFormat::OpenAiChatCompletions,
    );
    assert!(spec.capabilities.thinking);
    assert!(spec.thinking_level_map.is_none());
    assert!(!spec.thinking_toggle);
}

#[test]
fn explicit_numeric_effort_preserves_json_type() {
    let spec = model(
        &json!({"reasoning": true, "thinkingLevelMap": {"high": 100}}),
        ApiFormat::OpenAiChatCompletions,
    );
    let map = spec.thinking_level_map.unwrap();
    assert_eq!(map.map(ReasoningEffort::High), Some(json!(100)));
    assert_eq!(map.map(ReasoningEffort::Low), None);
    assert!(!map.supports_effort(ReasoningEffort::Off));
}

#[test]
fn budgets_require_native_encoding_not_routed_model_names() {
    let options = json!([{"type": "budget_tokens", "min": 0, "max": 4096}]);
    let parsed = parse_reasoning_options(
        Some(&options),
        CatalogSource::ModelsDev,
        ApiFormat::OpenAiChatCompletions,
    )
    .unwrap();
    assert!(parsed.level_map.is_none());
    assert!(
        parse_reasoning_options(
            Some(&options),
            CatalogSource::LocalModelsJson,
            ApiFormat::OpenAiChatCompletions
        )
        .is_err()
    );
    for api in [ApiFormat::AnthropicMessages, ApiFormat::GoogleGenerativeAi] {
        let parsed =
            parse_reasoning_options(Some(&options), CatalogSource::ModelsDev, api).unwrap();
        let map = parsed.level_map.unwrap();
        assert_eq!(map.budget(ReasoningEffort::Off), Some(0));
        assert_eq!(map.budget(ReasoningEffort::High), Some(4096));
        assert_eq!(map.map(ReasoningEffort::High), None);
        assert!(
            !map.supports_effort(ReasoningEffort::High),
            "duplicate budget is not selectable"
        );
        assert!(map.supports_effort(ReasoningEffort::Medium));
    }
}

#[test]
fn explicit_budget_map_is_not_a_numeric_effort() {
    let spec = model(
        &json!({"reasoning": true, "thinkingLevelMap": {"high": {"budgetTokens": 1234}}}),
        ApiFormat::AnthropicMessages,
    );
    let map = spec.thinking_level_map.unwrap();
    assert_eq!(map.budget(ReasoningEffort::High), Some(1234));
    assert_eq!(map.map(ReasoningEffort::High), None);
    assert!(!map.supports_effort(ReasoningEffort::Off));
}
