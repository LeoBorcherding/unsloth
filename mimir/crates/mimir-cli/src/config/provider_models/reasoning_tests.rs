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
