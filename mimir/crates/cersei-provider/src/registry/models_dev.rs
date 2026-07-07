use std::collections::{BTreeMap, HashSet};

use serde::Deserialize;

use crate::ProviderCapabilities;

use super::{
    profiles::{ProviderProfile, manual_profile_models, profiles},
    spec::{
        ApiFormat, AuthRequirement, CredentialKind, ModelModality, ModelSpec, ProviderSpec,
        ThinkingLevelMap, TokenPricing,
    },
};

const MODELS_DEV_PRICING_SOURCE: &str = "models.dev api.json";
const OPENAI_COMPATIBLE_NPM: &str = "@ai-sdk/openai-compatible";

#[derive(Debug, Default, Deserialize)]
struct ModelsDevProvider {
    id: Option<String>,
    name: Option<String>,
    #[serde(default)]
    env: Vec<String>,
    api: Option<String>,
    npm: Option<String>,
    #[serde(default)]
    models: BTreeMap<String, ModelsDevModel>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelsDevModel {
    id: Option<String>,
    name: Option<String>,
    reasoning: Option<bool>,
    #[serde(default)]
    reasoning_options: Vec<ReasoningOption>,
    tool_call: Option<bool>,
    modalities: Option<Modalities>,
    limit: Option<ModelLimit>,
    cost: Option<ModelCost>,
    status: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ReasoningOption {
    #[serde(rename = "type")]
    option_type: String,
    #[serde(default)]
    values: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Modalities {
    #[serde(default)]
    input: Vec<String>,
    #[serde(default)]
    output: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelLimit {
    context: Option<u64>,
    output: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelCost {
    input: Option<f64>,
    output: Option<f64>,
}

/// Builds provider specs from a models.dev `api.json` payload.
pub(super) fn provider_specs_from_json(input: &str) -> Result<Vec<ProviderSpec>, String> {
    let catalog = serde_json::from_str::<BTreeMap<String, ModelsDevProvider>>(input)
        .map_err(|error| format!("failed to parse models.dev api.json: {error}"))?;
    Ok(provider_specs_from_catalog(&catalog))
}

fn provider_specs_from_catalog(catalog: &BTreeMap<String, ModelsDevProvider>) -> Vec<ProviderSpec> {
    let mut specs = profiles()
        .iter()
        .copied()
        .map(|profile| spec_from_profile(profile, catalog))
        .collect::<Vec<_>>();
    specs.extend(dynamic_openai_compatible_specs(catalog, &specs));
    specs
}

fn spec_from_profile(
    profile: ProviderProfile,
    catalog: &BTreeMap<String, ModelsDevProvider>,
) -> ProviderSpec {
    let mut models = manual_profile_models(profile);
    if let Some(models_dev_id) = profile.models_dev_id
        && let Some(provider) = catalog.get(models_dev_id)
    {
        merge_models(
            &mut models,
            models_from_provider(provider, profile.api_format, profile.cache_hints.enabled),
        );
    }
    profile.base_spec(models)
}

fn dynamic_openai_compatible_specs(
    catalog: &BTreeMap<String, ModelsDevProvider>,
    explicit_specs: &[ProviderSpec],
) -> Vec<ProviderSpec> {
    let explicit_ids = explicit_specs
        .iter()
        .map(|provider| provider.id.as_str())
        .collect::<HashSet<_>>();
    catalog
        .iter()
        .filter(|(_, provider)| {
            provider.npm.as_deref() == Some(OPENAI_COMPATIBLE_NPM)
                && provider
                    .api
                    .as_deref()
                    .is_some_and(|api| !api.trim().is_empty())
        })
        .filter_map(|(provider_id, provider)| {
            let provider_id = provider
                .id
                .as_deref()
                .filter(|id| !id.trim().is_empty())
                .unwrap_or(provider_id);
            if explicit_ids.contains(provider_id) {
                return None;
            }

            let models = models_from_provider(provider, ApiFormat::OpenAiChatCompletions, false);
            if models.is_empty() {
                return None;
            }
            let default_model = models[0].id.clone();
            Some(ProviderSpec {
                id: provider_id.to_string(),
                name: provider
                    .name
                    .as_deref()
                    .filter(|name| !name.trim().is_empty())
                    .unwrap_or(provider_id)
                    .to_string(),
                base_url: provider.api.clone().unwrap_or_default(),
                api_format: ApiFormat::OpenAiChatCompletions,
                credential_kind: CredentialKind::ApiKey,
                auth: AuthRequirement::Required,
                env_keys: provider.env.clone(),
                headers: Vec::new(),
                cache_hints: crate::ProviderCacheHintPolicy::disabled(),
                default_model,
                models,
            })
        })
        .collect()
}

fn merge_models(target: &mut Vec<ModelSpec>, incoming: Vec<ModelSpec>) {
    for model in incoming {
        if let Some(existing) = target.iter_mut().find(|existing| existing.id == model.id) {
            *existing = model;
        } else {
            target.push(model);
        }
    }
}

fn models_from_provider(
    provider: &ModelsDevProvider,
    api_format: ApiFormat,
    provider_caching: bool,
) -> Vec<ModelSpec> {
    provider
        .models
        .iter()
        .filter_map(|(model_id, model)| {
            model_from_models_dev(model_id, model, api_format, provider_caching)
        })
        .collect()
}

fn model_from_models_dev(
    model_id: &str,
    source: &ModelsDevModel,
    api_format: ApiFormat,
    provider_caching: bool,
) -> Option<ModelSpec> {
    if source.status.as_deref() == Some("deprecated") {
        return None;
    }
    if source.tool_call == Some(false) {
        return None;
    }

    let input_modalities = modalities(
        source
            .modalities
            .as_ref()
            .map(|modalities| modalities.input.as_slice()),
    );
    let output_modalities = modalities(
        source
            .modalities
            .as_ref()
            .map(|modalities| modalities.output.as_slice()),
    );
    if !input_modalities.contains(&ModelModality::Text)
        || !output_modalities.contains(&ModelModality::Text)
    {
        return None;
    }

    let id = source
        .id
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .unwrap_or(model_id)
        .to_string();
    let mut model = ModelSpec::new(id);
    model.name.clone_from(&source.name);
    model.context_window = source.limit.as_ref().and_then(|limit| limit.context);
    model.max_output_tokens = source
        .limit
        .as_ref()
        .and_then(|limit| limit.output)
        .and_then(|tokens| u32::try_from(tokens).ok());
    model.input_modalities = input_modalities;
    model.output_modalities = output_modalities;
    let thinking = source.reasoning.unwrap_or(false);
    model.capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: source.tool_call.unwrap_or(true),
        vision: model.supports_image_input(),
        thinking,
        system_prompt: true,
        caching: provider_caching || matches!(api_format, ApiFormat::GoogleGenerativeAi),
    };
    if thinking {
        model.thinking_toggle = has_thinking_toggle(&source.reasoning_options);
        model.thinking_level_map = thinking_level_map(&source.reasoning_options);
    }
    model.pricing = source.cost.as_ref().and_then(token_pricing);
    Some(model)
}

fn has_thinking_toggle(options: &[ReasoningOption]) -> bool {
    options.iter().any(|option| option.option_type == "toggle")
}

fn modalities(values: Option<&[String]>) -> Vec<ModelModality> {
    let mut parsed = values.map_or_else(Vec::new, |values| {
        values
            .iter()
            .filter_map(|value| ModelModality::parse(value))
            .collect::<Vec<_>>()
    });
    if parsed.is_empty() {
        parsed.push(ModelModality::Text);
    }
    parsed.sort_by_key(|modality| modality.as_str());
    parsed.dedup();
    parsed
}

fn token_pricing(cost: &ModelCost) -> Option<TokenPricing> {
    Some(TokenPricing {
        input_per_million: cost.input?,
        output_per_million: cost.output?,
        source: MODELS_DEV_PRICING_SOURCE.to_string(),
    })
}

fn thinking_level_map(options: &[ReasoningOption]) -> Option<ThinkingLevelMap> {
    options
        .iter()
        .find(|option| option.option_type == "effort")
        .map(|option| {
            ThinkingLevelMap::from_effort_values(option.values.iter().map(String::as_str))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_limits_modalities_pricing_and_reasoning() {
        let specs = provider_specs_from_json(
            r#"{
                "openai": {
                    "id": "openai",
                    "name": "OpenAI",
                    "env": ["OPENAI_API_KEY"],
                    "npm": "@ai-sdk/openai",
                    "models": {
                        "gpt-5.5": {
                            "id": "gpt-5.5",
                            "name": "GPT-5.5",
                            "reasoning": true,
                            "reasoning_options": [{"type":"effort","values":["none","low","medium","high","xhigh"]}],
                            "tool_call": true,
                            "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                            "limit": {"context": 1050000, "output": 128000},
                            "cost": {"input": 5, "output": 30}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");

        let openai = specs
            .iter()
            .find(|provider| provider.id == "openai")
            .expect("openai profile should exist");
        let model = openai.model("gpt-5.5").expect("model should load");

        assert_eq!(model.context_window, Some(1_050_000));
        assert_eq!(model.max_output_tokens, Some(128_000));
        assert!(model.supports_image_input());
        assert!(model.capabilities.thinking);
        let price_delta = (model.pricing.as_ref().unwrap().input_per_million - 5.0).abs();
        assert!(price_delta < f64::EPSILON);
        assert_eq!(
            model.thinking_level_map.as_ref().unwrap().off.as_deref(),
            Some("none")
        );
    }

    #[test]
    fn reasoning_without_effort_options_does_not_invent_effort_map() {
        let specs = provider_specs_from_json(
            r#"{
                "openai": {
                    "models": {
                        "budget-only": {
                            "reasoning": true,
                            "reasoning_options": [{"type":"budget_tokens"}],
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]},
                            "limit": {"context": 1000, "output": 100}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");
        let openai = specs
            .iter()
            .find(|provider| provider.id == "openai")
            .unwrap();
        let model = openai.model("budget-only").unwrap();

        assert!(model.capabilities.thinking);
        assert!(model.thinking_level_map.is_none());

        assert!(!model.thinking_toggle);
    }

    #[test]
    fn reasoning_toggle_marks_model_without_effort_map() {
        let specs = provider_specs_from_json(
            r#"{
                "alibaba-cn": {
                    "id": "alibaba-cn",
                    "name": "Alibaba (China)",
                    "env": ["DASHSCOPE_API_KEY"],
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "models": {
                        "qwen3.7-max": {
                            "id": "qwen3.7-max",
                            "name": "Qwen3.7 Max",
                            "reasoning": true,
                            "reasoning_options": [
                                {"type":"toggle"},
                                {"type":"budget_tokens", "max": 262144}
                            ],
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]},
                            "limit": {"context": 1000000, "output": 65536}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");
        let alibaba = specs
            .iter()
            .find(|provider| provider.id == "alibaba-cn")
            .expect("dynamic OpenAI-compatible provider should load");
        let model = alibaba.model("qwen3.7-max").unwrap();

        assert!(model.capabilities.thinking);
        assert!(model.thinking_toggle);
        assert!(model.thinking_level_map.is_none());
    }

    #[test]
    fn filters_non_text_outputs_and_deprecated_models() {
        let specs = provider_specs_from_json(
            r#"{
                "openai": {
                    "models": {
                        "text-model": {
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]},
                            "limit": {"context": 1000, "output": 100}
                        },
                        "image-model": {
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["image"]},
                            "limit": {"context": 1000, "output": 100}
                        },
                        "old-model": {
                            "status": "deprecated",
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]},
                            "limit": {"context": 1000, "output": 100}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");
        let openai = specs
            .iter()
            .find(|provider| provider.id == "openai")
            .unwrap();

        assert!(openai.model("text-model").is_some());
        assert!(openai.model("image-model").is_none());
        assert!(openai.model("old-model").is_none());
    }

    #[test]
    fn adds_dynamic_openai_compatible_providers() {
        let specs = provider_specs_from_json(
            r#"{
                "acme": {
                    "id": "acme",
                    "name": "Acme",
                    "env": ["ACME_API_KEY"],
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://api.acme.test/v1",
                    "models": {
                        "acme-large": {
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]},
                            "limit": {"context": 32000, "output": 8000}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");
        let acme = specs.iter().find(|provider| provider.id == "acme").unwrap();

        assert_eq!(acme.base_url, "https://api.acme.test/v1");
        assert_eq!(acme.default_model, "acme-large");
        assert_eq!(acme.auth, AuthRequirement::Required);

        assert_eq!(acme.env_keys, vec!["ACME_API_KEY".to_string()]);
    }

    #[test]
    fn dynamic_openai_compatible_providers_require_credentials_without_env_keys() {
        let specs = provider_specs_from_json(
            r#"{
                "acme": {
                    "id": "acme",
                    "name": "Acme",
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://api.acme.test/v1",
                    "models": {
                        "acme-large": {
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");
        let acme = specs.iter().find(|provider| provider.id == "acme").unwrap();

        assert_eq!(acme.auth, AuthRequirement::Required);
        assert!(acme.env_keys.is_empty());
    }

    #[test]
    fn dynamic_openai_compatible_provider_ids_do_not_collide_with_profiles() {
        let specs = provider_specs_from_json(
            r#"{
                "openai-compatible-alias": {
                    "id": "openai",
                    "name": "Alias",
                    "env": ["ALIAS_API_KEY"],
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://alias.test/v1",
                    "models": {
                        "alias-model": {
                            "tool_call": true,
                            "modalities": {"input": ["text"], "output": ["text"]}
                        }
                    }
                }
            }"#,
        )
        .expect("models.dev fixture should parse");

        assert_eq!(
            specs
                .iter()
                .filter(|provider| provider.id == "openai")
                .count(),
            1
        );
    }
}
