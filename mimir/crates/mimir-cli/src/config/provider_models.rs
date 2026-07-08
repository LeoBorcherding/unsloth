use std::path::Path;

use cersei_provider::{
    ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, CredentialKind, HeaderSpec, ModelModality, ModelSpec,
        ProviderSpec, ThinkingLevelMap, TokenPricing,
    },
};
use serde_json::{Map, Value};

use super::{MimirSettings, json_io::read_optional_json};

const API_FORMATS: &str = "anthropic-messages, openai-chat-completions, openai-responses, chatgpt-responses, google-generative-ai";

const CREDENTIAL_KINDS: &str = "api_key, oauth";

pub(super) fn apply_models_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    let Some(providers) = value.pointer("/providers").and_then(Value::as_object) else {
        warnings.push(format!("{} is missing a providers object", path.display()));
        return;
    };

    for (provider_id, provider) in providers {
        match parse_provider_spec(provider_id, provider) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error) => warnings.push(format!(
                "{} provider '{}': {error}",
                path.display(),
                provider_id
            )),
        }
    }
}

fn parse_provider_spec(provider_id: &str, value: &Value) -> Result<ProviderSpec, String> {
    let provider = value
        .as_object()
        .ok_or_else(|| "provider must be a JSON object".to_string())?;
    reject_unknown_fields(
        provider,
        &[
            "name",
            "baseUrl",
            "api",
            "auth",
            "credential",
            "envKeys",
            "headers",
            "cacheHints",
            "defaultModel",
            "models",
        ],
        "provider",
    )?;

    let base_url = required_string(provider, "baseUrl")?;
    let api_format = provider
        .get("api")
        .and_then(Value::as_str)
        .and_then(ApiFormat::parse)
        .ok_or_else(|| format!("api must be one of: {API_FORMATS}"))?;
    let auth = provider
        .get("auth")
        .and_then(Value::as_str)
        .and_then(AuthRequirement::parse)
        .ok_or_else(|| "auth must be one of: required, optional, none".to_string())?;

    let credential_kind = parse_credential_kind(provider.get("credential"), api_format)?;
    let models = provider
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "models must be an array".to_string())?
        .iter()
        .map(|model| parse_model_spec(model, api_format))
        .collect::<Result<Vec<_>, _>>()?;
    if models.is_empty() {
        return Err("models must contain at least one model".to_string());
    }

    let name = provider
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(provider_id)
        .to_string();
    let default_model = provider
        .get("defaultModel")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map_or_else(|| models[0].id.clone(), str::to_string);

    Ok(ProviderSpec {
        id: provider_id.to_string(),
        name,
        base_url,
        api_format,

        credential_kind,
        auth,
        env_keys: parse_string_array(provider.get("envKeys"))?,
        headers: parse_headers(provider.get("headers"))?,
        cache_hints: parse_cache_hints(provider.get("cacheHints"))?,
        default_model,
        models,
    })
}

fn parse_model_spec(value: &Value, provider_api: ApiFormat) -> Result<ModelSpec, String> {
    let model = value
        .as_object()
        .ok_or_else(|| "model entries must be JSON objects".to_string())?;
    reject_unknown_fields(
        model,
        &[
            "id",
            "name",
            "api",
            "limit",
            "modalities",
            "reasoning",
            "reasoning_options",
            "tool_call",
            "bodyParams",
            "cost",
        ],
        "model",
    )?;

    let id = required_string(model, "id")?;
    let api_format = model
        .get("api")
        .map(|api| {
            api.as_str()
                .and_then(ApiFormat::parse)
                .ok_or_else(|| format!("model '{id}' has unsupported api"))
        })
        .transpose()?;
    let effective_api = api_format.unwrap_or(provider_api);
    let (context_window, max_output_tokens) = parse_limit(model.get("limit"))?;
    let (input_modalities, output_modalities) = parse_modalities(model.get("modalities"))?;
    let thinking = model
        .get("reasoning")
        .and_then(Value::as_bool)
        .unwrap_or(matches!(
            effective_api,
            ApiFormat::OpenAiResponses | ApiFormat::ChatGptResponses
        ));
    let reasoning_options = parse_reasoning_options(model.get("reasoning_options"))?;
    let thinking_level_map = if thinking {
        reasoning_options.level_map.or_else(|| {
            if reasoning_options.toggle || reasoning_options.has_entries {
                None
            } else {
                Some(ThinkingLevelMap::canonical())
            }
        })
    } else {
        None
    };
    let mut capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: model
            .get("tool_call")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        vision: input_modalities.contains(&ModelModality::Image),
        thinking,
        system_prompt: true,
        caching: false,
    };
    if matches!(
        effective_api,
        ApiFormat::AnthropicMessages
            | ApiFormat::GoogleGenerativeAi
            | ApiFormat::ChatGptResponses
    ) {
        capabilities.caching = true;
    }

    Ok(ModelSpec {
        id,
        name: optional_string(model.get("name")),
        api_format,
        context_window,
        max_output_tokens,
        input_modalities,
        output_modalities,
        capabilities,
        thinking_level_map,

        thinking_toggle: thinking && reasoning_options.toggle,
        body_params: parse_body_params(model.get("bodyParams"))?,
        pricing: parse_cost(model.get("cost"))?,
    })
}

fn reject_unknown_fields(
    object: &Map<String, Value>,
    allowed: &[&str],
    label: &str,
) -> Result<(), String> {
    let unknown = object
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
        .map(String::as_str);
    if let Some(field) = unknown {
        Err(format!("unsupported {label} field '{field}'"))
    } else {
        Ok(())
    }
}

fn required_string(object: &Map<String, Value>, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("{key} is required"))
}

fn optional_string(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn parse_string_values(value: Option<&Value>, label: &str) -> Result<Vec<String>, String> {
    let value = value.ok_or_else(|| format!("{label} is required"))?;
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("{label}[{index}] must be a non-empty string"))
        })
        .collect()
}

fn parse_string_array(value: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let values = value
        .as_array()
        .ok_or_else(|| "envKeys must be an array".to_string())?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("envKeys[{index}] must be a non-empty string"))
        })
        .collect()
}

fn parse_headers(value: Option<&Value>) -> Result<Vec<HeaderSpec>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let headers = value
        .as_object()
        .ok_or_else(|| "headers must be an object".to_string())?;
    headers
        .iter()
        .map(|(name, value)| {
            let name = name.trim();
            if name.is_empty() {
                return Err("headers must not contain empty names".to_string());
            }
            let value = value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| format!("header '{name}' must be a non-empty string"))?;
            Ok(HeaderSpec {
                name: name.to_string(),
                value: value.to_string(),
            })
        })
        .collect()
}

fn parse_body_params(value: Option<&Value>) -> Result<Map<String, Value>, String> {
    let Some(value) = value else {
        return Ok(Map::new());
    };
    let params = value
        .as_object()
        .ok_or_else(|| "bodyParams must be an object".to_string())?;
    if params.keys().any(|key| key.trim().is_empty()) {
        return Err("bodyParams must not contain empty keys".to_string());
    }
    Ok(params.clone())
}

fn parse_credential_kind(
    value: Option<&Value>,
    api_format: ApiFormat,
) -> Result<CredentialKind, String> {
    let Some(value) = value else {
        return Ok(match api_format {
            ApiFormat::ChatGptResponses => CredentialKind::OAuth,
            ApiFormat::AnthropicMessages
            | ApiFormat::OpenAiChatCompletions
            | ApiFormat::OpenAiResponses
            | ApiFormat::GoogleGenerativeAi => CredentialKind::ApiKey,
        });
    };
    value
        .as_str()
        .and_then(CredentialKind::parse)
        .ok_or_else(|| format!("credential must be one of: {CREDENTIAL_KINDS}"))
}

fn parse_cache_hints(value: Option<&Value>) -> Result<ProviderCacheHintPolicy, String> {
    let Some(value) = value else {
        return Ok(ProviderCacheHintPolicy::disabled());
    };
    let hints = value
        .as_object()
        .ok_or_else(|| "cacheHints must be an object".to_string())?;
    reject_unknown_fields(
        hints,
        &[
            "enabled",
            "promptCacheKey",
            "sessionId",
            "systemCacheControl",
            "localCachePrompt",
        ],
        "cacheHints",
    )?;
    let enabled = hints
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    Ok(ProviderCacheHintPolicy {
        enabled,
        prompt_cache_key: enabled
            && hints
                .get("promptCacheKey")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        session_id: enabled
            && hints
                .get("sessionId")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        system_cache_control: enabled
            && hints
                .get("systemCacheControl")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        local_cache_prompt: enabled
            && hints
                .get("localCachePrompt")
                .and_then(Value::as_bool)
                .unwrap_or(false),
    })
}

fn parse_limit(value: Option<&Value>) -> Result<(Option<u64>, Option<u32>), String> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    let limit = value
        .as_object()
        .ok_or_else(|| "limit must be an object".to_string())?;
    reject_unknown_fields(limit, &["context", "output"], "limit")?;
    let context_window = limit.get("context").and_then(Value::as_u64);
    let max_output_tokens = limit
        .get("output")
        .and_then(Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "limit.output must fit in u32".to_string())?;
    Ok((context_window, max_output_tokens))
}

fn parse_modalities(
    value: Option<&Value>,
) -> Result<(Vec<ModelModality>, Vec<ModelModality>), String> {
    let Some(value) = value else {
        return Ok((
            vec![ModelModality::Text, ModelModality::Image],
            vec![ModelModality::Text],
        ));
    };
    let modalities = value
        .as_object()
        .ok_or_else(|| "modalities must be an object".to_string())?;
    reject_unknown_fields(modalities, &["input", "output"], "modalities")?;
    let input = parse_modality_array(
        modalities.get("input"),
        vec![ModelModality::Text, ModelModality::Image],
        "modalities.input",
    )?;
    let output = parse_modality_array(
        modalities.get("output"),
        vec![ModelModality::Text],
        "modalities.output",
    )?;
    Ok((input, output))
}

fn parse_modality_array(
    value: Option<&Value>,
    default: Vec<ModelModality>,
    label: &str,
) -> Result<Vec<ModelModality>, String> {
    let Some(value) = value else {
        return Ok(default);
    };
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    let mut modalities = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .and_then(ModelModality::parse)
                .ok_or_else(|| format!("{label}[{index}] has unsupported modality"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    modalities.sort_by_key(|modality| modality.as_str());
    modalities.dedup();
    Ok(modalities)
}

#[derive(Debug, Default)]
struct ParsedReasoningOptions {
    level_map: Option<ThinkingLevelMap>,
    toggle: bool,
    has_entries: bool,
}

fn parse_reasoning_options(value: Option<&Value>) -> Result<ParsedReasoningOptions, String> {
    let Some(value) = value else {
        return Ok(ParsedReasoningOptions::default());
    };
    let options = value
        .as_array()
        .ok_or_else(|| "reasoning_options must be an array".to_string())?;
    let mut parsed = ParsedReasoningOptions::default();
    for (index, option) in options.iter().enumerate() {
        let option = option
            .as_object()
            .ok_or_else(|| format!("reasoning_options[{index}] must be an object"))?;
        reject_unknown_fields(
            option,
            &["type", "values", "max"],
            "reasoning_options entry",
        )?;
        parsed.has_entries = true;
        match required_string(option, "type")?.as_str() {
            "effort" => {
                let values = parse_string_values(
                    option.get("values"),
                    &format!("reasoning_options[{index}].values"),
                )?;
                parsed.level_map = Some(ThinkingLevelMap::from_effort_values(
                    values.iter().map(String::as_str),
                ));
            }
            "toggle" => parsed.toggle = true,
            _ => {}
        }
    }
    Ok(parsed)
}

fn parse_cost(value: Option<&Value>) -> Result<Option<TokenPricing>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let cost = value
        .as_object()
        .ok_or_else(|| "cost must be an object".to_string())?;
    reject_unknown_fields(cost, &["input", "output", "source"], "cost")?;
    let input_per_million = cost
        .get("input")
        .and_then(Value::as_f64)
        .ok_or_else(|| "cost.input is required".to_string())?;
    let output_per_million = cost
        .get("output")
        .and_then(Value::as_f64)
        .ok_or_else(|| "cost.output is required".to_string())?;
    Ok(Some(TokenPricing {
        input_per_million,
        output_per_million,
        source: optional_string(cost.get("source")).unwrap_or_else(|| "models.json".to_string()),
    }))
}
