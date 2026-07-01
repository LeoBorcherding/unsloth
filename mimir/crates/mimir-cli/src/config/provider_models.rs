use std::path::Path;

use cersei_provider::{
    ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, CredentialKind, HeaderSpec, ModelSpec, ProviderSpec,
        ThinkingLevelMap, TokenPricing,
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
            "contextWindow",
            "maxOutputTokens",
            "thinking",
            "thinkingLevelMap",
            "pricing",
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
    let thinking = model
        .get("thinking")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| {
            matches!(
                api_format.unwrap_or(provider_api),
                ApiFormat::OpenAiResponses | ApiFormat::ChatGptResponses
            )
        });
    let mut capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: true,
        vision: true,
        thinking,
        system_prompt: true,
        caching: false,
    };
    if matches!(
        api_format.unwrap_or(provider_api),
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
        context_window: model.get("contextWindow").and_then(Value::as_u64),
        max_output_tokens: model
            .get("maxOutputTokens")
            .and_then(Value::as_u64)
            .map(u32::try_from)
            .transpose()
            .map_err(|_| "maxOutputTokens must fit in u32".to_string())?,
        capabilities,
        thinking_level_map: parse_thinking_level_map(model.get("thinkingLevelMap"))?,
        pricing: parse_pricing(model.get("pricing"))?,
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

fn parse_thinking_level_map(value: Option<&Value>) -> Result<Option<ThinkingLevelMap>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| "thinkingLevelMap must be an object".to_string())?;
    Ok(Some(ThinkingLevelMap {
        low: required_string(map, "thinkingLevelMap.low")?,
        medium: required_string(map, "thinkingLevelMap.medium")?,
        high: required_string(map, "thinkingLevelMap.high")?,
        xhigh: required_string(map, "thinkingLevelMap.xhigh")?,
    }))
}

fn parse_pricing(value: Option<&Value>) -> Result<Option<TokenPricing>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let pricing = value
        .as_object()
        .ok_or_else(|| "pricing must be an object".to_string())?;
    let input_per_million = pricing
        .get("inputPerMillion")
        .and_then(Value::as_f64)
        .ok_or_else(|| "pricing.inputPerMillion is required".to_string())?;
    let output_per_million = pricing
        .get("outputPerMillion")
        .and_then(Value::as_f64)
        .ok_or_else(|| "pricing.outputPerMillion is required".to_string())?;
    Ok(Some(TokenPricing {
        input_per_million,
        output_per_million,
        source: optional_string(pricing.get("source")).unwrap_or_else(|| "models.json".to_string()),
    }))
}
