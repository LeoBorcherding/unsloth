use std::path::Path;

use cersei_provider::{
    ProviderCacheHintPolicy, ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, CredentialKind, HeaderSpec, ModelModality, ModelSpec,
        ProviderRegistry, ProviderSpec, ThinkingLevelMap, ThinkingLevelValue,
    },
};
use serde_json::{Map, Value};

use super::{MimirSettings, json_io::read_optional_json};

const API_FORMATS: &str = "anthropic-messages, openai-chat-completions, openai-responses, chatgpt-responses, google-generative-ai";
const CREDENTIAL_KINDS: &str = "api_key, oauth";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CatalogSource {
    LocalModelsJson,
    ModelsDev,
}

pub(super) fn apply_models_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    apply_catalog_value(
        &value,
        CatalogSource::LocalModelsJson,
        &path.display().to_string(),
        settings,
        warnings,
    );
}

pub(super) fn apply_models_dev_value(
    value: &Value,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    apply_catalog_value(value, CatalogSource::ModelsDev, label, settings, warnings);
    apply_chatgpt_catalog_models(settings);
}

fn apply_chatgpt_catalog_models(settings: &mut MimirSettings) {
    let builtin = ProviderRegistry::builtin();
    let Some(mut chatgpt) = settings
        .custom_providers
        .get("chatgpt")
        .cloned()
        .or_else(|| builtin.provider("chatgpt").cloned())
    else {
        return;
    };

    // ChatGPT OAuth has no model-list endpoint. Enrich its fallback allowlist
    // from the refreshed OpenAI catalog without copying API transport fields.
    let Some(openai) = settings.custom_providers.get("openai") else {
        return;
    };
    let catalog_models = chatgpt
        .models
        .iter()
        .filter_map(|fallback| {
            openai.model(&fallback.id).map(|source| {
                let mut model = portable_model_metadata(source);
                model.name.clone_from(&source.name);
                model
            })
        })
        .collect::<Vec<_>>();
    for model in catalog_models {
        upsert_model(&mut chatgpt.models, model);
    }
    if chatgpt.models.is_empty() {
        return;
    }
    if chatgpt.default_model.is_empty() || chatgpt.model(&chatgpt.default_model).is_none() {
        chatgpt.default_model.clone_from(&chatgpt.models[0].id);
    }
    settings
        .custom_providers
        .insert(chatgpt.id.clone(), chatgpt);
}

fn apply_catalog_value(
    value: &Value,
    source: CatalogSource,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let Some(providers) = providers_object(value, source) else {
        warnings.push(format!("{label} is missing a providers object"));
        return;
    };
    let builtin = ProviderRegistry::builtin();

    for (provider_id, provider) in providers {
        let base = settings
            .custom_providers
            .get(provider_id)
            .cloned()
            .or_else(|| builtin.provider(provider_id).cloned());
        if source == CatalogSource::ModelsDev
            && base.is_none()
            && provider
                .as_object()
                .and_then(|provider| optional_string(provider.get("api")))
                .is_none()
        {
            continue;
        }
        let catalog_fallbacks = catalog_model_fallbacks(provider_id, provider, source, settings);
        match parse_provider_spec(
            provider_id,
            provider,
            source,
            base.as_ref(),
            &catalog_fallbacks,
        ) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error) => warnings.push(format!("{label} provider '{provider_id}': {error}")),
        }
    }
}

fn providers_object(value: &Value, source: CatalogSource) -> Option<&Map<String, Value>> {
    match source {
        CatalogSource::LocalModelsJson => value.pointer("/providers").and_then(Value::as_object),
        CatalogSource::ModelsDev => value.as_object(),
    }
}

fn parse_provider_spec(
    provider_id: &str,
    value: &Value,
    source: CatalogSource,
    base: Option<&ProviderSpec>,
    catalog_fallbacks: &[ModelSpec],
) -> Result<ProviderSpec, String> {
    let provider = value
        .as_object()
        .ok_or_else(|| "provider must be a JSON object".to_string())?;
    if source == CatalogSource::LocalModelsJson {
        reject_unknown_fields(
            provider,
            &[
                "name",
                "baseUrl",
                "api",
                "auth",
                "credential",
                "env",
                "headers",
                "cacheHints",
                "defaultModel",
                "models",
            ],
            "provider",
        )?;
    }

    let mut spec = base.cloned().unwrap_or_else(|| empty_provider(provider_id));
    spec.id = provider_id.to_string();
    if let Some(name) = optional_string(provider.get("name")) {
        spec.name = name;
    } else if spec.name.trim().is_empty() {
        spec.name = provider_id.to_string();
    }

    match source {
        CatalogSource::LocalModelsJson => apply_local_provider_fields(provider, &mut spec, base)?,
        CatalogSource::ModelsDev => apply_models_dev_provider_fields(provider, &mut spec, base)?,
    }

    if let Some(models) = parse_models(
        provider.get("models"),
        source,
        spec.api_format,
        spec.cache_hints,
        spec.cache_hints_configured,
        &spec.models,
        catalog_fallbacks,
    )? {
        spec.models = models;
    }
    if spec.models.is_empty() {
        return Err("models must contain at least one model".to_string());
    }

    if let Some(default_model) = optional_string(provider.get("defaultModel")) {
        spec.default_model = default_model;
    }
    if spec.default_model.trim().is_empty() || spec.model(&spec.default_model).is_none() {
        spec.default_model = spec
            .models
            .first()
            .map(|model| model.id.clone())
            .unwrap_or_default();
    }

    Ok(spec)
}

fn catalog_model_fallbacks(
    provider_id: &str,
    provider: &Value,
    source: CatalogSource,
    settings: &MimirSettings,
) -> Vec<ModelSpec> {
    if source != CatalogSource::LocalModelsJson {
        return Vec::new();
    }
    let Some(provider) = provider.as_object() else {
        return Vec::new();
    };
    let Some(models) = provider.get("models").and_then(Value::as_object) else {
        return Vec::new();
    };
    let local_name = provider.get("name").and_then(Value::as_str);
    let local_base_url = provider.get("baseUrl").and_then(Value::as_str);
    models
        .keys()
        .filter_map(|model_id| {
            catalog_model_fallback(
                provider_id,
                local_name,
                local_base_url,
                model_id.trim(),
                settings,
            )
        })
        .collect()
}

fn catalog_model_fallback(
    provider_id: &str,
    local_name: Option<&str>,
    local_base_url: Option<&str>,
    model_id: &str,
    settings: &MimirSettings,
) -> Option<ModelSpec> {
    if model_id.is_empty() {
        return None;
    }
    let candidates = settings
        .custom_providers
        .values()
        .filter(|provider| !provider.id.starts_with("custom-"))
        .filter_map(|provider| provider.model(model_id).map(|model| (provider, model)))
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }
    if let Some((_, model)) = candidates.iter().find(|(provider, _)| {
        catalog_provider_matches(provider_id, local_name, local_base_url, provider)
    }) {
        return Some(portable_model_metadata(model));
    }
    dominant_model_metadata(candidates.into_iter().map(|(_, model)| model))
}

fn catalog_provider_matches(
    provider_id: &str,
    local_name: Option<&str>,
    local_base_url: Option<&str>,
    provider: &ProviderSpec,
) -> bool {
    let provider_id = provider_id
        .strip_prefix("custom-")
        .unwrap_or(provider_id)
        .trim();
    provider.id.eq_ignore_ascii_case(provider_id)
        || local_name.is_some_and(|name| {
            let name = name.trim();
            provider.id.eq_ignore_ascii_case(name) || provider.name.eq_ignore_ascii_case(name)
        })
        || local_base_url.is_some_and(|base_url| same_base_url(base_url, &provider.base_url))
}

fn same_base_url(left: &str, right: &str) -> bool {
    left.trim()
        .trim_end_matches('/')
        .eq_ignore_ascii_case(right.trim().trim_end_matches('/'))
}

fn dominant_model_metadata<'model>(
    models: impl IntoIterator<Item = &'model ModelSpec>,
) -> Option<ModelSpec> {
    let mut groups: Vec<(ModelSpec, usize)> = Vec::new();
    for model in models {
        let metadata = portable_model_metadata(model);
        if let Some((_, count)) = groups
            .iter_mut()
            .find(|(candidate, _)| *candidate == metadata)
        {
            *count += 1;
        } else {
            groups.push((metadata, 1));
        }
    }
    let (best_index, (_, best_count)) = groups
        .iter()
        .enumerate()
        .max_by_key(|(_, (_, count))| *count)?;
    let best_count = *best_count;
    let tied = groups
        .iter()
        .enumerate()
        .any(|(index, (_, count))| index != best_index && *count == best_count);
    (!tied).then(|| groups[best_index].0.clone())
}

fn portable_model_metadata(model: &ModelSpec) -> ModelSpec {
    let mut metadata = ModelSpec::new(&model.id);
    metadata.context_window = model.context_window;
    metadata.max_output_tokens = model.max_output_tokens;
    metadata
        .input_modalities
        .clone_from(&model.input_modalities);
    metadata
        .output_modalities
        .clone_from(&model.output_modalities);
    // Transport capabilities belong to the target provider, not the portable model identity.
    metadata.capabilities.tool_use = model.capabilities.tool_use;
    metadata.capabilities.vision = model.capabilities.vision;
    metadata.capabilities.thinking = model.capabilities.thinking;
    metadata
        .thinking_level_map
        .clone_from(&model.thinking_level_map);
    metadata.thinking_toggle = model.thinking_toggle;
    metadata
        .reasoning_options
        .clone_from(&model.reasoning_options);
    metadata
}

fn empty_provider(provider_id: &str) -> ProviderSpec {
    ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: String::new(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: String::new(),
        models: Vec::new(),
    }
}

fn apply_local_provider_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    if let Some(base_url) = optional_string(provider.get("baseUrl")) {
        spec.base_url = base_url;
    } else if base.is_none() && spec.base_url.trim().is_empty() {
        return Err("baseUrl is required".to_string());
    }

    if let Some(api) = provider.get("api") {
        let api_format = api
            .as_str()
            .and_then(ApiFormat::parse)
            .ok_or_else(|| format!("api must be one of: {API_FORMATS}"))?;
        if spec.api_format != api_format && provider.get("cacheHints").is_none() {
            spec.cache_hints = ProviderCacheHintPolicy::disabled();
            spec.cache_hints_configured = false;
        }
        spec.api_format = api_format;
    } else if base.is_none() {
        return Err(format!("api must be one of: {API_FORMATS}"));
    }

    if let Some(auth) = provider.get("auth") {
        spec.auth = auth
            .as_str()
            .and_then(AuthRequirement::parse)
            .ok_or_else(|| "auth must be one of: required, optional, none".to_string())?;
    } else if base.is_none() {
        return Err("auth must be one of: required, optional, none".to_string());
    }

    if let Some(credential) = provider.get("credential") {
        spec.credential_kind = credential
            .as_str()
            .and_then(CredentialKind::parse)
            .ok_or_else(|| format!("credential must be one of: {CREDENTIAL_KINDS}"))?;
    }
    if let Some(env) = provider.get("env") {
        spec.env_keys = parse_string_array(env, "env")?;
    }
    if let Some(headers) = provider.get("headers") {
        spec.headers = parse_headers(headers)?;
    }
    if let Some(cache_hints) = provider.get("cacheHints") {
        spec.cache_hints = parse_cache_hints(cache_hints)?;
        spec.cache_hints_configured = true;
    }
    if provider.get("credential").is_none() && base.is_none() {
        spec.credential_kind = default_credential_kind(spec.api_format);
    }
    Ok(())
}

fn apply_models_dev_provider_fields(
    provider: &Map<String, Value>,
    spec: &mut ProviderSpec,
    base: Option<&ProviderSpec>,
) -> Result<(), String> {
    if let Some(base_url) = optional_string(provider.get("api")) {
        spec.base_url = base_url;
    } else if spec.base_url.trim().is_empty() {
        return Err("api URL is required".to_string());
    }
    if let Some(env) = provider.get("env") {
        spec.env_keys = parse_string_array(env, "env")?;
    }
    if base.is_none() {
        spec.api_format = provider
            .get("npm")
            .and_then(|value| optional_string(Some(value)))
            .and_then(|npm| api_format_from_models_dev_npm(&npm))
            .unwrap_or(ApiFormat::OpenAiChatCompletions);
        spec.credential_kind = CredentialKind::ApiKey;
        spec.auth = if spec.env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        };
    }
    Ok(())
}

fn default_credential_kind(api_format: ApiFormat) -> CredentialKind {
    match api_format {
        ApiFormat::ChatGptResponses => CredentialKind::OAuth,
        ApiFormat::AnthropicMessages
        | ApiFormat::OpenAiChatCompletions
        | ApiFormat::OpenAiResponses
        | ApiFormat::GoogleGenerativeAi => CredentialKind::ApiKey,
    }
}

fn parse_models(
    value: Option<&Value>,
    source: CatalogSource,
    provider_api_format: ApiFormat,
    cache_hints: ProviderCacheHintPolicy,
    cache_hints_configured: bool,
    base_models: &[ModelSpec],
    catalog_fallbacks: &[ModelSpec],
) -> Result<Option<Vec<ModelSpec>>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let models = value
        .as_object()
        .ok_or_else(|| "models must be an object keyed by model id".to_string())?;
    let mut merged = base_models.to_vec();
    for (model_id, model_value) in models {
        let model_id = model_id.trim();
        if model_id.is_empty() {
            return Err("models must not contain an empty model id".to_string());
        }
        let base = find_model(&merged, model_id)
            .or_else(|| find_model(catalog_fallbacks, model_id))
            .cloned();
        let parsed = parse_model_spec(
            model_id,
            model_value,
            source,
            provider_api_format,
            cache_hints,
            cache_hints_configured,
            base.as_ref(),
        )?;
        upsert_model(&mut merged, parsed.clone());
        if source == CatalogSource::ModelsDev {
            for mode in parse_models_dev_modes(model_id, model_value, &parsed)? {
                upsert_model(&mut merged, mode);
            }
        }
    }
    Ok(Some(merged))
}

fn find_model<'model>(models: &'model [ModelSpec], model_id: &str) -> Option<&'model ModelSpec> {
    models.iter().find(|model| model.id == model_id)
}

fn upsert_model(models: &mut Vec<ModelSpec>, model: ModelSpec) {
    if let Some(existing) = models.iter_mut().find(|existing| existing.id == model.id) {
        *existing = model;
    } else {
        models.push(model);
    }
}

fn parse_model_spec(
    model_id: &str,
    value: &Value,
    source: CatalogSource,
    provider_api_format: ApiFormat,
    cache_hints: ProviderCacheHintPolicy,
    cache_hints_configured: bool,
    base: Option<&ModelSpec>,
) -> Result<ModelSpec, String> {
    let model = value
        .as_object()
        .ok_or_else(|| format!("model '{model_id}' must be a JSON object"))?;
    if source == CatalogSource::LocalModelsJson {
        reject_unknown_fields(
            model,
            &[
                "name",
                "apiModel",
                "api",
                "limit",
                "input",
                "output",
                "reasoning",
                "reasoningOptions",
                "thinkingLevelMap",
                "toolCall",
                "headers",
                "bodyParams",
            ],
            "model",
        )?;
    }

    let mut spec = base
        .cloned()
        .unwrap_or_else(|| default_catalog_model(model_id));
    spec.id = model_id.to_string();
    if let Some(name) = optional_string(model.get("name")) {
        spec.name = Some(name);
    }
    if let Some(api_model) = optional_string(model.get("apiModel")) {
        spec.api_model_id = Some(api_model);
    }
    if let Some(api_format) = parse_model_api(model.get("api"), source)? {
        spec.api_format = Some(api_format);
    }
    if source == CatalogSource::ModelsDev
        && let Some(api_format) = model
            .get("provider")
            .and_then(Value::as_object)
            .and_then(|provider| provider.get("npm"))
            .and_then(|value| optional_string(Some(value)))
            .and_then(|npm| api_format_from_models_dev_npm(&npm))
    {
        spec.api_format = Some(api_format);
    }
    if let Some(limit) = model.get("limit") {
        let limit = parse_limit(limit)?;
        if let Some(context_window) = limit.context_window {
            spec.context_window = Some(context_window);
        }
        if let Some(max_output_tokens) = limit.max_output_tokens {
            spec.max_output_tokens = Some(max_output_tokens);
        }
    }
    if let Some(input) = model_input_value(model, source) {
        spec.input_modalities = parse_modality_array(input, source, "input")?;
    }
    if let Some(output) = model_output_value(model, source) {
        spec.output_modalities = parse_modality_array(output, source, "output")?;
    }
    if let Some(body_params) = model.get("bodyParams") {
        spec.body_params = parse_body_params(body_params)?;
    }
    if let Some(headers) = model.get("headers") {
        spec.headers = parse_headers(headers)?;
    }

    let effective_api_format = spec.api_format.unwrap_or(provider_api_format);
    let cache_hints = effective_cache_hints(
        provider_api_format,
        effective_api_format,
        cache_hints,
        cache_hints_configured,
    );
    apply_model_capabilities(&mut spec, model, source, cache_hints, base)?;

    Ok(spec)
}

fn effective_cache_hints(
    provider_api_format: ApiFormat,
    model_api_format: ApiFormat,
    cache_hints: ProviderCacheHintPolicy,
    cache_hints_configured: bool,
) -> ProviderCacheHintPolicy {
    if cache_hints_configured || (cache_hints.enabled && model_api_format == provider_api_format) {
        cache_hints
    } else {
        model_api_format.default_cache_hint_policy()
    }
}

fn apply_model_capabilities(
    spec: &mut ModelSpec,
    model: &Map<String, Value>,
    source: CatalogSource,
    cache_hints: ProviderCacheHintPolicy,
    base: Option<&ModelSpec>,
) -> Result<(), String> {
    let reasoning_field = model.get("reasoning").and_then(Value::as_bool);
    let reasoning = reasoning_field.unwrap_or(spec.capabilities.thinking);
    let tool_call = model_tool_call(model, source).unwrap_or(spec.capabilities.tool_use);
    let reasoning_options_value = model_reasoning_options(model, source);
    let parsed_reasoning = parse_reasoning_options(reasoning_options_value, source)?;
    if reasoning_options_value.is_some() {
        spec.reasoning_options.clone_from(&parsed_reasoning.types);
    }
    let explicit_map_present =
        source == CatalogSource::LocalModelsJson && model.contains_key("thinkingLevelMap");
    let explicit_map = if explicit_map_present {
        parse_thinking_level_map(model.get("thinkingLevelMap"))?
    } else {
        None
    };

    spec.thinking_toggle = if reasoning_options_value.is_some() {
        reasoning && parsed_reasoning.toggle
    } else {
        reasoning && spec.thinking_toggle
    };
    spec.thinking_level_map = if reasoning {
        if explicit_map_present {
            explicit_map
        } else if parsed_reasoning.level_map.is_some() {
            parsed_reasoning.level_map
        } else if reasoning_options_value.is_some() {
            None
        } else if source == CatalogSource::LocalModelsJson
            && spec.thinking_level_map.is_none()
            && (reasoning_field == Some(true) || (base.is_none() && reasoning))
        {
            Some(ThinkingLevelMap::provider_default())
        } else {
            spec.thinking_level_map.clone()
        }
    } else {
        None
    };
    spec.capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: tool_call,
        vision: spec.input_modalities.contains(&ModelModality::Image),
        thinking: reasoning,
        system_prompt: true,
        caching: cache_hints.enabled,
    };
    Ok(())
}

fn api_format_from_models_dev_npm(npm: &str) -> Option<ApiFormat> {
    match npm.trim() {
        "@ai-sdk/anthropic" | "@ai-sdk/google-vertex/anthropic" => {
            Some(ApiFormat::AnthropicMessages)
        }
        "@ai-sdk/google" | "@ai-sdk/google-vertex" => Some(ApiFormat::GoogleGenerativeAi),
        "@ai-sdk/openai"
        | "@ai-sdk/openai-compatible"
        | "@ai-sdk/xai"
        | "@ai-sdk/groq"
        | "@ai-sdk/mistral"
        | "@openrouter/ai-sdk-provider"
        | "@llmgateway/ai-sdk-provider" => Some(ApiFormat::OpenAiChatCompletions),
        _ => None,
    }
}

fn default_catalog_model(model_id: &str) -> ModelSpec {
    let mut model = ModelSpec::new(model_id);
    model.capabilities.tool_use = false;
    model
}

fn parse_models_dev_modes(
    model_id: &str,
    value: &Value,
    base: &ModelSpec,
) -> Result<Vec<ModelSpec>, String> {
    let Some(modes) = value
        .pointer("/experimental/modes")
        .and_then(Value::as_object)
    else {
        return Ok(Vec::new());
    };

    let mut parsed = Vec::new();
    for (mode_key, mode_value) in modes {
        let mode_key = mode_key.trim();
        if mode_key.is_empty() {
            return Err(format!(
                "model '{model_id}' has an empty experimental mode id"
            ));
        }
        let mode = mode_value.as_object().ok_or_else(|| {
            format!("model '{model_id}' experimental mode '{mode_key}' must be an object")
        })?;
        let mut spec = base.clone();
        spec.id = format!("{model_id}-{mode_key}");
        spec.name = Some(mode_model_name(base, mode_key));
        spec.api_model_id = Some(model_id.to_string());

        if let Some(provider) = mode.get("provider").and_then(Value::as_object) {
            if let Some(body) = provider.get("body") {
                merge_body_params(&mut spec.body_params, parse_body_params(body)?);
            }
            if let Some(headers) = provider.get("headers") {
                merge_headers(&mut spec.headers, parse_headers(headers)?);
            }
        }
        parsed.push(spec);
    }
    Ok(parsed)
}

fn mode_model_name(base: &ModelSpec, mode_id: &str) -> String {
    let base_name = base.name.as_deref().unwrap_or(base.id.as_str());
    format!("{base_name} {}", title_mode(mode_id))
}

fn title_mode(mode_id: &str) -> String {
    mode_id
        .split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(title_word)
        .collect::<Vec<_>>()
        .join(" ")
}

fn title_word(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut title = first.to_uppercase().collect::<String>();
    title.push_str(chars.as_str());
    title
}

fn merge_body_params(target: &mut Map<String, Value>, incoming: Map<String, Value>) {
    target.extend(incoming);
}

fn merge_headers(target: &mut Vec<HeaderSpec>, incoming: Vec<HeaderSpec>) {
    for header in incoming {
        target.retain(|existing| !existing.name.eq_ignore_ascii_case(&header.name));
        target.push(header);
    }
}

fn parse_model_api(
    value: Option<&Value>,
    source: CatalogSource,
) -> Result<Option<ApiFormat>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(api) = value.as_str() else {
        return Err(format!("api must be one of: {API_FORMATS}"));
    };
    match ApiFormat::parse(api) {
        Some(format) => Ok(Some(format)),
        None if source == CatalogSource::ModelsDev => Ok(None),
        None => Err(format!("api must be one of: {API_FORMATS}")),
    }
}

fn model_input_value(model: &Map<String, Value>, source: CatalogSource) -> Option<&Value> {
    match source {
        CatalogSource::LocalModelsJson => model.get("input"),
        CatalogSource::ModelsDev => model.get("modalities").and_then(|value| value.get("input")),
    }
}

fn model_output_value(model: &Map<String, Value>, source: CatalogSource) -> Option<&Value> {
    match source {
        CatalogSource::LocalModelsJson => model.get("output"),
        CatalogSource::ModelsDev => model
            .get("modalities")
            .and_then(|value| value.get("output")),
    }
}

fn model_tool_call(model: &Map<String, Value>, source: CatalogSource) -> Option<bool> {
    match source {
        CatalogSource::LocalModelsJson => model.get("toolCall"),
        CatalogSource::ModelsDev => model.get("tool_call"),
    }
    .and_then(Value::as_bool)
}

fn model_reasoning_options(model: &Map<String, Value>, source: CatalogSource) -> Option<&Value> {
    match source {
        CatalogSource::LocalModelsJson => model.get("reasoningOptions"),
        CatalogSource::ModelsDev => model.get("reasoning_options"),
    }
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

fn optional_string(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn parse_string_array(value: &Value, label: &str) -> Result<Vec<String>, String> {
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

fn parse_headers(value: &Value) -> Result<Vec<HeaderSpec>, String> {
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

fn parse_body_params(value: &Value) -> Result<Map<String, Value>, String> {
    let params = value
        .as_object()
        .ok_or_else(|| "bodyParams must be an object".to_string())?;
    if params.keys().any(|key| key.trim().is_empty()) {
        return Err("bodyParams must not contain empty keys".to_string());
    }
    Ok(params.clone())
}

fn parse_cache_hints(value: &Value) -> Result<ProviderCacheHintPolicy, String> {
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

#[derive(Debug, Default)]
struct ParsedLimit {
    context_window: Option<u64>,
    max_output_tokens: Option<u32>,
}

fn parse_limit(value: &Value) -> Result<ParsedLimit, String> {
    let limit = value
        .as_object()
        .ok_or_else(|| "limit must be an object".to_string())?;
    let context_window = optional_u64_field(limit, "context", "limit.context")?;
    let max_output_tokens = optional_u64_field(limit, "output", "limit.output")?
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "limit.output must fit in u32".to_string())?;
    Ok(ParsedLimit {
        context_window,
        max_output_tokens,
    })
}

fn optional_u64_field(
    object: &Map<String, Value>,
    field: &str,
    label: &str,
) -> Result<Option<u64>, String> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    value
        .as_u64()
        .map(Some)
        .ok_or_else(|| format!("{label} must be an unsigned integer"))
}

fn parse_modality_array(
    value: &Value,
    source: CatalogSource,
    label: &str,
) -> Result<Vec<ModelModality>, String> {
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    let mut modalities = Vec::new();
    for (index, value) in values.iter().enumerate() {
        let Some(raw) = value.as_str() else {
            return Err(format!("{label}[{index}] has unsupported modality"));
        };
        if let Some(modality) = ModelModality::parse(raw) {
            modalities.push(modality);
        } else if source == CatalogSource::LocalModelsJson {
            return Err(format!("{label}[{index}] has unsupported modality"));
        }
    }
    modalities.sort_by_key(|modality| modality.as_str());
    modalities.dedup();
    Ok(modalities)
}

#[derive(Debug, Default)]
struct ParsedReasoningOptions {
    level_map: Option<ThinkingLevelMap>,
    toggle: bool,
    types: Vec<String>,
}

fn parse_reasoning_options(
    value: Option<&Value>,
    source: CatalogSource,
) -> Result<ParsedReasoningOptions, String> {
    let Some(value) = value else {
        return Ok(ParsedReasoningOptions::default());
    };
    let options = value
        .as_array()
        .ok_or_else(|| "reasoningOptions must be an array".to_string())?;
    let mut parsed = ParsedReasoningOptions::default();
    for (index, option) in options.iter().enumerate() {
        let option = option
            .as_object()
            .ok_or_else(|| format!("reasoningOptions[{index}] must be an object"))?;
        if source == CatalogSource::LocalModelsJson {
            reject_unknown_fields(option, &["type", "values", "max"], "reasoningOptions entry")?;
        }
        let option_type = option
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("reasoningOptions[{index}].type is required"))?;
        parsed.types.push(option_type.to_string());
        match option_type {
            "effort" => {
                let values = option
                    .get("values")
                    .ok_or_else(|| format!("reasoningOptions[{index}].values is required"))?;
                let values = parse_reasoning_effort_values(
                    values,
                    &format!("reasoningOptions[{index}].values"),
                    source,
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

fn parse_reasoning_effort_values(
    value: &Value,
    label: &str,
    source: CatalogSource,
) -> Result<Vec<String>, String> {
    if source == CatalogSource::LocalModelsJson {
        return parse_string_array(value, label);
    }
    let values = value
        .as_array()
        .ok_or_else(|| format!("{label} must be an array"))?;
    Ok(values
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect())
}

fn parse_thinking_level_map(value: Option<&Value>) -> Result<Option<ThinkingLevelMap>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| "thinkingLevelMap must be an object".to_string())?;
    reject_unknown_fields(
        map,
        &["off", "minimal", "low", "medium", "high", "xhigh"],
        "thinkingLevelMap",
    )?;
    Ok(Some(ThinkingLevelMap::new(
        parse_thinking_level_value(map.get("off"), "thinkingLevelMap.off")?,
        parse_thinking_level_value(map.get("minimal"), "thinkingLevelMap.minimal")?,
        parse_thinking_level_value(map.get("low"), "thinkingLevelMap.low")?,
        parse_thinking_level_value(map.get("medium"), "thinkingLevelMap.medium")?,
        parse_thinking_level_value(map.get("high"), "thinkingLevelMap.high")?,
        parse_thinking_level_value(map.get("xhigh"), "thinkingLevelMap.xhigh")?,
    )))
}

fn parse_thinking_level_value(
    value: Option<&Value>,
    label: &str,
) -> Result<Option<ThinkingLevelValue>, String> {
    match value {
        None => Ok(None),
        Some(Value::Null) => Ok(Some(ThinkingLevelValue::Disabled)),
        Some(Value::String(value)) if !value.trim().is_empty() => {
            Ok(Some(ThinkingLevelValue::label(value.trim())))
        }
        Some(_) => Err(format!("{label} must be a string or null")),
    }
}
