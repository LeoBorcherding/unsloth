//! Model router: parse `provider/model` strings and construct the right provider.
//!
//! ```rust,ignore
//! use cersei_provider::router;
//!
//! let (provider, model) = router::from_model_string("openai/gpt-4o")?;
//! let (provider, model) = router::from_model_string("groq/llama-3.1-70b-versatile")?;
//! let (provider, model) = router::from_model_string("gpt-4o")?; // auto-detect
//! ```

use crate::registry::{self, ApiFormat, ProviderEntry};
use crate::{Anthropic, Gemini, OpenAi, Provider};
use cersei_types::{CerseiError, Result};

/// Authentication source for registry-built providers.
///
/// The source is resolved against a selected registry entry. `NoAuth` is only
/// valid for providers whose registry entry has no environment key list.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegistryAuth {
    /// Read credentials from the provider's registered environment variables.
    Environment,
    /// Use an explicit API key supplied by the caller.
    ApiKey(String),
    /// Build a provider that does not require authentication.
    NoAuth,
}

/// Parse a model string and return a configured provider + resolved model name.
///
/// Accepts:
/// - `"provider/model"` — explicit routing (e.g., `"groq/llama-3.1-70b-versatile"`)
/// - `"model-name"` — auto-detect from known prefixes and env vars (e.g., `"gpt-4o"`)
///
/// Returns `(provider, model_name)` where `model_name` has the provider prefix stripped.
///
/// # Errors
/// Returns an error when the provider is unknown, credentials are missing, or
/// provider construction fails.
pub fn from_model_string(model: &str) -> Result<(Box<dyn Provider>, String)> {
    from_model_string_with_auth(model, RegistryAuth::Environment)
}

/// Parses a model string and applies the requested auth source.
///
/// Returns `(provider, model_name)` where `model_name` has the provider prefix
/// stripped and otherwise preserved exactly.
///
/// # Errors
/// Returns an error when the provider is unknown, credentials are missing, or
/// the selected provider cannot be constructed.
pub fn from_model_string_with_auth(
    model: &str,
    auth: RegistryAuth,
) -> Result<(Box<dyn Provider>, String)> {
    // "auto" — pick the first available *keyed* provider's default model.
    //
    // Local providers (Ollama, etc.) are skipped here on purpose: they need
    // explicit opt-in via `--model ollama/<model>` so the CLI never silently
    // starts talking to a daemon the user didn't ask for.
    if model == "auto" {
        let entry = auto_entry_for_auth(&auth)?;
        let model_name = entry.default_model;
        let provider = build_registry_provider(entry, model_name, &auth)?;
        return Ok((provider, model_name.to_string()));
    }

    if let Some((provider_id, model_name)) = model.split_once('/') {
        // Explicit: "anthropic/claude-sonnet-4-6"
        let entry = registry::lookup(provider_id).ok_or_else(|| {
            let known: Vec<&str> = registry::all().iter().map(|e| e.id).collect();
            CerseiError::Config(format!(
                "Unknown provider: '{}'. Known providers: {}",
                provider_id,
                known.join(", ")
            ))
        })?;
        let provider = build_registry_provider(entry, model_name, &auth)?;
        Ok((provider, model_name.to_string()))
    } else {
        // Auto-detect: "gpt-4o" → openai
        let (entry, resolved) = auto_detect(model)?;
        let provider = build_registry_provider(entry, resolved, &auth)?;
        Ok((provider, resolved.to_string()))
    }
}

/// Builds a provider from a registry entry.
///
/// `model` is passed through unchanged to the underlying provider builder.
///
/// # Errors
/// Returns an error when the requested auth source cannot provide credentials
/// for the registry entry or when provider construction fails.
pub fn build_registry_provider(
    entry: &ProviderEntry,
    model: &str,
    auth: &RegistryAuth,
) -> Result<Box<dyn Provider>> {
    let key = resolve_api_key(entry, auth)?;
    match entry.api_format {
        ApiFormat::Anthropic => {
            let key = key.ok_or_else(|| missing_key_error(entry))?;
            let provider = Anthropic::builder()
                .base_url(entry.api_base)
                .api_key(key)
                .model(model)
                .build()?;
            Ok(Box::new(provider))
        }
        ApiFormat::Google => {
            let key = key.ok_or_else(|| missing_key_error(entry))?;
            let provider = Gemini::builder()
                .base_url(entry.api_base)
                .api_key(key)
                .model(model)
                .build()?;
            Ok(Box::new(provider))
        }
        ApiFormat::OpenAiCompatible => {
            let key = key.unwrap_or_else(|| "no-key".to_string());
            let provider = OpenAi::builder()
                .base_url(entry.api_base)
                .api_key(key)
                .model(model)
                .build()?;

            Ok(Box::new(provider))
        }
    }
}

/// List all providers that have valid auth configured.
#[must_use]
pub fn available_providers() -> Vec<&'static ProviderEntry> {
    registry::available()
}

/// List all known providers.
#[must_use]
pub fn all_providers() -> &'static [ProviderEntry] {
    registry::all()
}

// ─── Internal ──────────────────────────────────────────────────────────────

fn resolve_api_key(entry: &ProviderEntry, auth: &RegistryAuth) -> Result<Option<String>> {
    match auth {
        RegistryAuth::Environment => {
            if entry.requires_key() {
                entry
                    .api_key_from_env()
                    .map(Some)
                    .ok_or_else(|| missing_key_error(entry))
            } else {
                Ok(None)
            }
        }
        RegistryAuth::ApiKey(key) => {
            let key = key.trim();
            if key.is_empty() {
                Err(CerseiError::Auth(format!(
                    "No API key for {}. Enter an API key.",
                    entry.name
                )))
            } else {
                Ok(Some(key.to_string()))
            }
        }
        RegistryAuth::NoAuth => {
            if entry.requires_key() {
                Err(missing_key_error(entry))
            } else {
                Ok(None)
            }
        }
    }
}

fn missing_key_error(entry: &ProviderEntry) -> CerseiError {
    if entry.env_keys.is_empty() {
        CerseiError::Auth(format!("No API key for {}.", entry.name))
    } else {
        CerseiError::Auth(format!(
            "No API key for {}. Set {} in your environment.",
            entry.name,
            entry.env_keys.join(" or ")
        ))
    }
}

fn auto_entry_for_auth(auth: &RegistryAuth) -> Result<&'static ProviderEntry> {
    match auth {
        RegistryAuth::Environment => {
            let available = registry::available();
            available
                .iter()
                .find(|e| e.requires_key())
                .copied()
                .ok_or_else(no_auto_provider_error)
        }
        RegistryAuth::ApiKey(_) => registry::all()
            .iter()
            .find(|e| e.requires_key())
            .ok_or_else(no_auto_provider_error),
        RegistryAuth::NoAuth => {
            let available = registry::available();
            available
                .iter()
                .find(|e| !e.requires_key())
                .copied()
                .ok_or_else(no_auto_provider_error)
        }
    }
}

fn no_auto_provider_error() -> CerseiError {
    let all_keys: Vec<String> = registry::all()
        .iter()
        .flat_map(|e| e.env_keys.iter().map(std::string::ToString::to_string))
        .collect();
    CerseiError::Auth(format!(
        "No API keys found. Set one of: {}\n\nOr point at a local provider explicitly, e.g. --model ollama/llama3.1",
        all_keys.join(", ")
    ))
}

/// Auto-detect provider from a bare model name.
fn auto_detect(model: &str) -> Result<(&'static ProviderEntry, &str)> {
    // 1. Check known model prefixes
    let prefix_match = match model {
        m if m.starts_with("claude-") => Some("anthropic"),
        m if m.starts_with("gpt-")
            || m.starts_with("o1")
            || m.starts_with("o3")
            || m.starts_with("gpt5") =>
        {
            Some("openai")
        }
        m if m.starts_with("gemini-") => Some("google"),
        m if m.starts_with("mistral-") || m.starts_with("codestral-") => Some("mistral"),
        m if m.starts_with("deepseek-") => Some("deepseek"),
        m if m.starts_with("grok-") => Some("xai"),
        m if m.starts_with("command-") => Some("cohere"),
        m if m.starts_with("llama") => {
            // llama models could be on Groq, Together, etc.
            // Prefer Groq if key is set, otherwise Together
            if std::env::var("GROQ_API_KEY").is_ok_and(|key| !key.is_empty()) {
                Some("groq")
            } else if std::env::var("TOGETHER_API_KEY").is_ok_and(|key| !key.is_empty()) {
                Some("together")
            } else {
                Some("ollama")
            }
        }
        _ => None,
    };

    if let Some(provider_id) = prefix_match
        && let Some(entry) = registry::lookup(provider_id)
    {
        return Ok((entry, model));
    }

    // 2. Fall back to first available provider
    let available = registry::available();
    if let Some(entry) = available.first() {
        return Ok((entry, model));
    }

    // 3. Nothing available
    let all_keys: Vec<String> = registry::all()
        .iter()
        .flat_map(|e| e.env_keys.iter().map(std::string::ToString::to_string))
        .collect();

    Err(CerseiError::Auth(format!(
        "Cannot detect provider for model '{}'. No API keys found.\n\nSet one of: {}",
        model,
        all_keys.join(", ")
    )))
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_explicit_routing_unknown_provider() {
        let result = from_model_string("nonexistent/some-model");
        assert!(result.is_err());
        match result {
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("nonexistent"),
                    "Error should mention the provider name: {msg}"
                );
            }
            Ok(_) => panic!("Expected error for unknown provider"),
        }
    }

    #[test]
    fn test_auto_detect_prefixes() {
        // These test auto_detect logic without requiring env vars
        let (entry, model) = auto_detect("claude-sonnet-4-6").unwrap_or_else(|_| {
            // If no key is set, it still identifies the provider
            (registry::lookup("anthropic").unwrap(), "claude-sonnet-4-6")
        });
        assert_eq!(entry.id, "anthropic");
        assert_eq!(model, "claude-sonnet-4-6");
    }

    #[test]
    fn test_registry_lookup() {
        assert!(registry::lookup("anthropic").is_some());
        assert!(registry::lookup("openai").is_some());
        assert!(registry::lookup("groq").is_some());
        assert!(registry::lookup("ollama").is_some());
        assert!(registry::lookup("nonexistent").is_none());
    }

    #[test]
    fn test_registry_lookup_new_providers() {
        assert!(registry::lookup("cohere").is_some());
        assert!(registry::lookup("sambanova").is_some());
    }

    #[test]
    fn test_google_native_format() {
        let entry = registry::lookup("google").unwrap();
        assert_eq!(entry.api_format, ApiFormat::Google);
        assert!(entry.api_base.contains("v1beta"));
        assert!(!entry.api_base.contains("openai"));
    }

    #[test]
    fn test_auto_detect_cohere() {
        let (entry, model) = auto_detect("command-r-plus")
            .unwrap_or_else(|_| (registry::lookup("cohere").unwrap(), "command-r-plus"));
        assert_eq!(entry.id, "cohere");
        assert_eq!(model, "command-r-plus");
    }

    #[test]
    fn test_ollama_no_key_required() {
        let entry = registry::lookup("ollama").unwrap();
        assert!(!entry.requires_key());
    }

    #[test]
    fn registry_helper_builds_with_environment_auth_for_no_key_provider() {
        let entry = registry::lookup("ollama").unwrap();

        let provider =
            build_registry_provider(entry, "llama3.1", &RegistryAuth::Environment).unwrap();

        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn registry_helper_builds_with_explicit_api_key_auth() {
        let entry = registry::lookup("anthropic").unwrap();

        let provider = build_registry_provider(
            entry,
            "claude-sonnet-4-6",
            &RegistryAuth::ApiKey("key".into()),
        )
        .unwrap();

        assert_eq!(provider.name(), "anthropic");
    }

    #[test]
    fn registry_helper_builds_with_no_key_auth() {
        let entry = registry::lookup("ollama").unwrap();

        let provider = build_registry_provider(entry, "llama3.1", &RegistryAuth::NoAuth).unwrap();

        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn registry_helper_preserves_model_ids_with_slashes() {
        let (_provider, model) = from_model_string_with_auth(
            "openrouter/anthropic/claude-sonnet-4.5",
            RegistryAuth::ApiKey("key".into()),
        )
        .unwrap();

        assert_eq!(model, "anthropic/claude-sonnet-4.5");
    }

    #[test]
    fn test_all_providers_count() {
        assert!(registry::all().len() >= 15);
    }

    #[test]
    fn test_provider_entry_context_window() {
        let entry = registry::lookup("anthropic").unwrap();
        assert_eq!(entry.context_window("claude-sonnet-4-6"), 200_000);
        assert_eq!(entry.context_window("unknown-model"), 128_000); // fallback
    }
}
