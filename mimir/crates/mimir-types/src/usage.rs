//! Token usage and provider usage accounting.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical provider usage for one completed model request.
///
/// `input_tokens` is the complete assembled prompt, including cached input.
/// `output_tokens` excludes reasoning so each output token is represented once.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    /// Provider usage metadata retained for diagnostics and telemetry availability.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_usage: Value,
}

impl Usage {
    /// Whether cache reads were reported, including an explicit zero.
    /// Older persisted records retain explicit zeroes in provider metadata.
    /// A raw positive count with a zero canonical count was not normalized by
    /// its writer; treat it as unknown rather than claiming a measured miss.
    #[must_use]
    pub fn cache_read_reported(&self) -> bool {
        if self.cache_read_tokens > 0 {
            return true;
        }
        let mut metadata = &self.provider_usage;
        loop {
            if [
                "/cache_read_tokens",
                "/openai/prompt_tokens_details/cached_tokens",
                "/openai/prompt_cache_hit_tokens",
                "/openai/cached_tokens",
                "/openai/input_tokens_details/cached_tokens",
                "/anthropic/cache_read_input_tokens",
                "/gemini/cachedContentTokenCount",
            ]
            .iter()
            .any(|path| metadata.pointer(path).and_then(Value::as_u64) == Some(0))
            {
                return true;
            }
            let Some(last) = metadata.get("last_provider_usage") else {
                return false;
            };
            metadata = last;
        }
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens
                .saturating_add(self.output_tokens)
                .saturating_add(self.reasoning_tokens)
        }
    }

    pub fn merge(&mut self, other: &Usage) {
        let cache_read_reported = self.cache_read_reported() || other.cache_read_reported();
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.total_tokens = self
            .input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.reasoning_tokens);
        if self.provider_usage.is_null() {
            self.provider_usage = other.provider_usage.clone();
        } else if !other.provider_usage.is_null() {
            let mut providers = self.provider_usage.as_object().cloned().unwrap_or_default();
            providers.insert(
                "last_provider_usage".to_string(),
                other.provider_usage.clone(),
            );
            self.provider_usage = Value::Object(providers);
        }
        // Preserve reported zeroes even when later stream snapshots omit usage.
        if cache_read_reported {
            if !self.provider_usage.is_object() {
                self.provider_usage = Value::Object(serde_json::Map::default());
            }
            self.provider_usage["cache_read_tokens"] = self.cache_read_tokens.into();
        }
    }

    #[must_use]
    pub fn saturating_difference(&self, earlier: &Usage) -> Self {
        Self {
            input_tokens: self.input_tokens.saturating_sub(earlier.input_tokens),
            output_tokens: self.output_tokens.saturating_sub(earlier.output_tokens),
            reasoning_tokens: self
                .reasoning_tokens
                .saturating_sub(earlier.reasoning_tokens),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_sub(earlier.cache_read_tokens),
            cache_write_tokens: self
                .cache_write_tokens
                .saturating_sub(earlier.cache_write_tokens),
            total_tokens: self.total_tokens.saturating_sub(earlier.total_tokens),
            provider_usage: Value::Null,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_reporting_distinguishes_missing_zero_and_invalid_metadata() {
        for (metadata, expected) in [
            (serde_json::json!({}), false),
            (
                serde_json::json!({"openai": {"cached_tokens": null}}),
                false,
            ),
            (serde_json::json!({"openai": {"cached_tokens": "0"}}), false),
            (serde_json::json!({"openai": {"cached_tokens": 0}}), true),
            (serde_json::json!({"openai": {"cached_tokens": 75}}), false),
            (
                serde_json::json!({"openai": {"prompt_tokens_details": {"cached_tokens": 0}}}),
                true,
            ),
            (
                serde_json::json!({"openai": {"prompt_cache_hit_tokens": 0}}),
                true,
            ),
            (
                serde_json::json!({"openai": {"input_tokens_details": {"cached_tokens": 0}}}),
                true,
            ),
            (
                serde_json::json!({"anthropic": {"cache_read_input_tokens": 0}}),
                true,
            ),
            (
                serde_json::json!({"gemini": {"cachedContentTokenCount": 0}}),
                true,
            ),
        ] {
            let usage = Usage {
                provider_usage: metadata,
                ..Usage::default()
            };
            assert_eq!(usage.cache_read_reported(), expected);
            let restored: Usage =
                serde_json::from_str(&serde_json::to_string(&usage).unwrap()).unwrap();
            assert_eq!(restored.cache_read_reported(), expected);
        }
    }

    #[test]
    fn merging_preserves_reported_zero_from_intermediate_snapshot() {
        let mut usage = Usage::default();
        usage.merge(&Usage {
            provider_usage: serde_json::json!({"openai": {"prompt_tokens": 10}}),
            ..Usage::default()
        });
        usage.merge(&Usage {
            provider_usage: serde_json::json!({"openai": {"cached_tokens": 0}}),
            ..Usage::default()
        });
        usage.merge(&Usage {
            provider_usage: serde_json::json!({"openai": {"completion_tokens": 5}}),
            ..Usage::default()
        });
        assert!(usage.cache_read_reported());
        assert_eq!(usage.cache_read_tokens, 0);
    }
}
