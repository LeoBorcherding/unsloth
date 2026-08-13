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
    /// Raw provider payload retained for diagnostics only.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub provider_usage: Value,
}

impl Usage {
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
