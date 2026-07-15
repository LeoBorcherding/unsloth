//! Token usage and provider usage accounting.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ─── Usage / Cost ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Provider-specific usage data (e.g. cache creation input tokens).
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
                .saturating_add(self.cache_read_tokens())
                .saturating_add(self.cache_write_tokens())
        }
    }

    /// Returns the provider-observed assembled request input.
    ///
    /// Provider adapters normalize `input_tokens` to exclude cache input, so
    /// cache reads and writes are added exactly once here.
    #[must_use]
    pub fn observed_input_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_read_tokens())
            .saturating_add(self.cache_write_tokens())
    }

    #[must_use]
    pub fn cache_read_tokens(&self) -> u64 {
        provider_usage_u64(&self.provider_usage, "cache_read_tokens")
    }

    #[must_use]
    pub fn cache_write_tokens(&self) -> u64 {
        provider_usage_u64(&self.provider_usage, "cache_write_tokens")
    }

    #[must_use]
    pub fn cache_prompt_tokens(&self) -> u64 {
        let prompt_tokens = provider_usage_u64(&self.provider_usage, "cache_prompt_tokens");
        if prompt_tokens > 0 {
            prompt_tokens
        } else {
            self.input_tokens
                .saturating_add(self.cache_read_tokens())
                .saturating_add(self.cache_write_tokens())
        }
    }

    pub fn merge(&mut self, other: &Usage) {
        let cache_read_tokens = self
            .cache_read_tokens()
            .saturating_add(other.cache_read_tokens());
        let cache_write_tokens = self
            .cache_write_tokens()
            .saturating_add(other.cache_write_tokens());
        let cache_prompt_tokens = normalized_cache_prompt_tokens(self)
            .saturating_add(normalized_cache_prompt_tokens(other));
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.total_tokens = self
            .input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(cache_read_tokens)
            .saturating_add(cache_write_tokens);
        if let (Some(a), Some(b)) = (self.cost_usd, other.cost_usd) {
            self.cost_usd = Some(a + b);
        } else if other.cost_usd.is_some() {
            self.cost_usd = other.cost_usd;
        }
        self.provider_usage = merged_provider_usage(
            &self.provider_usage,
            &other.provider_usage,
            cache_read_tokens,
            cache_write_tokens,
            cache_prompt_tokens,
        );
    }
}

fn provider_usage_u64(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn normalized_cache_prompt_tokens(usage: &Usage) -> u64 {
    let prompt_tokens = provider_usage_u64(&usage.provider_usage, "cache_prompt_tokens");
    if prompt_tokens > 0 {
        return prompt_tokens;
    }
    if usage.cache_read_tokens() == 0 && usage.cache_write_tokens() == 0 {
        return 0;
    }
    usage
        .input_tokens
        .saturating_add(usage.cache_read_tokens())
        .saturating_add(usage.cache_write_tokens())
}

fn merged_provider_usage(
    current: &Value,
    incoming: &Value,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    cache_prompt_tokens: u64,
) -> Value {
    if current.is_null()
        && incoming.is_null()
        && cache_read_tokens == 0
        && cache_write_tokens == 0
        && cache_prompt_tokens == 0
    {
        return Value::Null;
    }

    let mut map = current.as_object().cloned().unwrap_or_default();
    if !incoming.is_null() {
        map.insert("last_provider_usage".to_string(), incoming.clone());
    }
    if cache_read_tokens > 0 {
        map.insert(
            "cache_read_tokens".to_string(),
            Value::Number(cache_read_tokens.into()),
        );
    }
    if cache_write_tokens > 0 {
        map.insert(
            "cache_write_tokens".to_string(),
            Value::Number(cache_write_tokens.into()),
        );
    }
    if cache_prompt_tokens > 0 {
        map.insert(
            "cache_prompt_tokens".to_string(),
            Value::Number(cache_prompt_tokens.into()),
        );
    }
    Value::Object(map)
}
