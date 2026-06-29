//! Shared runtime error type and retry helpers.

use crate::compaction::ContextTokenBreakdown;
use chrono::{DateTime, Utc};
use std::time::Duration;

#[derive(thiserror::Error, Debug)]
pub enum CerseiError {
    #[error("Provider error: {0}")]
    Provider(String),

    #[error("Provider error {status}: {message}")]
    ProviderStatus { status: u16, message: String },

    #[error("Provider stream error: {message}")]
    ProviderStream {
        message: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    #[error("Authentication error: {0}")]
    Auth(String),

    #[error("Tool error: {0}")]
    Tool(String),

    #[error("Permission denied: {0}")]
    Permission(String),

    #[error("Rate limit exceeded")]
    RateLimit { retry_after: Option<Duration> },

    #[error("Context overflow: {used}/{limit} tokens ({breakdown})")]
    ContextOverflow {
        used: u64,
        limit: u64,
        breakdown: ContextTokenBreakdown,
    },

    #[error("Cancelled")]
    Cancelled,

    #[error("Agent is already running")]
    AlreadyRunning,

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("MCP error: {0}")]
    Mcp(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("{0}")]
    Other(#[from] anyhow::Error),
}

/// Provider HTTP statuses that are safe to retry.
///
/// Includes 520 because some gateways use it for transient upstream failures.
pub const RETRYABLE_PROVIDER_STATUSES: [u16; 7] = [429, 500, 502, 503, 504, 520, 529];

/// Returns whether a provider HTTP status is transient.
#[must_use]
pub fn is_retryable_provider_status(status: u16) -> bool {
    RETRYABLE_PROVIDER_STATUSES.contains(&status)
}

/// Parses retry delay hints from provider HTTP response headers.
#[must_use]
pub fn retry_after_from_headers(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get("retry-after-ms")
        .and_then(|value| value.to_str().ok())
        .and_then(retry_after_millis)
        .or_else(|| {
            headers
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(retry_after_seconds_or_date)
        })
}

fn retry_after_millis(value: &str) -> Option<Duration> {
    let millis = value.trim().parse::<f64>().ok()?;
    millis.is_finite().then(|| {
        let seconds = millis.max(0.0) / 1000.0;
        Duration::from_secs_f64(seconds)
    })
}

fn retry_after_seconds_or_date(value: &str) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<f64>()
        && seconds.is_finite()
    {
        return Some(Duration::from_secs_f64(seconds.max(0.0)));
    }

    let date = DateTime::parse_from_rfc2822(value).ok()?;
    date.with_timezone(&Utc)
        .signed_duration_since(Utc::now())
        .to_std()
        .ok()
        .or(Some(Duration::ZERO))
}

fn provider_message_status(message: &str) -> Option<u16> {
    let status = message.strip_prefix("HTTP ")?;
    let status = status.split_once(':').map_or(status, |(status, _)| status);
    status.trim().parse().ok()
}

impl CerseiError {
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(self, CerseiError::RateLimit { .. })
            || match self {
                CerseiError::ProviderStatus { status, .. } => is_retryable_provider_status(*status),
                CerseiError::Provider(message) => {
                    provider_message_status(message).is_some_and(is_retryable_provider_status)
                }
                CerseiError::ProviderStream { retryable, .. } => *retryable,
                _ => false,
            }
    }

    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimit { retry_after } | Self::ProviderStream { retry_after, .. } => {
                *retry_after
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn is_context_limit(&self) -> bool {
        matches!(self, CerseiError::ContextOverflow { .. })
    }
}

pub type Result<T> = std::result::Result<T, CerseiError>;
