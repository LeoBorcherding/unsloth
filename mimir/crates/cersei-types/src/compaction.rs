//! Context compaction status and token accounting types.

use serde::{Deserialize, Serialize};

/// Token counts by request category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextTokenBreakdown {
    pub total_tokens: u64,
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub output_reserve_tokens: u64,
}

impl std::fmt::Display for ContextTokenBreakdown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "system={}, tools={}, conversation={}, tool_results={}, attachments={}, output_reserve={}",
            self.system_prompt_tokens,
            self.tool_definitions_tokens,
            self.conversation_history_tokens,
            self.tool_results_tokens,
            self.attachments_tokens,
            self.output_reserve_tokens
        )
    }
}

/// Identifies whether compaction solved request pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionStatus {
    Succeeded,
    Ineffective,
    Failed,
}

impl ContextCompactionStatus {
    /// Returns the stable serialized status name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Ineffective => "ineffective",
            Self::Failed => "failed",
        }
    }
}

/// Explains why context compaction did not fully solve pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionReason {
    StaticOverheadExceedsContextWindow,
    NothingNew,
    ActiveTurnOnly,
    NoSafeCompletedHistory,
    NoTokenSavings,
    SummaryModelFailed,
}

impl ContextCompactionReason {
    /// Returns the stable serialized reason name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticOverheadExceedsContextWindow => "static_overhead_exceeds_context_window",
            Self::NothingNew => "nothing_new",
            Self::ActiveTurnOnly => "active_turn_only",
            Self::NoSafeCompletedHistory => "no_safe_completed_history",
            Self::NoTokenSavings => "no_token_savings",
            Self::SummaryModelFailed => "summary_model_failed",
        }
    }
}

/// Identifies how context was compacted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCompactionStrategy {
    LlmSummary,
}

impl ContextCompactionStrategy {
    /// Returns the stable serialized strategy name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmSummary => "llm_summary",
        }
    }
}
