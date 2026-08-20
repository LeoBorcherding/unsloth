//! Context token accounting types.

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
