use std::time::Duration;

use cersei_tools::{ToolOutputProfile, ToolPresentation};
use cersei_types::{Message, StopReason, Usage};

#[derive(Debug, Clone)]
pub struct AgentOutput {
    pub message: Message,
    pub usage: Usage,
    pub stop_reason: StopReason,
    pub turns: u32,
    pub tool_calls: Vec<ToolCallRecord>,
}

impl AgentOutput {
    #[must_use]
    pub fn text(&self) -> &str {
        self.message.get_text().unwrap_or("")
    }
}

#[derive(Debug, Clone)]
pub struct ToolCallRecord {
    pub name: String,
    pub id: String,
    pub input: serde_json::Value,
    pub result: String,
    pub is_error: bool,
    pub details: serde_json::Value,
    pub output_profile: ToolOutputProfile,
    pub presentation: ToolPresentation,
    pub duration: Duration,
}

/// Agent session access mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    /// Build operation with the configured permission policy.
    #[default]
    Build,
    /// Read-only planning mode.
    Plan,
}
