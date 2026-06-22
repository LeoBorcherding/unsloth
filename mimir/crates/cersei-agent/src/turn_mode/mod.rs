//! Request-local interaction modes for build runs.

pub mod classifier;
pub mod heuristics;
pub mod prompts;
pub mod tool_policy;
pub mod types;

use async_trait::async_trait;
use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolResult};
use serde_json::Value;

pub use classifier::{TurnClassifierRuntime, classify_turn};
pub use types::{BuildSubmode, ClassificationSource, ModeClassification, ModeEscalation, TurnMode};

/// Model-visible tool name for escalating a narrow build submode to Code.
pub const ESCALATE_TO_CODE_TOOL: &str = "escalate_to_code";

/// Request-local mode escalation tool.
#[derive(Debug, Clone, Copy, Default)]
pub struct EscalateToCodeTool;

#[async_trait]
impl Tool for EscalateToCodeTool {
    fn name(&self) -> &str {
        ESCALATE_TO_CODE_TOOL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &'static str {
        "Switch this request from a restricted build submode to full Code mode when implementation, source edits, broader investigation, or user interaction becomes necessary."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason Code mode is now required."
                }
            },
            "required": ["reason"]
        })
    }

    fn contract(&self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: "Escalate a restricted build submode to full Code mode.".to_string(),
            usage: "Use this when FastCode, RunVerify, Setup, or Niche mode can no longer complete the request under its restricted tool policy. Provide the concrete reason Code mode is required so the next request can be rebuilt with Code tools and contract text.".to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: self.use_scope(),
            examples: vec![r#"{"reason":"The verification failure requires source edits."}"#.to_string()],
            recovery: "Call this only once a restricted submode can no longer satisfy the request. Provide a brief reason; the next model request will be rebuilt with Code mode tools and contract text.".to_string(),
        }
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let reason = input
            .get("reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|reason| !reason.is_empty())
            .unwrap_or("Code mode is required.");
        ToolResult::success(format!("Escalating to Code mode: {reason}")).with_metadata(
            serde_json::json!({
                "escalated_to": BuildSubmode::Code.as_str(),
                "reason": reason,
            }),
        )
    }
}
