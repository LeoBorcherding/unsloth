//! `synthetic_output` tool: return structured JSON data for headless coordinator sessions.

use async_trait::async_trait;
use serde_json::Value;

use crate::{PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolResult};

pub struct SyntheticOutputTool;

#[async_trait]
impl Tool for SyntheticOutputTool {
    fn name(&self) -> &str {
        crate::tool_names::SYNTHETIC_OUTPUT
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Return structured JSON output for programmatic consumption. Used by coordinator and headless Mimir runs."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "data": {
                    "description": "Structured data to return (any valid JSON)"
                }
            },
            "required": ["data"]
        })
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let data = input.get("data").cloned().unwrap_or(Value::Null);
        ToolResult::success(serde_json::to_string_pretty(&data).unwrap_or_default())
            .with_metadata(serde_json::json!({"type": "synthetic_output", "data": data}))
    }
}
