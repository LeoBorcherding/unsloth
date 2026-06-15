//! AskUserQuestion tool: prompt the user for input during agent execution.

use super::*;
use serde::Deserialize;

pub struct AskUserQuestionTool;

#[async_trait]
impl Tool for AskUserQuestionTool {
    fn name(&self) -> &str {
        crate::tool_names::ASK_USER
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Ask the user a question and wait for their response. Use when you need clarification or input."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "question": { "type": "string", "description": "The question to ask the user" }
            },
            "required": ["question"]
        })
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            question: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        // In Mimir headless mode, return the question as-is for the caller to
        // handle at the application boundary. A real interactive protocol
        // should add request ids, decision delivery, and cancellation handling.
        ToolResult::success(format!(
            "[Question for user]: {}\n\n(Waiting for user response via event handler)",
            input.question
        ))
    }
}
