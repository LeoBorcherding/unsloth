//! `AskUserQuestion` prompts the user during agent execution.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolPresentation,
    ToolPreviewPolicy, ToolResult,
};

pub struct AskUserQuestionTool;

#[async_trait]
impl Tool for AskUserQuestionTool {
    fn name(&self) -> &str {
        crate::tool_names::ASK_USER
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::UserRequest
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::UserRequest)
            .with_labels(
                ToolDisplayLabels::new()
                    .running("Awaiting user response")
                    .success("Asked user")
                    .error("User request failed")
                    .empty("Asked user"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn description(&self) -> &'static str {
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
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        ToolResult::success("User response requested.")
            .with_metadata(serde_json::json!({ "question": input.question }))
            .with_presentation(self.presentation())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ask_user_returns_typed_request_metadata() {
        let tool = AskUserQuestionTool;
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let result = tool
            .execute(
                serde_json::json!({ "question": "Which file should I edit?" }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert_eq!(result.content, "User response requested.");
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("question"))
                .and_then(Value::as_str),
            Some("Which file should I edit?")
        );
        assert_eq!(
            result
                .presentation
                .as_ref()
                .map(|presentation| presentation.display_kind),
            Some(ToolDisplayKind::UserRequest)
        );
    }
}
