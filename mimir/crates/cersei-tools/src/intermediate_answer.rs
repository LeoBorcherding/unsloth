//! `intermediate_answer` tool: answer Plan Mode side questions.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRetryPolicy, ToolUseScope,
};

/// Model-facing `intermediate_answer` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct IntermediateAnswerInput {
    full_answer: String,
}

/// Plan-only tool for answering side questions without replacing a plan.
pub struct IntermediateAnswerTool;

#[async_trait]
impl Tool for IntermediateAnswerTool {
    fn name(&self) -> &str {
        crate::tool_names::INTERMEDIATE_ANSWER
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Plan
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Answered")
                .error("Answer failed"),
        )
    }

    fn description(&self) -> &'static str {
        r"Answer a side question during Plan Mode without replacing the saved plan.

Use this only when the user's message is a side question or clarification and does not require changing
the current saved plan. If the answer changes requirements, scope, architecture, or delivery steps,
edit the saved plan when available and then call submit instead."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::PlanOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "full_answer": {
                    "type": "string",
                    "description": "Complete answer to the `<issue_description>`. Must be formatted as valid Markdown. NO LEVEL 1 OR LEVEL 2 HEADERS ALLOWED (# or ##). Only use level 3 (###) headers and smaller. Don't enclose the answer in any type of quotes."
                }
            },
            "required": ["full_answer"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Answer a Plan Mode side question without replacing the saved plan.",
            "Capability: returns a concise answer to a Plan Mode side question without replacing the saved plan. Input is the complete answer text. The answer should stay grounded in the current plan/code context and is not an approval, implementation request, or plan-change mechanism.",
            &[
                r#"{"full_answer":"The current plan keeps the API unchanged; it only updates the CLI-side request builder and tests."}"#,
            ],
            "If the answer reveals that the plan should change, edit the saved plan if one exists and call submit instead.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<IntermediateAnswerInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return ToolResult::error(format!("Invalid intermediate_answer input: {error}"))
                    .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };
        let answer = input.full_answer.trim();
        if answer.is_empty() {
            return ToolResult::error("intermediate_answer.full_answer must not be empty")
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
        }

        ToolResult::success(answer).with_metadata(serde_json::json!({
            "tool": crate::tool_names::INTERMEDIATE_ANSWER,
            "answer": answer,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_answer_is_plan_only_and_permissionless() {
        let tool = IntermediateAnswerTool;

        assert_eq!(tool.use_scope(), ToolUseScope::PlanOnly);
        assert_eq!(tool.permission_level(), PermissionLevel::None);
        assert_eq!(tool.contract().name, crate::tool_names::INTERMEDIATE_ANSWER);
    }

    #[tokio::test]
    async fn intermediate_answer_returns_side_answer_without_plan_replacement_metadata() {
        let tool = IntermediateAnswerTool;
        let ctx = crate::test_support::tool_context(std::env::temp_dir());

        let result = tool
            .execute(
                serde_json::json!({
                    "full_answer": "The saved plan already preserves the public API."
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            result.content,
            "The saved plan already preserves the public API."
        );
        let metadata = result.metadata.expect("side answer metadata");
        assert_eq!(metadata["tool"], crate::tool_names::INTERMEDIATE_ANSWER);
        assert_eq!(metadata["answer"], result.content);
        assert!(metadata.get("plan").is_none());
    }
}
