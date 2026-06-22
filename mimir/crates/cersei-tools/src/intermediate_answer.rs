//! `intermediate_answer` tool: answer Plan Mode side questions.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRetryPolicy, ToolUseScope,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Model-facing `intermediate_answer` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct IntermediateAnswerInput {
    answer: String,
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

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Answering")
                .success("Answered")
                .error("Answer failed"),
        )
    }

    fn description(&self) -> &'static str {
        r"Answer a side question during Plan Mode without replacing the saved plan.

Use this only when the user's message is a side question or clarification and does not require changing
the current saved plan. If the answer changes requirements, scope, architecture, or delivery steps,
edit the saved plan when available and then call submit_plan instead."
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
                "answer": {
                    "type": "string",
                    "description": "Concise answer to the user's side question. Do not include a full replacement plan."
                }
            },
            "required": ["answer"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Answer a Plan Mode side question without replacing the saved plan.",
            "Use this when the user asks a side question during plan review and no saved plan changes are required. Keep the answer concise and grounded in the current plan/code context. Do not use this for approvals, implementation requests, or plan changes.",
            &[
                r#"{"answer":"The current plan keeps the API unchanged; it only updates the CLI-side request builder and tests."}"#,
            ],
            "If the answer reveals that the plan should change, edit the saved plan if one exists and call submit_plan instead.",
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
        let answer = input.answer.trim();
        if answer.is_empty() {
            return ToolResult::error("intermediate_answer.answer must not be empty")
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
    use crate::ToolUseScope;

    #[test]
    fn intermediate_answer_is_plan_only_and_permissionless() {
        let tool = IntermediateAnswerTool;

        assert_eq!(tool.use_scope(), ToolUseScope::PlanOnly);
        assert_eq!(tool.permission_level(), PermissionLevel::None);
        assert_eq!(tool.contract().name, crate::tool_names::INTERMEDIATE_ANSWER);
    }
}
