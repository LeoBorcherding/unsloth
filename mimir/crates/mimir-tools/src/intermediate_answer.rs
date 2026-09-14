//! `intermediate_answer` tool: answer Plan Mode side questions.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolPresentation, ToolResult,
    ToolRetryPolicy, ToolUseScope,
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

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(crate::ToolDisplayKind::Answer, "Answer")
            .with_running_title("Answering")
            .with_semantic_content(mimir_types::ToolSemanticContent::AnswerMarkdown)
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
                    "description": "Complete answer to the current side question, not a replacement plan. Use Markdown without enclosing quotes; any headings must be level 3 (###) or deeper."
                }
            },
            "required": ["full_answer"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Answer a Plan Mode side question without replacing the saved plan. Use submit instead when the plan must change.",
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

        ToolResult::success(answer)
            .with_display_content(vec![mimir_types::DisplayContent::text(answer)])
            .with_metadata(serde_json::json!({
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
        let contract = tool.contract();
        let answer_description = contract.schema["properties"]["full_answer"]["description"]
            .as_str()
            .expect("answer description");
        assert!(answer_description.contains("current side question"));
        assert!(answer_description.contains("not a replacement plan"));
        assert!(!answer_description.contains("<issue_description>"));

        assert_eq!(
            tool.presentation(&Value::Null).display_kind,
            crate::ToolDisplayKind::Answer
        );

        assert_eq!(
            tool.presentation(&Value::Null).semantic_content,
            Some(mimir_types::ToolSemanticContent::AnswerMarkdown)
        );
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
        assert_eq!(
            result.display_content,
            vec![mimir_types::DisplayContent::text(&result.content)]
        );
        let metadata = result.metadata.expect("side answer metadata");
        assert_eq!(metadata["tool"], crate::tool_names::INTERMEDIATE_ANSWER);
        assert_eq!(metadata["answer"], result.content);
        assert!(metadata.get("plan").is_none());
    }
}
