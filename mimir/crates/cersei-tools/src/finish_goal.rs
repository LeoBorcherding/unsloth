//! Goal-only terminal completion tool.

use async_trait::async_trait;
use cersei_types::GoalTask;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolResult, ToolRetryPolicy, ToolUseScope,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishGoalInput {
    summary: String,
}

pub struct FinishGoalTool;

#[async_trait]
impl Tool for FinishGoalTool {
    fn name(&self) -> &str {
        crate::tool_names::FINISH_GOAL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Answer
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Answer).with_labels(
            ToolDisplayLabels::new()
                .success("Goal finished")
                .error("Goal finish failed"),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::GoalOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "summary": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Complete user-facing result for the goal, including verification and remaining gaps."
                }
            },
            "required": ["summary"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Finish the active goal with its complete user-facing summary.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<FinishGoalInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return ToolResult::error(format!("Invalid finish_goal input: {error}"))
                    .with_retry_policy(ToolRetryPolicy::ContractRejected);
            }
        };
        let summary = input.summary.trim();
        if summary.is_empty() {
            return ToolResult::error("finish_goal.summary must not be empty")
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
        }
        let Some(goal) = ctx.extensions.get::<GoalTask>() else {
            return ToolResult::error("finish_goal is only available for an active goal")
                .with_retry_policy(ToolRetryPolicy::ContractRejected);
        };
        ToolResult::success(summary).with_metadata(serde_json::json!({
            "tool": crate::tool_names::FINISH_GOAL,
            "goalId": goal.id.as_str(),
            "summary": summary,
        }))
    }
}
