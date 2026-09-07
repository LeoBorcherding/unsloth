//! Persistent goal lifecycle and completion-proposal tools.

use async_trait::async_trait;
use mimir_types::{GoalCause, GoalCompletionProposal, GoalContext};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolResult, ToolRetryPolicy, ToolUseScope,
};

fn rejected(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message.into()).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

#[expect(
    clippy::result_large_err,
    reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
)]
fn goal(ctx: &ToolContext) -> Result<std::sync::Arc<GoalContext>, ToolResult> {
    ctx.extensions
        .get::<GoalContext>()
        .ok_or_else(|| rejected("This tool is only available for an active goal"))
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UpdateGoalAction {
    Pause,
    Blocked,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateGoalInput {
    action: UpdateGoalAction,
    message: String,
}

pub struct UpdateGoalTool;

#[async_trait]
impl Tool for UpdateGoalTool {
    fn name(&self) -> &str {
        crate::tool_names::UPDATE_GOAL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Status
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let success = if input.get("action").and_then(Value::as_str) == Some("blocked") {
            "Goal blocked"
        } else {
            "Goal paused"
        };
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success(success)
                .error("Goal update rejected"),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::GoalOnly
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {"type": "string", "enum": ["pause", "blocked"]},
                "message": {"type": "string", "minLength": 1}
            },
            "required": ["action", "message"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Pause only for one genuine user decision, or block on one concrete external prerequisite. Never use either for difficulty or an actionable failure.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let raw_input = input.clone();
        let input = match serde_json::from_value::<UpdateGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid update_goal input: {error}")),
        };
        let message = input.message.trim().to_string();
        if message.is_empty() {
            return rejected("message must not be empty");
        }
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let Some(record) = goal.controller.snapshot() else {
            return rejected("Goal state is unavailable");
        };
        let result = match input.action {
            UpdateGoalAction::Pause => {
                goal.controller
                    .pause(record.revision, GoalCause::UserInput, Some(message.clone()))
            }
            UpdateGoalAction::Blocked => goal.controller.block(record.revision, message.clone()),
        };
        match result {
            Ok(record) => {
                let tag = match input.action {
                    UpdateGoalAction::Pause => "[GOAL_PAUSED]",
                    UpdateGoalAction::Blocked => "[GOAL_BLOCKED]",
                };
                ToolResult::success(format!("{tag} {message}"))
                    .with_presentation(self.presentation(&raw_input))
                    .with_metadata(json!({"goalId": record.id.as_str(), "phase": record.phase}))
            }
            Err(error) => rejected(error).with_presentation(self.presentation(&raw_input)),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishGoalInput {
    outcome: String,
    verification: String,
}

type IncompleteChildren = std::sync::Arc<dyn Fn(&mimir_types::GoalId) -> Vec<String> + Send + Sync>;

pub struct FinishGoalTool {
    incomplete_children: IncompleteChildren,
}

impl FinishGoalTool {
    pub fn new(
        incomplete_children: impl Fn(&mimir_types::GoalId) -> Vec<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            incomplete_children: std::sync::Arc::new(incomplete_children),
        }
    }
}

#[async_trait]
impl Tool for FinishGoalTool {
    fn name(&self) -> &str {
        crate::tool_names::FINISH_GOAL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Answer
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind())
            .with_preview(crate::ToolPreviewPolicy::Compact)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Checking goal completion")
                    .error("Goal completion proposal rejected"),
            )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::GoalOnly
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "outcome": {"type": "string", "minLength": 1},
                "verification": {"type": "string", "minLength": 1}
            },
            "required": ["outcome", "verification"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Propose completion only after the objective is implemented and checked. Call it alone; a separate model reviews supplied evidence before completing the goal. Include relevant commands, observed results, and artifact references; the root must verify actual behavior.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<FinishGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid finish_goal input: {error}")),
        };
        let outcome = input.outcome.trim().to_string();
        let verification = input.verification.trim().to_string();
        if outcome.is_empty() || verification.is_empty() {
            return rejected("outcome and verification must not be empty");
        }
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let incomplete_children = (self.incomplete_children)(&goal.id);
        if !incomplete_children.is_empty() {
            return rejected(format!(
                "Goal-owned subagent work is still active: {}",
                incomplete_children.join(", ")
            ));
        }
        let Some(record) = goal.controller.snapshot() else {
            return rejected("Goal state is unavailable");
        };
        match goal.controller.propose(
            record.revision,
            GoalCompletionProposal {
                outcome,
                verification,
            },
        ) {
            Ok(record) => ToolResult::success(
                "[GOAL_CHECKING] Completion proposal recorded. End this work turn now; do not call more tools or add a user-facing conclusion.",
            )
            .with_presentation(self.presentation(&Value::Null))
            .with_metadata(json!({"goalId": record.id.as_str(), "phase": record.phase})),
            Err(error) => rejected(error).with_presentation(self.presentation(&Value::Null)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{GoalController, GoalDuration, GoalId, GoalPhase, GoalRecord};

    fn record() -> GoalRecord {
        GoalRecord {
            id: GoalId::new("goal-test"),
            revision: 1,
            objective: "Deliver the change".to_string(),
            phase: GoalPhase::Active,
            cause: mimir_types::GoalCause::Started,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: None,
            completion: None,
            requested_duration: GoalDuration::from_seconds(300),
        }
    }

    fn context() -> (crate::ToolContext, GoalContext) {
        let record = record();
        let goal = GoalContext::with_controller(
            record.id.clone(),
            record.requested_duration,
            GoalController::new(record),
        );
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        ctx.extensions.insert(goal.clone());
        (ctx, goal)
    }

    #[tokio::test]
    async fn pause_and_block_are_semantic_transitions_without_revisions() {
        let (ctx, goal) = context();
        let paused = UpdateGoalTool
            .execute(
                json!({"action": "pause", "message": "Choose the public format"}),
                &ctx,
            )
            .await;
        assert!(!paused.is_error, "{}", paused.content);
        assert!(paused.content.starts_with("[GOAL_PAUSED]"));
        assert_eq!(goal.controller.snapshot().unwrap().phase, GoalPhase::Paused);
        assert!(paused.content.find("revision").is_none());
    }

    #[tokio::test]
    async fn finish_records_a_proposal_but_does_not_complete() {
        let (ctx, goal) = context();
        let result = FinishGoalTool::new(|_| Vec::new())
            .execute(
                json!({"outcome": "Implemented it", "verification": "Focused tests passed"}),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.starts_with("[GOAL_CHECKING]"));
        let record = goal.controller.snapshot().unwrap();
        assert_eq!(record.phase, GoalPhase::Checking);
        assert!(record.proposal.is_some());
        assert!(record.completion.is_none());
    }

    #[tokio::test]
    async fn finish_rejects_active_goal_children() {
        let (ctx, goal) = context();
        let result = FinishGoalTool::new(|_| vec!["agent-1".to_string()])
            .execute(json!({"outcome": "done", "verification": "checked"}), &ctx)
            .await;
        assert!(result.is_error);
        assert_eq!(goal.controller.snapshot().unwrap().phase, GoalPhase::Active);
    }
}
