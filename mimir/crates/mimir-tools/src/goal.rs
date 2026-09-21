//! Persistent goal lifecycle and completion-proposal tools.

use async_trait::async_trait;
use mimir_types::{GoalCause, GoalCompletionProposal, GoalContext};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolResult, ToolRetryPolicy, ToolUseScope,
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

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let title = if input.get("action").and_then(Value::as_str) == Some("blocked") {
            "Block goal"
        } else {
            "Pause goal"
        };
        ToolPresentation::new(ToolDisplayKind::Status, title)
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
                    .with_metadata(json!({"goalId": record.id.as_str(), "phase": record.phase}))
            }
            Err(error) => rejected(error),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishGoalInput {
    outcome: String,
    verification: String,
    deliverable: mimir_types::GoalDeliverable,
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

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Answer, "Check goal completion")
            .with_preview(crate::ToolPreviewPolicy::Compact)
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
                "verification": {"type": "string", "minLength": 1},
                "deliverable": {
                    "description": "Tagged report selection: {kind: final_answer, text: report} or {kind: existing_assistant, messages_back: 0}.",
                    "oneOf": [
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "kind": {"type": "string", "const": "existing_assistant"},
                                "messages_back": {"type": "integer", "minimum": 0, "maximum": u32::MAX}
                            },
                            "required": ["kind", "messages_back"]
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "kind": {"type": "string", "const": "final_answer"},
                                "text": {"type": "string", "minLength": 1}
                            },
                            "required": ["kind", "text"]
                        }
                    ]
                }
            },
            "required": ["outcome", "verification", "deliverable"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Submit the goal's closing report for evidence-based completion verification.",
            "Call alone after verifying the full objective. Required fields are outcome, verification, and deliverable. deliverable is a tagged object: {kind: final_answer, text: report} holds the complete report for verbatim publication on acceptance; {kind: existing_assistant, messages_back: 0} selects the assistant text accompanying this call. messages_back counts every assistant message, including tool-only messages; 1 selects the preceding assistant message. Select an existing answer only if it already covers the final state. The report must say what was delivered, key changes, verification evidence, and how to use the result when relevant. Acceptance ends the run without another closing response; a retry provides a concrete gap.",
            &[
                r#"{"outcome":"Completed the task","verification":"Commands and observed results","deliverable":{"kind":"final_answer","text":"Full closing report, including limitations."}}"#,
                r#"{"outcome":"Completed the task","verification":"Commands and observed results","deliverable":{"kind":"existing_assistant","messages_back":0}}"#,
            ],
            "Put kind and text/messages_back inside deliverable. Do not put final_answer or existing_assistant at the request root. A report string belongs in deliverable.text, not directly in deliverable. Markdown and newlines are supported in text; encode them as normal JSON string content. An artifact path is evidence, not a substitute for the closing report. Schema errors occur before verification; correct the shape without shortening or rewriting the report.",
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
        if let mimir_types::GoalDeliverable::FinalAnswer { text } = &input.deliverable
            && text.trim().is_empty()
        {
            return rejected("final_answer text must not be empty");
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
                deliverable: Some(input.deliverable),
            },
        ) {
            Ok(record) => ToolResult::success("Completion proposal recorded for verification.")
                .with_model_guidance(
                    "[GOAL_CHECKING] End this work turn now; do not call more tools. The selected deliverable is published verbatim as the final answer on acceptance; there is no later closing response to fill gaps.",
                )
                .with_metadata(json!({"goalId": record.id.as_str(), "phase": record.phase})),
            Err(error) => rejected(error),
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
                json!({"outcome": "Implemented it", "verification": "Focused tests passed", "deliverable": {"kind": "final_answer", "text": "ABC"}}),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            result.content,
            "Completion proposal recorded for verification."
        );
        let guidance = result
            .model_guidance
            .as_deref()
            .expect("model-only guidance");
        assert!(guidance.starts_with("[GOAL_CHECKING]"));
        assert!(guidance.contains("do not call more tools"));
        assert!(guidance.contains("no later closing response"));
        let record = goal.controller.snapshot().unwrap();
        assert_eq!(record.phase, GoalPhase::Checking);
        assert!(record.proposal.is_some());
        assert!(record.completion.is_none());
    }

    #[tokio::test]
    async fn finish_requires_exactly_one_nonempty_deliverable() {
        for deliverable in [
            Value::Null,
            json!({"kind": "final_answer", "text": "  "}),
            json!({"kind": "final_answer", "text": "ABC", "messages_back": 0}),
            json!({"kind": "existing_assistant", "messages_back": -1}),
            json!({"kind": "existing_assistant", "messages_back": 0, "text": "ABC"}),
        ] {
            let (ctx, goal) = context();
            let result = FinishGoalTool::new(|_| Vec::new())
                .execute(
                    json!({
                        "outcome": "done", "verification": "checked", "deliverable": deliverable
                    }),
                    &ctx,
                )
                .await;
            assert!(result.is_error);
            assert_eq!(goal.controller.snapshot().unwrap().phase, GoalPhase::Active);
        }
    }

    #[tokio::test]
    async fn finish_rejects_active_goal_children() {
        let (ctx, goal) = context();
        let result = FinishGoalTool::new(|_| vec!["agent-1".to_string()])
            .execute(json!({"outcome": "done", "verification": "checked", "deliverable": {"kind": "existing_assistant", "messages_back": 1}}), &ctx)
            .await;
        assert!(result.is_error);
        assert_eq!(goal.controller.snapshot().unwrap().phase, GoalPhase::Active);
    }
}
