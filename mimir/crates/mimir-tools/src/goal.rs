//! Persistent goal planning, progress, and completion tools.

use async_trait::async_trait;
use mimir_types::{
    AcceptanceStatus, DeliveryStep, DeliveryStepStatus, GoalAcceptance, GoalCompletion,
    GoalContext, GoalPhase, GoalPlan, GoalStopReason, PlanKind,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolResult, ToolRetryPolicy, ToolUseScope,
};

fn rejected(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message.into()).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn goal(ctx: &ToolContext) -> Result<std::sync::Arc<GoalContext>, ToolResult> {
    ctx.extensions
        .get::<GoalContext>()
        .ok_or_else(|| rejected("This tool is only available for a persistent goal"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct SetGoalPlanInput {
    revision: u64,
    kind: PlanKind,
    acceptance: Vec<String>,
    steps: Vec<String>,
}

pub struct SetGoalPlanTool;

#[async_trait]
impl Tool for SetGoalPlanTool {
    fn name(&self) -> &str {
        crate::tool_names::SET_GOAL_PLAN
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Plan
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let success = if input.get("kind").and_then(Value::as_str) == Some("planned") {
            "Goal plan ready"
        } else {
            "Goal started"
        };
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success(success)
                .error("Goal plan rejected"),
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
                "revision": {"type": "integer", "minimum": 1},
                "kind": {"type": "string", "enum": ["direct", "planned"]},
                "acceptance": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                "steps": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}
            },
            "required": ["revision", "kind", "acceptance", "steps"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Set the complete acceptance contract and ordered steps. Direct requires one step and starts now; Planned waits for /goal resume.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let raw_input = input.clone();
        let input = match serde_json::from_value::<SetGoalPlanInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid set_goal_plan input: {error}")),
        };
        if input.acceptance.iter().any(|item| item.trim().is_empty())
            || input.steps.iter().any(|step| step.trim().is_empty())
        {
            return rejected("acceptance and steps must contain only nonblank strings");
        }
        if input.kind == PlanKind::Direct && input.steps.len() != 1 {
            return rejected("A Direct goal must have exactly one step");
        }
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let kind = input.kind;
        let steps = input
            .steps
            .into_iter()
            .map(|text| DeliveryStep {
                text,
                status: DeliveryStepStatus::Pending,
            })
            .collect::<Vec<_>>();
        let acceptance = input
            .acceptance
            .into_iter()
            .map(|text| GoalAcceptance {
                text,
                status: AcceptanceStatus::Pending,
                evidence: None,
            })
            .collect::<Vec<_>>();
        let result = goal.controller.change(input.revision, move |record| {
            let initial = record.phase == GoalPhase::Planning;
            if !initial && record.pending_amendments.is_empty() {
                return Err(
                    "set_goal_plan may replace an existing plan only for a pending amendment"
                        .to_string(),
                );
            }
            record.plan = Some(GoalPlan { kind, steps });
            record.acceptance = acceptance;
            record.pending_amendments.clear();
            record.checkpoint.clear();
            record.blocker = None;
            record.completion = None;
            record.last_stop_reason = None;
            if initial || record.phase == GoalPhase::AwaitingConfirmation {
                if kind == PlanKind::Direct {
                    record.phase = GoalPhase::Active;
                    record.work_rounds_started = record.work_rounds_started.max(1);
                } else {
                    record.phase = GoalPhase::AwaitingConfirmation;
                    record.last_stop_reason = Some(GoalStopReason::AwaitingConfirmation);
                }
            }
            Ok(())
        });
        match result {
            Ok(record) => ToolResult::success(format!(
                "[GOAL_PLAN] revision={} phase={:?}",
                record.revision, record.phase
            ))
            .with_presentation(self.presentation(&raw_input))
            .with_metadata(json!({"goalId": record.id.as_str(), "revision": record.revision, "phase": record.phase})),
            Err(error) => rejected(error).with_presentation(self.presentation(&raw_input)),
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UpdateGoalAction {
    Progress,
    Pause,
    Blocked,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct AcceptanceUpdate {
    index: usize,
    status: AcceptanceStatus,
    evidence: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct UpdateGoalInput {
    revision: u64,
    action: UpdateGoalAction,
    step_index: Option<usize>,
    step_status: Option<DeliveryStepStatus>,
    acceptance_updates: Option<Vec<AcceptanceUpdate>>,
    checkpoint: Option<String>,
    message: Option<String>,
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
        let success = match input.get("action").and_then(Value::as_str) {
            Some("pause") => "Goal paused",
            Some("blocked") => "Goal blocked",
            _ => "Goal progress updated",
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
                "revision": {"type": "integer", "minimum": 1},
                "action": {"type": "string", "enum": ["progress", "pause", "blocked"]},
                "stepIndex": {"type": ["integer", "null"], "minimum": 0},
                "stepStatus": {"type": ["string", "null"], "enum": ["pending", "in_progress", "done", null]},
                "acceptanceUpdates": {"type": ["array", "null"], "items": {
                    "type": "object", "additionalProperties": false,
                    "properties": {
                        "index": {"type": "integer", "minimum": 0},
                        "status": {"type": "string", "enum": ["pending", "met"]},
                        "evidence": {"type": ["string", "null"]}
                    },
                    "required": ["index", "status"]
                }},
                "checkpoint": {"type": ["string", "null"]},
                "message": {"type": ["string", "null"]}
            },
            "required": ["revision", "action"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Persist progress, pause for one required user decision, or record one grounded blocker after round 3. Indices are zero-based.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let raw_input = input.clone();
        let input = match serde_json::from_value::<UpdateGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid update_goal input: {error}")),
        };
        let goal = match goal(ctx) {
            Ok(goal) => goal,
            Err(result) => return result,
        };
        let result = match input.action {
            UpdateGoalAction::Progress => update_progress(input, &goal),
            UpdateGoalAction::Pause => pause(input, &goal),
            UpdateGoalAction::Blocked => block(input, &goal),
        };
        match result {
            Ok(record) => ToolResult::success(format!(
                "[GOAL_UPDATE] revision={} phase={:?}",
                record.revision, record.phase
            ))
            .with_presentation(self.presentation(&raw_input))
            .with_metadata(json!({"goalId": record.id.as_str(), "revision": record.revision, "phase": record.phase})),
            Err(error) => rejected(error).with_presentation(self.presentation(&raw_input)),
        }
    }
}

fn update_progress(
    input: UpdateGoalInput,
    goal: &std::sync::Arc<GoalContext>,
) -> Result<mimir_types::GoalRecord, String> {
    let checkpoint = input.checkpoint.or(input.message);
    if input.step_index.is_some() != input.step_status.is_some() {
        return Err("stepIndex and stepStatus must be supplied together".to_string());
    }
    if input.step_index.is_none()
        && input.acceptance_updates.as_ref().is_none_or(Vec::is_empty)
        && checkpoint.is_none()
    {
        return Err("progress requires a step, acceptance update, or checkpoint".to_string());
    }
    goal.controller.change(input.revision, move |record| {
        if record.phase != GoalPhase::Active {
            return Err("progress requires an active goal".to_string());
        }
        let plan = record
            .plan
            .as_mut()
            .ok_or_else(|| "Goal planning is incomplete".to_string())?;
        if let (Some(index), Some(status)) = (input.step_index, input.step_status) {
            let step = plan
                .steps
                .get_mut(index)
                .ok_or_else(|| format!("stepIndex {index} is out of range"))?;
            step.status = status;
        }
        for update in input.acceptance_updates.unwrap_or_default() {
            let item = record
                .acceptance
                .get_mut(update.index)
                .ok_or_else(|| format!("acceptance index {} is out of range", update.index))?;
            match update.status {
                AcceptanceStatus::Met => {
                    let evidence = update.evidence.unwrap_or_default();
                    if evidence.trim().is_empty() {
                        return Err(format!(
                            "acceptance index {} requires nonblank evidence",
                            update.index
                        ));
                    }
                    item.status = AcceptanceStatus::Met;
                    item.evidence = Some(evidence);
                }
                AcceptanceStatus::Pending => {
                    item.status = AcceptanceStatus::Pending;
                    item.evidence = None;
                }
            }
        }
        if let Some(checkpoint) = checkpoint {
            record.checkpoint = checkpoint;
        }
        Ok(())
    })
}

fn pause(
    input: UpdateGoalInput,
    goal: &std::sync::Arc<GoalContext>,
) -> Result<mimir_types::GoalRecord, String> {
    if input.step_index.is_some()
        || input.step_status.is_some()
        || input.acceptance_updates.is_some()
        || input.checkpoint.is_some()
    {
        return Err("pause accepts only revision, action, and message".to_string());
    }
    let message = input.message.unwrap_or_default();
    if message.trim().is_empty() {
        return Err("pause requires one concrete question in message".to_string());
    }
    goal.controller.change(input.revision, move |record| {
        if record.phase != GoalPhase::Active {
            return Err("Only an active goal can pause for user input".to_string());
        }
        record.phase = GoalPhase::Paused;
        record.last_stop_reason = Some(GoalStopReason::UserInput);
        record.checkpoint = message;
        Ok(())
    })
}

fn block(
    input: UpdateGoalInput,
    goal: &std::sync::Arc<GoalContext>,
) -> Result<mimir_types::GoalRecord, String> {
    if input.step_index.is_some()
        || input.step_status.is_some()
        || input.acceptance_updates.is_some()
        || input.checkpoint.is_some()
    {
        return Err("blocked accepts only revision, action, and message".to_string());
    }
    let message = input.message.unwrap_or_default();
    if message.trim().is_empty() {
        return Err("blocked requires one grounded handoff in message".to_string());
    }
    goal.controller.change(input.revision, move |record| {
        if record.phase != GoalPhase::Active {
            return Err("Only an active goal can be blocked".to_string());
        }
        if record.work_rounds_started < 3 {
            return Err("A goal cannot be blocked before work round 3".to_string());
        }
        record.phase = GoalPhase::Blocked;
        record.last_stop_reason = Some(GoalStopReason::Blocked);
        record.blocker = Some(message);
        Ok(())
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishGoalInput {
    revision: u64,
    summary: String,
}

pub struct FinishGoalTool {
    incomplete_children: std::sync::Arc<dyn Fn(&mimir_types::GoalId) -> Vec<String> + Send + Sync>,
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
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Goal completed")
                .error("Goal completion rejected"),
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
                "revision": {"type": "integer", "minimum": 1},
                "summary": {"type": "string", "minLength": 1}
            },
            "required": ["revision", "summary"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Complete an active goal after every step is done and every acceptance item has current evidence.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<FinishGoalInput>(input) {
            Ok(input) => input,
            Err(error) => return rejected(format!("Invalid finish_goal input: {error}")),
        };
        if input.summary.trim().is_empty() {
            return rejected("summary must not be empty");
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
        let summary = input.summary;
        let completion_summary = summary.clone();
        let result = goal.controller.change(input.revision, move |record| {
            if record.phase != GoalPhase::Active {
                return Err("finish_goal requires an active goal".to_string());
            }
            if !record.pending_amendments.is_empty() {
                return Err("Pending amendments must be reconciled before completion".to_string());
            }
            let plan = record
                .plan
                .as_ref()
                .ok_or_else(|| "Goal planning is incomplete".to_string())?;
            if plan.steps.iter().any(|step| !step.status.is_terminal()) {
                return Err("Every goal step must be done before completion".to_string());
            }
            for (index, item) in record.acceptance.iter().enumerate() {
                if item.status != AcceptanceStatus::Met
                    || item
                        .evidence
                        .as_deref()
                        .is_none_or(|value| value.trim().is_empty())
                {
                    return Err(format!(
                        "acceptance index {index} is not met with current evidence"
                    ));
                }
            }
            record.phase = GoalPhase::Complete;
            record.last_stop_reason = None;
            record.completion = Some(GoalCompletion { summary });
            Ok(())
        });
        match result {
            Ok(record) => ToolResult::success(format!(
                "[GOAL_COMPLETE] revision={}. Write one short grounded closing message, call no more tools, and end naturally.",
                record.revision
            ))
            .with_presentation(self.presentation(&Value::Null))
            .with_metadata(json!({
                "goalId": record.id.as_str(),
                "revision": record.revision,
                "accepted": true,
                "summary": completion_summary,
            })),
            Err(error) => rejected(error).with_presentation(self.presentation(&Value::Null)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{GoalController, GoalDuration, GoalId, GoalRecord};

    fn record(rounds: u32) -> GoalRecord {
        GoalRecord {
            id: GoalId::new("goal-test"),
            revision: 1,
            objective: "Deliver the change".to_string(),
            pending_amendments: Vec::new(),
            phase: GoalPhase::Planning,
            plan: None,
            acceptance: Vec::new(),
            checkpoint: String::new(),
            work_rounds_started: rounds,
            blocker: None,
            last_stop_reason: None,
            completion: None,
            requested_duration: GoalDuration::from_seconds(300),
        }
    }

    fn context(record: GoalRecord) -> (crate::ToolContext, GoalContext) {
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
    async fn direct_plan_progress_and_finish_are_one_pass() {
        let (ctx, goal) = context(record(0));
        let planned = SetGoalPlanTool
            .execute(
                json!({
                    "revision": 1,
                    "kind": "direct",
                    "acceptance": ["focused test passes"],
                    "steps": ["implement and test"]
                }),
                &ctx,
            )
            .await;
        assert!(!planned.is_error, "{}", planned.content);
        let current = goal.controller.snapshot().unwrap();
        assert_eq!(current.phase, GoalPhase::Active);
        assert_eq!(current.work_rounds_started, 1);

        let updated = UpdateGoalTool
            .execute(
                json!({
                    "revision": current.revision,
                    "action": "progress",
                    "stepIndex": 0,
                    "stepStatus": "done",
                    "acceptanceUpdates": [{"index": 0, "status": "met", "evidence": "1 test passed"}],
                    "checkpoint": "implemented and verified",
                    "message": "implementation and verification are complete"
                }),
                &ctx,
            )
            .await;
        assert!(!updated.is_error, "{}", updated.content);

        assert_eq!(
            goal.controller.snapshot().unwrap().checkpoint,
            "implemented and verified"
        );

        let current = goal.controller.snapshot().unwrap();
        let finished = FinishGoalTool::new(|_| Vec::new())
            .execute(
                json!({"revision": current.revision, "summary": "Implemented and tested"}),
                &ctx,
            )
            .await;
        assert!(!finished.is_error, "{}", finished.content);
        assert!(finished.content.contains("[GOAL_COMPLETE]"));
        assert_eq!(
            goal.controller.snapshot().unwrap().phase,
            GoalPhase::Complete
        );
    }

    #[tokio::test]
    async fn planned_goal_waits_for_confirmation() {
        let (ctx, goal) = context(record(0));
        let result = SetGoalPlanTool
            .execute(
                json!({
                    "revision": 1,
                    "kind": "planned",
                    "acceptance": ["all behavior verified"],
                    "steps": ["change runtime", "change UI"]
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            goal.controller.snapshot().unwrap().phase,
            GoalPhase::AwaitingConfirmation
        );
    }

    #[tokio::test]
    async fn amendment_replanning_is_atomic() {
        let mut initial = record(1);
        initial.phase = GoalPhase::Active;
        initial
            .pending_amendments
            .push(mimir_types::PendingGoalAmendment {
                text: "Also support JSON".to_string(),
            });
        initial.plan = Some(GoalPlan {
            kind: PlanKind::Direct,
            steps: vec![DeliveryStep {
                text: "old step".to_string(),
                status: DeliveryStepStatus::InProgress,
            }],
        });
        initial.acceptance.push(GoalAcceptance {
            text: "old acceptance".to_string(),
            status: AcceptanceStatus::Pending,
            evidence: None,
        });
        let (ctx, goal) = context(initial);
        let result = SetGoalPlanTool
            .execute(
                json!({
                    "revision": 1,
                    "kind": "direct",
                    "acceptance": ["JSON is supported"],
                    "steps": ["implement JSON support"]
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        let current = goal.controller.snapshot().unwrap();
        assert!(current.pending_amendments.is_empty());
        assert_eq!(current.acceptance[0].text, "JSON is supported");
        assert_eq!(
            current.plan.unwrap().steps[0].text,
            "implement JSON support"
        );
    }

    #[tokio::test]
    async fn rejected_progress_is_atomic() {
        let mut initial = record(1);
        initial.phase = GoalPhase::Active;
        initial.plan = Some(GoalPlan {
            kind: PlanKind::Direct,
            steps: vec![DeliveryStep {
                text: "implement".to_string(),
                status: DeliveryStepStatus::Pending,
            }],
        });
        initial.acceptance.push(GoalAcceptance {
            text: "works".to_string(),
            status: AcceptanceStatus::Pending,
            evidence: None,
        });
        let (ctx, goal) = context(initial);

        let rejected = UpdateGoalTool
            .execute(
                json!({
                    "revision": 1,
                    "action": "progress",
                    "stepIndex": 0,
                    "stepStatus": "done",
                    "acceptanceUpdates": [{"index": 99, "status": "met", "evidence": "test passed"}]
                }),
                &ctx,
            )
            .await;

        assert!(rejected.is_error);
        let current = goal.controller.snapshot().unwrap();
        assert_eq!(current.revision, 1);
        assert_eq!(
            current.plan.unwrap().steps[0].status,
            DeliveryStepStatus::Pending
        );
        assert!(goal.controller.pending_changes().len() == 1);
    }

    #[tokio::test]
    async fn blockers_require_round_three_and_one_message() {
        let mut initial = record(2);
        initial.phase = GoalPhase::Active;
        let (ctx, goal) = context(initial);
        let early = UpdateGoalTool
            .execute(
                json!({"revision": 1, "action": "blocked", "message": "API unavailable after retries; need endpoint"}),
                &ctx,
            )
            .await;
        assert!(early.is_error);

        goal.controller
            .change(1, |record| {
                record.work_rounds_started = 3;
                Ok(())
            })
            .unwrap();
        let blocked = UpdateGoalTool
            .execute(
                json!({"revision": 2, "action": "blocked", "message": "API unavailable after retries; need endpoint"}),
                &ctx,
            )
            .await;
        assert!(!blocked.is_error, "{}", blocked.content);
        assert_eq!(
            goal.controller.snapshot().unwrap().blocker.as_deref(),
            Some("API unavailable after retries; need endpoint")
        );
    }

    #[tokio::test]
    async fn finish_rejects_incomplete_state_and_active_children() {
        let mut initial = record(1);
        initial.phase = GoalPhase::Active;
        initial.plan = Some(GoalPlan {
            kind: PlanKind::Direct,
            steps: vec![DeliveryStep {
                text: "implement".to_string(),
                status: DeliveryStepStatus::Pending,
            }],
        });
        initial.acceptance.push(GoalAcceptance {
            text: "works".to_string(),
            status: AcceptanceStatus::Pending,
            evidence: None,
        });
        let (ctx, goal) = context(initial);
        let incomplete = FinishGoalTool::new(|_| Vec::new())
            .execute(json!({"revision": 1, "summary": "done"}), &ctx)
            .await;
        assert!(incomplete.is_error);

        goal.controller
            .change(1, |record| {
                record.plan.as_mut().unwrap().steps[0].status = DeliveryStepStatus::Done;
                record.acceptance[0].status = AcceptanceStatus::Met;
                record.acceptance[0].evidence = Some("test passed".to_string());
                Ok(())
            })
            .unwrap();
        let children = FinishGoalTool::new(|_| vec!["agent-1".to_string()])
            .execute(json!({"revision": 2, "summary": "done"}), &ctx)
            .await;
        assert!(children.is_error);
    }
}
