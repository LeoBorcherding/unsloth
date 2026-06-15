//! `SubmitPlan` tool: structured implementation plan proposal.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolDisplayLabels, ToolPresentation, ToolResult,
    ToolResultSignal, ToolUseScope,
};
use async_trait::async_trait;
use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Model-facing `SubmitPlan` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitPlanInput {
    pub name: String,
    #[serde(rename = "proposal")]
    pub proposal: Vec<PlanTab>,
    #[serde(rename = "delivery_plan")]
    pub delivery_plan: Vec<PlanDeliveryStage>,
}

pub struct SubmitPlanTool;

#[async_trait]
impl Tool for SubmitPlanTool {
    fn name(&self) -> &str {
        crate::tool_names::SUBMIT_PLAN
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Plan
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Submitting plan")
                .success("Submitted plan")
                .error("Plan submit failed"),
        )
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        r"Submit a complete structured implementation plan for review.

Use this after enough read-only exploration to produce a useful plan. The submitted plan
replaces any previous plan proposal in this session. Prefer clear proposal sections such as
Requirements, Technical Design, and Testing when they fit the task, and include enough delivery
stages to make implementation reviewable."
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
                "name": {
                    "type": "string",
                    "description": "Short plan name used as the saved plan title."
                },
                "proposal": {
                    "type": "array",
                    "description": "User-facing plan sections. Prefer Requirements, Technical Design, and Testing when they fit the task; task-specific sections are allowed.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "title": { "type": "string" },
                            "body": { "type": "string" }
                        },
                        "required": ["title", "body"]
                    }
                },
                "delivery_plan": {
                    "type": "array",
                    "description": "Ordered implementation milestones. Use enough stages to make the plan reviewable.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "title": { "type": "string" },
                            "body": { "type": "string" }
                        },
                        "required": ["title", "body"]
                    }
                }
            },
            "required": ["name", "proposal", "delivery_plan"]
        })
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let plan = match serde_json::from_value::<SubmitPlanInput>(input) {
            Ok(input) => normalize_plan(input.into()),
            Err(error) => {
                return ToolResult::error(format!("Invalid SubmitPlan input: {error}"))
                    .with_metadata(error_details(&error.to_string()));
            }
        };

        if let Err(error) = validate_plan(&plan) {
            return ToolResult::error(error.clone()).with_metadata(error_details(&error));
        }
        let content = format!(
            "Plan submitted: {}\nTabs: {}\nDelivery stages: {}",
            plan.name,
            plan.tabs.len(),
            plan.delivery_steps.len(),
        );
        let details = plan_details(&plan);
        ToolResult::success(content)
            .with_metadata(details)
            .with_signal(ToolResultSignal::PlanSubmitted(plan))
    }
}

impl From<SubmitPlanInput> for PlanProposal {
    fn from(input: SubmitPlanInput) -> Self {
        Self {
            name: input.name,
            tabs: input.proposal,
            delivery_steps: input.delivery_plan,
        }
    }
}

fn normalize_plan(plan: PlanProposal) -> PlanProposal {
    plan.normalized()
}

fn validate_plan(plan: &PlanProposal) -> std::result::Result<(), String> {
    if !has_reviewable_text(&plan.name) {
        return Err("SubmitPlan requires a name with letters or numbers".to_string());
    }
    if plan.tabs.is_empty() {
        return Err("SubmitPlan requires at least one proposal tab".to_string());
    }
    if plan.delivery_steps.is_empty() {
        return Err("SubmitPlan requires at least one delivery_plan stage".to_string());
    }

    for tab in &plan.tabs {
        if !has_reviewable_text(&tab.title) || !has_reviewable_text(&tab.body) {
            return Err(
                "SubmitPlan proposal tabs require title and body text with letters or numbers"
                    .to_string(),
            );
        }
    }
    for stage in &plan.delivery_steps {
        if !has_reviewable_text(&stage.title) || !has_reviewable_text(&stage.body) {
            return Err(
                "SubmitPlan delivery_plan stages require title and body text with letters or numbers"
                    .to_string(),
            );
        }
    }

    Ok(())
}

fn has_reviewable_text(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}

fn plan_details(plan: &PlanProposal) -> Value {
    serde_json::json!({
        "tool": crate::tool_names::SUBMIT_PLAN,
        "plan": plan,
        "proposal_tabs": plan.tabs.len(),
        "delivery_stages": plan.delivery_steps.len(),
    })
}

fn error_details(error: &str) -> Value {
    serde_json::json!({
        "tool": crate::tool_names::SUBMIT_PLAN,
        "error": error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "submit-plan-test")
    }

    fn valid_plan_json(name: &str) -> Value {
        serde_json::json!({
            "name": name,
            "proposal": [
                {
                    "title": "Requirements",
                    "body": "Ship structured plan submission."
                },
                {
                    "title": "Technical Design",
                    "body": "Add `SubmitPlanTool` in crates/cersei-tools/src/submit_plan.rs and save it from App.handle_agent_event()."
                },
                {
                    "title": "Testing",
                    "body": "Cover tool metadata, restore, and Mimir save behavior."
                }
            ],
            "delivery_plan": [
                {
                    "title": "Tool contract",
                    "body": "Add typed plan structs, validation, and metadata."
                },
                {
                    "title": "Mimir integration",
                    "body": "Save the structured plan from ToolEnd details."
                }
            ]
        })
    }

    #[test]
    fn submit_plan_needs_no_user_permission() {
        let tool = SubmitPlanTool;

        assert_eq!(tool.permission_level(), PermissionLevel::None);
    }

    #[tokio::test]
    async fn submit_plan_outputs_structured_metadata() {
        let tool = SubmitPlanTool;
        let result = tool
            .execute(valid_plan_json("Structured plan"), &test_ctx())
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::SUBMIT_PLAN);
        assert_eq!(metadata["plan"]["name"], "Structured plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert!(metadata["plan"].get("proposal").is_none());
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Tool contract"
        );
        assert!(metadata["plan"].get("delivery_plan").is_none());
        assert_eq!(metadata["proposal_tabs"], 3);
        assert_eq!(metadata["delivery_stages"], 2);
    }

    #[tokio::test]
    async fn submit_plan_normalizes_numbered_and_checkbox_titles() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json(" Structured plan ");
        input["proposal"][0]["title"] = serde_json::json!("- [x] 1. Requirements");
        input["delivery_plan"][0]["title"] = serde_json::json!("(2) Tool contract");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(metadata["plan"]["name"], "Structured plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Tool contract"
        );
    }

    #[tokio::test]
    async fn submit_plan_rejects_unknown_input_fields() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Structured plan");
        input["tabs"] = serde_json::json!([]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("Invalid SubmitPlan input"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_punctuation_only_entries() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Structured plan");
        input["proposal"][0]["title"] = serde_json::json!("---");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("proposal tabs require title and body text")
        );
    }

    #[tokio::test]
    async fn submit_plan_accepts_open_todos_in_plan_mode() {
        let tool = SubmitPlanTool;
        let ctx = test_ctx();
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, true);
        ctx.tool_runtime.set_todos(
            &ctx.session_id,
            vec![crate::todo_write::TodoItem {
                content: "Draft plan".to_string(),
                status: crate::todo_write::TodoStatus::InProgress,
                active_form: "Drafting plan".to_string(),
            }],
        );

        let result = tool.execute(valid_plan_json("Structured plan"), &ctx).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_terminal_todos_in_plan_mode() {
        let tool = SubmitPlanTool;
        let ctx = test_ctx();
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, true);
        ctx.tool_runtime.set_todos(
            &ctx.session_id,
            vec![
                crate::todo_write::TodoItem {
                    content: "Inspect code".to_string(),
                    status: crate::todo_write::TodoStatus::Completed,
                    active_form: "Inspecting code".to_string(),
                },
                crate::todo_write::TodoItem {
                    content: "Drop obsolete branch".to_string(),
                    status: crate::todo_write::TodoStatus::Cancelled,
                    active_form: "Dropping obsolete branch".to_string(),
                },
            ],
        );

        let result = tool.execute(valid_plan_json("Structured plan"), &ctx).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_single_delivery_stage() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Compact plan");
        input["delivery_plan"] = serde_json::json!([
            {"title": "Everything", "body": "Do it all."}
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_task_specific_tabs() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Task-specific plan");
        input["proposal"] = serde_json::json!([
            {
                "title": "Approach",
                "body": "Use a small, direct implementation with a follow-up verification pass."
            }
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_high_level_design_without_code_references() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("High-level design");
        input["proposal"][1]["body"] =
            serde_json::json!("Use `types` and `helpers` to keep implementation tidy.");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_dotted_code_symbols() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Dotted symbol design");
        input["proposal"][1]["body"] =
            serde_json::json!("Wire App.handle_agent_event to SubmitPlanTool output.");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }
}
