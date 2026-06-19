//! `submit_plan` tool: structured implementation plan proposal.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolResultSignal, ToolUseScope,
};
use async_trait::async_trait;
use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Model-facing `submit_plan` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitPlanInput {
    pub name: String,
    #[serde(rename = "proposal")]
    pub proposal: Vec<SubmitPlanTab>,
    #[serde(rename = "delivery_plan")]
    pub delivery_plan: Vec<SubmitPlanStage>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitPlanTab {
    pub name: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SubmitPlanStage {
    pub name: String,
    pub description: String,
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
replaces any previous plan proposal in this session. The proposal tabs are separate from
delivery_plan; never include a Delivery Plan tab. The plan name must be kebab-case and the
delivery_plan must contain two to seven executable stages."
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
                    "description": "Short kebab-case plan identifier, e.g. add-user-auth."
                },
                "proposal": {
                    "type": "array",
                    "description": "User-facing proposal tabs. Do not include Delivery Plan or Delivery Steps here.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "name": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["name", "content"]
                    }
                },
                "delivery_plan": {
                    "type": "array",
                    "description": "Ordered implementation milestones. Must contain two to seven concrete executable stages.",
                    "minItems": 2,
                    "maxItems": 7,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "name": { "type": "string" },
                            "description": { "type": "string" }
                        },
                        "required": ["name", "description"]
                    }
                }
            },
            "required": ["name", "proposal", "delivery_plan"]
        })
    }

    fn contract(&self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: "Submit a complete structured implementation plan.".to_string(),
            usage: "Use submit_plan in Plan Mode after enough read-only investigation. Submit one complete replacement plan with proposal tabs and a separate delivery_plan of two to seven executable stages. The name must be kebab-case.".to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: self.use_scope(),
            examples: vec![
                r#"{"name":"contract-cleanup","proposal":[{"name":"Requirements","content":"Evidence-backed requirements."},{"name":"Technical Design","content":"Files and APIs to change."},{"name":"Testing","content":"Focused verification."}],"delivery_plan":[{"name":"Patch contracts","description":"Update model-facing contracts and tests."},{"name":"Verify","description":"Run focused tests and formatting."}]}"#.to_string(),
            ],
            recovery: "If validation fails, keep delivery_plan separate from proposal, use kebab-case name, include non-empty tab content, and provide two to seven delivery stages.".to_string(),
        }
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let plan = match serde_json::from_value::<SubmitPlanInput>(input) {
            Ok(input) => normalize_plan(input.into()),
            Err(error) => {
                return ToolResult::error(format!("Invalid submit_plan input: {error}"))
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
            tabs: input
                .proposal
                .into_iter()
                .map(|tab| PlanTab {
                    title: tab.name,
                    body: tab.content,
                })
                .collect(),
            delivery_steps: input
                .delivery_plan
                .into_iter()
                .map(|stage| PlanDeliveryStage {
                    title: stage.name,
                    body: stage.description,
                })
                .collect(),
        }
    }
}

fn normalize_plan(plan: PlanProposal) -> PlanProposal {
    plan.normalized()
}

fn validate_plan(plan: &PlanProposal) -> std::result::Result<(), String> {
    if !is_kebab_case_name(&plan.name) {
        return Err("submit_plan requires a kebab-case name".to_string());
    }
    if plan.tabs.is_empty() {
        return Err("submit_plan requires at least one proposal tab".to_string());
    }
    if !(2..=7).contains(&plan.delivery_steps.len()) {
        return Err("submit_plan requires between two and seven delivery_plan stages".to_string());
    }

    for tab in &plan.tabs {
        if is_delivery_plan_tab(&tab.title) {
            return Err(
                "submit_plan proposal must not include a Delivery Plan or Delivery Steps tab"
                    .to_string(),
            );
        }
        if !has_reviewable_text(&tab.title) || !has_reviewable_text(&tab.body) {
            return Err("submit_plan proposal tabs require name and content text".to_string());
        }
    }
    for stage in &plan.delivery_steps {
        if !has_reviewable_text(&stage.title) || !has_reviewable_text(&stage.body) {
            return Err(
                "submit_plan delivery_plan stages require name and description text".to_string(),
            );
        }
    }

    Ok(())
}

fn has_reviewable_text(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}

fn is_kebab_case_name(value: &str) -> bool {
    let value = value.trim();
    !value.is_empty()
        && value
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
        && value.chars().any(|ch| ch.is_ascii_lowercase())
        && !value.starts_with('-')
        && !value.ends_with('-')
        && !value.contains("--")
}

fn is_delivery_plan_tab(title: &str) -> bool {
    let normalized = title.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    matches!(
        normalized.as_str(),
        "delivery plan" | "delivery steps" | "implementation plan"
    )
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
                    "name": "Requirements",
                    "content": "Ship structured plan submission."
                },
                {
                    "name": "Technical Design",
                    "content": "Add `SubmitPlanTool` in crates/cersei-tools/src/submit_plan.rs and save it from App.handle_agent_event()."
                },
                {
                    "name": "Testing",
                    "content": "Cover tool metadata, restore, and Mimir save behavior."
                }
            ],
            "delivery_plan": [
                {
                    "name": "Tool contract",
                    "description": "Add typed plan structs, validation, and metadata."
                },
                {
                    "name": "Mimir integration",
                    "description": "Save the structured plan from ToolEnd details."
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
            .execute(valid_plan_json("structured-plan"), &test_ctx())
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::SUBMIT_PLAN);
        assert_eq!(metadata["plan"]["name"], "structured-plan");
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
        let mut input = valid_plan_json("structured-plan");
        input["proposal"][0]["name"] = serde_json::json!("- [x] 1. Requirements");
        input["delivery_plan"][0]["name"] = serde_json::json!("(2) Tool contract");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(metadata["plan"]["name"], "structured-plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Tool contract"
        );
    }

    #[tokio::test]
    async fn submit_plan_rejects_unknown_input_fields() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("structured-plan");
        input["tabs"] = serde_json::json!([]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("Invalid submit_plan input"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_punctuation_only_entries() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("structured-plan");
        input["proposal"][0]["name"] = serde_json::json!("---");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("proposal tabs require name and content text")
        );
    }

    #[tokio::test]
    async fn submit_plan_accepts_open_status_items_in_plan_mode() {
        let tool = SubmitPlanTool;
        let ctx = test_ctx();
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, true);
        ctx.tool_runtime.set_status_update(
            &ctx.session_id,
            crate::status_update::StatusSnapshot {
                items: vec![crate::status_update::StatusItem {
                    step: "Draft plan".to_string(),
                    status: crate::status_update::StatusItemStatus::InProgress,
                }],
                ..Default::default()
            },
        );

        let result = tool.execute(valid_plan_json("structured-plan"), &ctx).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_terminal_status_items_in_plan_mode() {
        let tool = SubmitPlanTool;
        let ctx = test_ctx();
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, true);
        ctx.tool_runtime.set_status_update(
            &ctx.session_id,
            crate::status_update::StatusSnapshot {
                items: vec![
                    crate::status_update::StatusItem {
                        step: "Inspect code".to_string(),
                        status: crate::status_update::StatusItemStatus::Completed,
                    },
                    crate::status_update::StatusItem {
                        step: "Drop obsolete branch".to_string(),
                        status: crate::status_update::StatusItemStatus::Cancelled,
                    },
                ],
                ..Default::default()
            },
        );

        let result = tool.execute(valid_plan_json("structured-plan"), &ctx).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_single_delivery_stage() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("compact-plan");
        input["delivery_plan"] = serde_json::json!([
            {"name": "Everything", "description": "Do it all."}
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("between two and seven delivery_plan stages")
        );
    }

    #[tokio::test]
    async fn submit_plan_accepts_task_specific_tabs() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("task-specific-plan");
        input["proposal"] = serde_json::json!([
            {
                "name": "Approach",
                "content": "Use a small, direct implementation with a follow-up verification pass."
            }
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_high_level_design_without_code_references() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("high-level-design");
        input["proposal"][1]["content"] =
            serde_json::json!("Use `types` and `helpers` to keep implementation tidy.");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn submit_plan_accepts_dotted_code_symbols() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("dotted-symbol-design");
        input["proposal"][1]["content"] =
            serde_json::json!("Wire App.handle_agent_event to SubmitPlanTool output.");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
    }
}
