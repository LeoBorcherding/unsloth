//! `SubmitPlan` tool: structured implementation plan proposal.

use crate::{PermissionLevel, Tool, ToolContext, ToolResult, ToolUseScope};
use async_trait::async_trait;
use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Model-facing `SubmitPlan` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        r"Submit a complete structured implementation plan for review.

Use this only after enough read-only exploration to produce a decision-complete plan. The submitted plan replaces any previous plan proposal in this session. If TodoWrite was used during plan mode, all planning todos must be terminal before submission: mark finished items completed and obsolete items cancelled first. The proposal must include Requirements, Technical Design, and Testing tabs, and 2-5 meaningful delivery stages."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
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
                    "description": "User-facing plan tabs. Must include Requirements, Technical Design, and Testing. Additional task-specific tabs are allowed.",
                    "minItems": 3,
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
                    "description": "Ordered implementation milestones. Use 2-5 meaningful stages, not micro-steps.",
                    "minItems": 2,
                    "maxItems": 5,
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

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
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
        if let Err(error) = validate_plan_mode_todos(ctx) {
            return ToolResult::error(error.clone()).with_metadata(error_details(&error));
        }

        ToolResult::success(format!(
            "Plan submitted: {}\nTabs: {}\nDelivery stages: {}",
            plan.name,
            plan.tabs.len(),
            plan.delivery_steps.len(),
        ))
        .with_metadata(plan_details(&plan))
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

fn normalize_plan(mut plan: PlanProposal) -> PlanProposal {
    plan.name = plan.name.trim().to_string();
    for tab in &mut plan.tabs {
        tab.title = tab.title.trim().to_string();
        tab.body = tab.body.trim().to_string();
    }
    for stage in &mut plan.delivery_steps {
        stage.title = stage.title.trim().to_string();
        stage.body = stage.body.trim().to_string();
    }
    plan
}

fn validate_plan(plan: &PlanProposal) -> std::result::Result<(), String> {
    if plan.name.is_empty() {
        return Err("SubmitPlan requires a non-empty name".to_string());
    }
    if plan.tabs.len() < 3 {
        return Err(
            "SubmitPlan requires Requirements, Technical Design, and Testing proposal tabs"
                .to_string(),
        );
    }
    if !(2..=5).contains(&plan.delivery_steps.len()) {
        return Err("SubmitPlan requires 2-5 delivery_plan stages".to_string());
    }

    for tab in &plan.tabs {
        if tab.title.is_empty() || tab.body.is_empty() {
            return Err("SubmitPlan proposal tabs require non-empty title and body".to_string());
        }
    }
    for stage in &plan.delivery_steps {
        if stage.title.is_empty() || stage.body.is_empty() {
            return Err(
                "SubmitPlan delivery_plan stages require non-empty title and body".to_string(),
            );
        }
    }

    let Some(_requirements) = required_tab(plan, "Requirements") else {
        return Err("SubmitPlan requires a Requirements proposal tab".to_string());
    };
    let Some(technical_design) = required_tab(plan, "Technical Design") else {
        return Err("SubmitPlan requires a Technical Design proposal tab".to_string());
    };
    let Some(_testing) = required_tab(plan, "Testing") else {
        return Err("SubmitPlan requires a Testing proposal tab".to_string());
    };
    if !has_concrete_reference(&technical_design.body) {
        return Err(
            "SubmitPlan Technical Design must reference concrete files, modules, APIs, or code symbols"
                .to_string(),
        );
    }

    Ok(())
}

fn validate_plan_mode_todos(ctx: &ToolContext) -> std::result::Result<(), String> {
    if !ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
        return Ok(());
    }

    let todos = ctx.tool_runtime.get_todos(&ctx.session_id);
    let unfinished = todos
        .iter()
        .filter(|todo| !todo.status.is_terminal())
        .map(|todo| todo.content.as_str())
        .collect::<Vec<_>>();
    if unfinished.is_empty() {
        return Ok(());
    }

    let preview = unfinished
        .iter()
        .take(3)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    let suffix = if unfinished.len() > 3 { ", ..." } else { "" };
    Err(format!(
        "SubmitPlan requires all TodoWrite items to be completed or cancelled before plan submission. Call TodoWrite first to close: {preview}{suffix}"
    ))
}

fn required_tab<'a>(plan: &'a PlanProposal, title: &str) -> Option<&'a PlanTab> {
    plan.tabs
        .iter()
        .find(|tab| tab.title.eq_ignore_ascii_case(title))
}

fn has_concrete_reference(body: &str) -> bool {
    body.split_whitespace()
        .map(trim_reference_token)
        .any(is_concrete_reference_token)
}

fn trim_reference_token(token: &str) -> &str {
    token.trim_matches(|ch: char| {
        matches!(
            ch,
            '`' | '\'' | '"' | ',' | ';' | ':' | '.' | '[' | ']' | '{' | '}'
        )
    })
}

fn is_concrete_reference_token(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }

    token.contains('/')
        || token.contains('\\')
        || token.contains("::")
        || token.contains("()")
        || has_file_extension(token)
        || has_dotted_symbol(token)
}

fn has_file_extension(token: &str) -> bool {
    const FILE_EXTENSIONS: &[&str] = &[
        ".c", ".cc", ".cpp", ".cs", ".go", ".h", ".hpp", ".java", ".js", ".jsx", ".json", ".kt",
        ".md", ".mdx", ".php", ".py", ".rb", ".rs", ".scala", ".sql", ".swift", ".toml", ".ts",
        ".tsx", ".yaml", ".yml",
    ];

    let token = token.to_ascii_lowercase();
    FILE_EXTENSIONS
        .iter()
        .any(|extension| token.ends_with(extension))
}

fn has_dotted_symbol(token: &str) -> bool {
    let mut parts = token.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    let mut count = 1usize;
    if !is_symbol_segment(first) {
        return false;
    }
    for part in parts {
        count = count.saturating_add(1);
        if !is_symbol_segment(part) {
            return false;
        }
    }

    count >= 2
}

fn is_symbol_segment(segment: &str) -> bool {
    segment.len() >= 2
        && segment
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        && segment
            .chars()
            .any(|ch| ch.is_ascii_alphabetic() || ch == '_')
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
    async fn submit_plan_rejects_open_todos_in_plan_mode() {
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

        assert!(result.is_error);
        assert!(result.content.contains("TodoWrite"));
        assert!(result.content.contains("completed or cancelled"));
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
    async fn submit_plan_rejects_weak_delivery_plan() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Weak plan");
        input["delivery_plan"] = serde_json::json!([
            {"title": "Everything", "body": "Do it all."}
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("2-5"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_missing_testing_tab() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Missing testing");
        input["proposal"] = serde_json::json!([
            {
                "title": "Requirements",
                "body": "Ship structured plans."
            },
            {
                "title": "Technical Design",
                "body": "Update crates/cersei-tools/src/submit_plan.rs."
            }
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("Testing"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_missing_requirements_tab() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Missing requirements");
        input["proposal"] = serde_json::json!([
            {
                "title": "Technical Design",
                "body": "Update crates/cersei-tools/src/submit_plan.rs."
            },
            {
                "title": "Testing",
                "body": "Cover validation."
            },
            {
                "title": "Risks",
                "body": "Keep the schema strict."
            }
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("Requirements"));
    }

    #[tokio::test]
    async fn submit_plan_rejects_generic_backtick_design_references() {
        let tool = SubmitPlanTool;
        let mut input = valid_plan_json("Generic design");
        input["proposal"][1]["body"] =
            serde_json::json!("Use `types` and `helpers` to keep implementation tidy.");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(result.is_error);
        assert!(result.content.contains("Technical Design"));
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

    #[test]
    fn concrete_reference_detection_is_specific() {
        assert!(has_concrete_reference("Update src/lib.rs."));
        assert!(has_concrete_reference(
            "Call runner::tools from the coordinator."
        ));
        assert!(has_concrete_reference(
            "Use submit_plan() for fallback parsing."
        ));
        assert!(has_concrete_reference("Wire App.handle_agent_event."));
        assert!(!has_concrete_reference("Use `helpers` and `types`."));
        assert!(!has_concrete_reference(
            "For example, keep the design concise."
        ));
    }
}
