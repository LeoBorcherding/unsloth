//! SubmitPlan tool: structured implementation plan proposal.

use super::*;
use cersei_types::Message;
use serde::{Deserialize, Serialize};

/// A submitted implementation plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmittedPlan {
    pub name: String,
    pub proposal: Vec<PlanTab>,
    pub delivery_plan: Vec<DeliveryStage>,
}

/// A top-level proposal tab in a submitted plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanTab {
    pub title: String,
    pub body: String,
}

/// A meaningful delivery stage for implementing a submitted plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryStage {
    pub title: String,
    pub body: String,
}

/// Rebuild the latest submitted plan from session messages.
#[must_use]
pub fn latest_plan_from_messages(messages: &[Message]) -> Option<SubmittedPlan> {
    let mut latest = None;

    for message in messages {
        let Some(tool_result) = message.as_tool_result() else {
            continue;
        };
        if tool_result.tool_name != crate::tool_names::SUBMIT_PLAN || tool_result.is_error {
            continue;
        }

        if let Some(plan) = plan_from_details(&tool_result.details) {
            latest = Some(plan);
        }
    }

    latest
}

/// Parse a submitted plan from tool-result details.
#[must_use]
pub fn plan_from_details(details: &Value) -> Option<SubmittedPlan> {
    serde_json::from_value(details.get("plan")?.clone()).ok()
}

pub struct SubmitPlanTool;

#[async_trait]
impl Tool for SubmitPlanTool {
    fn name(&self) -> &str {
        crate::tool_names::SUBMIT_PLAN
    }

    fn description(&self) -> &str {
        "Submit a complete structured implementation plan with proposal tabs and 2-5 delivery stages."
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

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let plan: SubmittedPlan = match serde_json::from_value(input) {
            Ok(plan) => normalize_plan(plan),
            Err(error) => {
                return ToolResult::error(format!("Invalid SubmitPlan input: {error}"))
                    .with_metadata(error_details(&error.to_string()));
            }
        };

        if let Err(error) = validate_plan(&plan) {
            return ToolResult::error(error.clone()).with_metadata(error_details(&error));
        }

        ToolResult::success(format!(
            "Plan submitted: {}\nTabs: {}\nDelivery stages: {}",
            plan.name,
            plan.proposal.len(),
            plan.delivery_plan.len(),
        ))
        .with_metadata(plan_details(&plan))
    }
}

fn normalize_plan(mut plan: SubmittedPlan) -> SubmittedPlan {
    plan.name = plan.name.trim().to_string();
    for tab in &mut plan.proposal {
        tab.title = tab.title.trim().to_string();
        tab.body = tab.body.trim().to_string();
    }
    for stage in &mut plan.delivery_plan {
        stage.title = stage.title.trim().to_string();
        stage.body = stage.body.trim().to_string();
    }
    plan
}

fn validate_plan(plan: &SubmittedPlan) -> std::result::Result<(), String> {
    if plan.name.is_empty() {
        return Err("SubmitPlan requires a non-empty name".to_string());
    }
    if plan.proposal.len() < 3 {
        return Err(
            "SubmitPlan requires Requirements, Technical Design, and Testing proposal tabs"
                .to_string(),
        );
    }
    if !(2..=5).contains(&plan.delivery_plan.len()) {
        return Err("SubmitPlan requires 2-5 delivery_plan stages".to_string());
    }

    for tab in &plan.proposal {
        if tab.title.is_empty() || tab.body.is_empty() {
            return Err("SubmitPlan proposal tabs require non-empty title and body".to_string());
        }
    }
    for stage in &plan.delivery_plan {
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

fn required_tab<'a>(plan: &'a SubmittedPlan, title: &str) -> Option<&'a PlanTab> {
    plan.proposal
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

fn plan_details(plan: &SubmittedPlan) -> Value {
    serde_json::json!({
        "tool": crate::tool_names::SUBMIT_PLAN,
        "plan": plan,
        "proposal_tabs": plan.proposal.len(),
        "delivery_stages": plan.delivery_plan.len(),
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
    use cersei_types::{ContentBlock, ToolResultContent};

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
        assert_eq!(metadata["proposal_tabs"], 3);
        assert_eq!(metadata["delivery_stages"], 2);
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

    #[test]
    fn latest_plan_from_messages_uses_tool_result_details() {
        let details =
            plan_details(&serde_json::from_value(valid_plan_json("Latest plan")).unwrap());
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "plan-1".to_string(),
                name: crate::tool_names::SUBMIT_PLAN.to_string(),
                arguments: valid_plan_json("Old input"),
                provider_data: Value::Null,
            }]),
            Message::tool_result_with_details(
                "plan-1",
                crate::tool_names::SUBMIT_PLAN,
                ToolResultContent::Text("Plan submitted".to_string()),
                false,
                details,
            ),
        ];

        let plan = latest_plan_from_messages(&messages).expect("plan should restore");

        assert_eq!(plan.name, "Latest plan");
        assert_eq!(plan.delivery_plan.len(), 2);
    }

    #[test]
    fn latest_plan_from_messages_requires_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "plan-1".to_string(),
                name: crate::tool_names::SUBMIT_PLAN.to_string(),
                arguments: valid_plan_json("Only input"),
                provider_data: Value::Null,
            }]),
            Message::tool_result("plan-1", crate::tool_names::SUBMIT_PLAN, "ok", false),
        ];

        assert!(latest_plan_from_messages(&messages).is_none());
    }
}
