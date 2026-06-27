//! `submit_plan` tool: structured implementation plan proposal.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolResultSignal, ToolUseScope,
};
use async_trait::async_trait;
use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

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
delivery_plan; never include a Delivery Plan or Delivery Steps tab. The plan name must be
kebab-case and the delivery_plan must contain two to seven executable stages. Stages must be meaningful
implementation milestones, not micro-tasks or a final generic testing chore. For codebase tasks,
cite concrete files, symbols, APIs, and test/verification strategy from the investigation. If
investigation proved requested functionality already exists, submit only the real remaining delta
(tests, docs, hardening, validation, or no code change), and do not include stages that add
already-existing files, constants, functions, routes, or dependencies."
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
                    "description": "User-facing proposal tabs. Do not include Delivery Plan or Delivery Steps here. For codebase tasks, Technical Design content should cite concrete files, symbols, APIs, and relevant tests discovered during investigation.",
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
                    "description": "Ordered implementation milestones. Must contain two to seven concrete executable stages. Stage descriptions should start with the concrete outcome, then bullets naming affected files/components and validation. Each stage must be a delta from verified current state; do not add files, constants, functions, routes, or dependencies already proved to exist. Avoid micro-stages such as add imports, create file, refactor code, fix formatting, or a standalone final test stage.",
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
        crate::explicit_contract(
            self,
            "Submit a complete structured implementation plan.",
            "Use submit_plan in Plan Mode after enough read-only investigation. Submit one complete replacement plan with proposal tabs and a separate delivery_plan of two to seven executable stages. The name must be kebab-case. For codebase tasks, include concrete files/symbols and a validation strategy. Stages should be real implementation milestones, not micro-tasks or a final generic testing chore; generic low-evidence plans are not ready. If investigation proved requested functionality already exists, the plan must cover only the remaining delta and must not add already-existing code.",
            &[
                r#"{"name":"contract-cleanup","proposal":[{"name":"Requirements","content":"Evidence-backed requirements and scope."},{"name":"Technical Design","content":"Update crates/cersei-agent/src/contract.rs and crates/cersei-tools/src/submit_plan.rs; preserve Plan Mode read-only policy."},{"name":"Testing","content":"Run focused contract/tool tests plus formatting."}],"delivery_plan":[{"name":"Patch plan contracts","description":"Plan contracts expose concrete evidence requirements.\n- Update the model-facing contract text.\n- Keep delivery_plan separate from proposal."},{"name":"Verify plan behavior","description":"Focused tests pass for contract rendering and submit_plan validation.\n- Run cargo test filters for contract and submit_plan.\n- Run cargo fmt and diff checks."}]}"#,
            ],
            "If validation fails, keep delivery_plan separate from proposal, use kebab-case name, include non-empty tab content, and provide two to seven concrete delivery stages with files/components and validation notes.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let plan = match plan_from_submit_input(input, ctx) {
            Ok(plan) => plan,
            Err(error) => {
                return ToolResult::error(error.clone()).with_metadata(error_details(&error));
            }
        };

        if let Err(error) = validate_plan(&plan) {
            return ToolResult::error(error.clone()).with_metadata(error_details(&error));
        }
        crate::status_update::clear_status(&ctx.tool_runtime, &ctx.session_id);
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

fn plan_from_submit_input(
    input: Value,
    ctx: &ToolContext,
) -> std::result::Result<PlanProposal, String> {
    if empty_submit_input(&input)
        && let Some(artifact) = ctx.tool_runtime.plan_file(&ctx.session_id)
    {
        let markdown = std::fs::read_to_string(artifact.path()).map_err(|error| {
            format!(
                "Could not read saved plan file '{}': {error}",
                artifact.path().display()
            )
        })?;
        let fallback_name = artifact
            .name()
            .map_or_else(|| plan_name_from_path(artifact.path()), ToString::to_string);
        return proposal_from_markdown(&markdown, &fallback_name)
            .ok_or_else(|| "Saved plan file is not complete enough to submit".to_string());
    }

    serde_json::from_value::<SubmitPlanInput>(input)
        .map(|input| normalize_plan(input.into()))
        .map_err(|error| format!("Invalid submit_plan input: {error}"))
}

fn empty_submit_input(input: &Value) -> bool {
    input.is_null() || input.as_object().is_some_and(serde_json::Map::is_empty)
}

/// Extracts a reviewable submitted plan from tool result metadata.
#[must_use]
pub fn proposal_from_details(details: &Value) -> Option<PlanProposal> {
    let plan = serde_json::from_value::<PlanProposal>(details.get("plan")?.clone())
        .ok()?
        .normalized();
    plan.is_reviewable().then_some(plan)
}

/// Extracts a reviewable submitted plan from a saved plan Markdown artifact.
#[must_use]
pub fn proposal_from_markdown(markdown: &str, fallback_name: &str) -> Option<PlanProposal> {
    let body = strip_frontmatter(markdown);
    let sections = parse_top_level_sections(body);
    if sections.is_empty() {
        return None;
    }

    let mut tabs = Vec::new();
    let mut delivery_steps = Vec::new();
    for section in sections {
        if is_delivery_plan_tab(&section.title) {
            delivery_steps = parse_delivery_stages(&section.body);
        } else {
            tabs.push(PlanTab {
                title: section.title,
                body: section.body,
            });
        }
    }

    let plan = PlanProposal {
        name: kebab_name_or_fallback(fallback_name),
        tabs,
        delivery_steps,
    }
    .normalized();
    plan.is_reviewable().then_some(plan)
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct MarkdownSection {
    title: String,
    body: String,
}

fn strip_frontmatter(markdown: &str) -> &str {
    let trimmed = markdown.trim_start_matches(['\u{feff}', '\n', '\r']);
    if !trimmed.starts_with("---") {
        return markdown;
    }
    let rest = &trimmed[3..];
    let Some(end) = rest.find("\n---") else {
        return markdown;
    };
    let after_marker = &rest[end + 4..];
    after_marker.trim_start_matches(['\n', '\r'])
}

fn parse_top_level_sections(markdown: &str) -> Vec<MarkdownSection> {
    let mut sections = Vec::new();
    let mut current_title: Option<String> = None;
    let mut current_body = Vec::new();

    for line in markdown.lines() {
        if let Some(title) = line.strip_prefix("# ").map(str::trim) {
            if let Some(previous_title) = current_title.replace(title.to_string()) {
                push_markdown_section(&mut sections, &previous_title, &current_body);
                current_body.clear();
            }
        } else if current_title.is_some() {
            current_body.push(line.to_string());
        }
    }

    if let Some(title) = current_title {
        push_markdown_section(&mut sections, &title, &current_body);
    }

    sections
}

fn push_markdown_section(sections: &mut Vec<MarkdownSection>, title: &str, body_lines: &[String]) {
    let title = title.trim();
    let body = body_lines.join("\n").trim().to_string();
    if has_reviewable_text(title) || has_reviewable_text(&body) {
        sections.push(MarkdownSection {
            title: title.to_string(),
            body,
        });
    }
}

fn parse_delivery_stages(body: &str) -> Vec<PlanDeliveryStage> {
    let mut stages = Vec::new();
    let mut current_title: Option<String> = None;
    let mut current_body = Vec::new();

    for line in body.lines() {
        if let Some(title) = delivery_stage_title(line) {
            if let Some(previous_title) = current_title.replace(title) {
                push_delivery_stage(&mut stages, previous_title, &current_body);
                current_body.clear();
            }
        } else if current_title.is_some() {
            current_body.push(line.to_string());
        }
    }

    if let Some(title) = current_title {
        push_delivery_stage(&mut stages, title, &current_body);
    }

    stages
}

fn delivery_stage_title(line: &str) -> Option<String> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }

    if let Some(heading) = line
        .strip_prefix("### ")
        .or_else(|| line.strip_prefix("## "))
    {
        let heading = heading.trim();
        if let Some((prefix, title)) = heading.split_once(':')
            && prefix.trim().to_ascii_lowercase().starts_with("stage")
        {
            let title = title.trim();
            return has_reviewable_text(title).then(|| title.to_string());
        }
        return has_reviewable_text(heading).then(|| heading.to_string());
    }

    ordered_list_title(line)
}

fn ordered_list_title(line: &str) -> Option<String> {
    let mut digit_end = 0usize;
    for (index, ch) in line.char_indices() {
        if ch.is_ascii_digit() {
            digit_end = index + ch.len_utf8();
            continue;
        }
        break;
    }
    if digit_end == 0 {
        return None;
    }
    let rest = line[digit_end..].trim_start();
    let rest = rest.strip_prefix('.').or_else(|| rest.strip_prefix(')'))?;
    let title = strip_delivery_status_marker(rest.trim());
    has_reviewable_text(title).then(|| title.to_string())
}

fn strip_delivery_status_marker(title: &str) -> &str {
    for marker in ["[ ]", "[*]", "[x]", "[!]"] {
        if let Some(rest) = title.strip_prefix(marker) {
            return rest.trim_start();
        }
    }
    title
}

fn push_delivery_stage(stages: &mut Vec<PlanDeliveryStage>, title: String, body_lines: &[String]) {
    let body = body_lines.join("\n").trim().to_string();
    stages.push(PlanDeliveryStage { title, body });
}

fn plan_name_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .map_or_else(|| "saved-plan".to_string(), kebab_name_or_fallback)
}

fn kebab_name_or_fallback(value: &str) -> String {
    let mut out = String::new();
    let mut previous_dash = false;
    for ch in value.trim().chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            previous_dash = false;
        } else if !previous_dash && !out.is_empty() {
            out.push('-');
            previous_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.chars().any(|ch| ch.is_ascii_lowercase()) {
        out
    } else {
        "saved-plan".to_string()
    }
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

    #[test]
    fn submit_plan_contract_discourages_micro_stages() {
        let tool = SubmitPlanTool;
        let schema = tool.input_schema();
        let contract = tool.contract();
        let description = tool.description().replace('\n', " ");

        assert!(description.contains("meaningful implementation milestones"));
        assert!(
            schema["properties"]["delivery_plan"]["description"]
                .as_str()
                .expect("delivery_plan description should be a string")
                .contains("Avoid micro-stages")
        );
        assert!(contract.usage.contains("real implementation milestones"));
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
    async fn empty_submit_plan_reads_existing_plan_artifact() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let plan_path = temp.path().join(".mimir/plans/plan-session-refine-plan.md");
        std::fs::create_dir_all(plan_path.parent().expect("plan path should have parent"))
            .expect("plan dir should be created");
        std::fs::write(
            &plan_path,
            r"---
sessionId: plan-session
---
# Requirements

Ship artifact-backed refinement.

# Technical Design

Edit `.mimir/plans/plan-session-refine-plan.md` and finalize from disk.

# Delivery Plan

1. Wire artifact state
The runtime exposes the saved plan path.

2. Verify finalization
The submit_plan tool reads the edited artifact.
",
        )
        .expect("plan artifact should be written");
        let tool = SubmitPlanTool;
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(
            &ctx.session_id,
            crate::PlanFileArtifact::new(plan_path, Some("refine-plan".into())),
        );

        let result = tool.execute(serde_json::json!({}), &ctx).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(metadata["plan"]["name"], "refine-plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Wire artifact state"
        );
        assert_eq!(metadata["delivery_stages"], 2);
    }

    #[tokio::test]
    async fn submit_plan_strips_delivery_status_markers_from_artifact_titles() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let plan_path = temp
            .path()
            .join(".mimir/plans/plan-session-accepted-plan.md");
        std::fs::create_dir_all(plan_path.parent().expect("plan path should have parent"))
            .expect("plan dir should be created");
        std::fs::write(
            &plan_path,
            r"---
sessionId: plan-session
---
# Requirements

Ship status-tracked implementation.

# Delivery Plan

1. [*] Wire artifact state
The runtime exposes the saved plan path.

2. [ ] Verify finalization
The submit_plan tool reads the edited artifact.
",
        )
        .expect("plan artifact should be written");
        let tool = SubmitPlanTool;
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(
            &ctx.session_id,
            crate::PlanFileArtifact::new(plan_path, Some("accepted-plan".into())),
        );

        let result = tool.execute(serde_json::json!({}), &ctx).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result
            .metadata
            .expect("submit plan should include metadata");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Wire artifact state"
        );
        assert_eq!(
            metadata["plan"]["delivery_steps"][1]["title"],
            "Verify finalization"
        );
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
    async fn submit_plan_clears_open_status_items_on_success() {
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
        assert!(crate::status_update::get_status(&ctx.tool_runtime, &ctx.session_id).is_none());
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
            {"name": "Patch and verify regression", "description": "Add the focused regression test and run the matching suite.\n- Update src/hono.test.ts with the async middleware finally scenario.\n- Run npx vitest run src/hono.test.ts and src/compose.test.ts."}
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
