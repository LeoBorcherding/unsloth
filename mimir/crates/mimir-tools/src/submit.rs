//! `submit` tool: structured implementation plan proposal.

use std::path::Path;

use async_trait::async_trait;
use mimir_types::{PlanDeliveryStage, PlanProposal, PlanTab};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolPresentation, ToolResult, ToolUseScope,
};

/// Model-facing `submit` input.
#[derive(Deserialize)]
struct SubmitInput {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, rename = "proposal")]
    pub proposal: Vec<SubmitTab>,
    #[serde(default, rename = "delivery_plan")]
    pub delivery_plan: Vec<SubmitStage>,
}

#[derive(Deserialize)]
struct SubmitTab {
    pub name: String,
    pub content: String,
}

#[derive(Deserialize)]
struct SubmitStage {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

pub struct SubmitTool;

#[async_trait]
impl Tool for SubmitTool {
    fn name(&self) -> &str {
        crate::tool_names::SUBMIT
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::subject(
            crate::ToolDisplayKind::Plan,
            "Submit plan",
            input,
            "name",
        )
        .with_running_title("Submitting plan")
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::PlanOnly
    }

    fn input_schema(&self) -> Value {
        structured_submit_schema()
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Submit a complete structured implementation plan.",
            "Capability: finalizes one complete Plan Mode implementation plan after read-only investigation. Input contains proposal tabs and delivery stages, preferably in a separate delivery_plan; the optional name is normalized to kebab-case. For codebase tasks, include concrete files/symbols. Each stage should be a coherent implementation milestone with an observable completion condition and verification using real project tooling; include testing within that stage. Avoid micro-tasks and generic final testing stages; generic low-evidence plans are not ready. If investigation proved requested functionality already exists, the plan must cover only the remaining delta and must not add already-existing code.",
            &[
                r#"{"name":"contract-cleanup","proposal":[{"name":"Requirements","content":"Clarify plan submission guidance while preserving Plan Mode behavior."},{"name":"Technical Design","content":"Update crates/mimir-agent/src/plan_worker.rs and crates/mimir-tools/src/submit.rs using their existing prompt blocks and schema."}],"delivery_plan":[{"name":"Clarify plan contracts","description":"Update the planning guidance and submit example together. Done when each stage states an outcome and its verification, and the example passes existing plan validation. Verify with cargo test -p mimir-agent plan_worker and cargo test -p mimir-tools submit; both pass."}]}"#,
            ],
            "If validation fails, include non-empty proposal tab content and provide concrete delivery stages with files/components, completion conditions, and feasible verification. Prefer a separate delivery_plan and a kebab-case name.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let updated_artifact = empty_submit_input(&input)
            .then(|| ctx.tool_runtime.plan_file())
            .flatten();
        let plan = match plan_from_submit_input(input, ctx) {
            Ok(plan) => plan,
            Err(error) => {
                return ToolResult::error(error.clone()).with_metadata(error_details(&error));
            }
        };

        if let Err(error) = validate_plan(&plan) {
            return ToolResult::error(error.clone()).with_metadata(error_details(&error));
        }
        crate::status_update::clear_status(&ctx.tool_runtime);
        let content = format!(
            "Plan submitted: {}\nTabs: {}\nDelivery stages: {}",
            plan.name,
            plan.tabs.len(),
            plan.delivery_steps.len(),
        );
        let mut details = plan_details(&plan);
        if let Some(artifact) = updated_artifact {
            details["updated_artifact_path"] = serde_json::json!(artifact.path());
        }
        ToolResult::success(content).with_metadata(details)
    }
}

/// Returns the normal structured `submit` schema.
#[must_use]
pub fn structured_submit_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Optional short identifier for the plan. Non-kebab names are normalized."
            },
            "proposal": {
                "type": "array",
                "description": "PlanProposal: list of tabs, each with a short name and Markdown content. Prefer putting delivery stages in 'delivery_plan'; common misplaced Delivery Plan tabs are repaired.",
                "items": {
                    "type": "object",
                    "description": "A single proposal tab",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Short tab name, e.g. 'Requirements', 'Technical Design'"
                        },
                        "content": {
                            "type": "string",
                            "description": "Markdown content of this proposal tab"
                        }
                    },
                    "required": ["name", "content"]
                }
            },
            "delivery_plan": {
                "type": "array",
                "description": "Optional ordered list of concrete stages. If omitted or empty, delivery steps may be derived from proposal content.",
                "items": {
                    "type": "object",
                    "description": "A single delivery plan stage",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Optional stage title, e.g. 'Implement search filtering logic'"
                        },
                        "description": {
                            "type": "string",
                            "description": "Describe the outcome, affected components, completion condition, and verification. If name is missing, the first reviewable line may become the stage title."
                        }
                    }
                }
            }
        },
        "required": ["proposal"]
    })
}

/// Returns the existing-plan `submit` schema.
#[must_use]
pub fn existing_plan_submit_schema() -> Value {
    let mut schema = structured_submit_schema();
    schema["required"] = serde_json::json!([]);
    schema["additionalProperties"] = serde_json::json!(false);
    schema
}

/// Returns a `submit` contract that finalizes the active plan artifact.
#[must_use]
pub fn existing_plan_contract(mut contract: ToolContract) -> ToolContract {
    contract.summary = "Submit a new plan or resubmit the referenced saved plan.".to_string();
    contract.usage = "For related refinement, use submit without plan content ({}; if the provider requires fields, use an empty name and empty arrays) after editing the referenced saved plan artifact or verifying it satisfies the feedback. The runtime reads that exact file. For a new planning task, submit a complete structured name, proposal, and delivery_plan; this creates a new artifact and leaves the referenced file unchanged. A new title alone does not make a refinement a new task.".to_string();
    contract.schema = existing_plan_submit_schema();
    contract.examples.clear();
    contract.recovery =
        "If the referenced plan needs changes, read it with include_anchors=true and edit it first, then submit without plan content ({} or empty fields as described above)."
            .to_string();
    contract
}

fn plan_from_structured_submit(input: Value) -> std::result::Result<PlanProposal, String> {
    let input = serde_json::from_value::<SubmitInput>(input)
        .map_err(|error| format!("Invalid submit input: {error}"))?;
    let mut plan = PlanProposal {
        name: submit_plan_name(input.name),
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
            .filter_map(delivery_stage_from_submit)
            .collect(),
    };
    repair_delivery_steps(&mut plan);
    Ok(plan.normalized())
}

fn submit_plan_name(name: Option<String>) -> String {
    name.as_deref().map_or_else(
        || "submitted-plan".to_string(),
        |name| kebab_name_or_default(name, "submitted-plan"),
    )
}

fn delivery_stage_from_submit(stage: SubmitStage) -> Option<PlanDeliveryStage> {
    let body = stage.description.filter(|body| has_reviewable_text(body));
    let title = stage
        .name
        .filter(|name| has_reviewable_text(name))
        .or_else(|| body.as_deref().and_then(first_line_title))?;
    Some(PlanDeliveryStage {
        body: body.unwrap_or_else(|| title.clone()),
        title,
    })
}

fn plan_from_submit_input(
    input: Value,
    ctx: &ToolContext,
) -> std::result::Result<PlanProposal, String> {
    if empty_submit_input(&input) {
        let artifact = ctx
            .tool_runtime
            .plan_file()
            .ok_or_else(|| "No proposal provided and no existing plan found".to_string())?;
        return plan_from_existing_artifact(&artifact);
    }

    plan_from_structured_submit(input)
}

fn plan_from_existing_artifact(
    artifact: &crate::PlanFileArtifact,
) -> std::result::Result<PlanProposal, String> {
    let markdown = std::fs::read_to_string(artifact.path()).map_err(|error| {
        format!(
            "Could not read saved plan file '{}': {error}",
            artifact.path().display()
        )
    })?;
    let fallback_name = artifact
        .name()
        .map_or_else(|| plan_name_from_path(artifact.path()), ToString::to_string);
    proposal_from_markdown(&markdown, &fallback_name)
        .ok_or_else(|| {
            "Saved plan must contain non-empty proposal sections and at least one non-empty delivery stage"
                .to_string()
        })
}

fn empty_submit_input(input: &Value) -> bool {
    input.is_null()
        || input.as_object().is_some_and(|fields| {
            fields.iter().all(|(name, value)| match name.as_str() {
                "name" => {
                    value.is_null() || value.as_str().is_some_and(|name| name.trim().is_empty())
                }
                "proposal" | "delivery_plan" => {
                    value.is_null() || value.as_array().is_some_and(Vec::is_empty)
                }
                _ => false,
            })
        })
}

fn repair_delivery_steps(plan: &mut PlanProposal) {
    let mut retained_tabs = Vec::with_capacity(plan.tabs.len());
    let mut delivery_tabs = Vec::new();
    for tab in plan.tabs.drain(..) {
        if is_delivery_plan_tab(&tab.title) {
            delivery_tabs.push(tab);
        } else {
            retained_tabs.push(tab);
        }
    }

    if plan.delivery_steps.is_empty() {
        for tab in &delivery_tabs {
            plan.delivery_steps
                .extend(delivery_steps_from_section(&tab.title, &tab.body));
        }
    }

    if !delivery_tabs.is_empty() && !retained_tabs.is_empty() {
        plan.tabs = retained_tabs;
    } else {
        retained_tabs.extend(delivery_tabs);
        plan.tabs = retained_tabs;
    }

    if plan.delivery_steps.is_empty()
        && let Some(section) = last_heading_section_from_tabs(&plan.tabs)
    {
        plan.delivery_steps = delivery_steps_from_section(&section.title, &section.body);
    }

    if plan.delivery_steps.is_empty()
        && let Some(tab) = plan
            .tabs
            .iter()
            .rev()
            .find(|tab| has_reviewable_text(&tab.body))
    {
        plan.delivery_steps.push(PlanDeliveryStage {
            title: tab.title.clone(),
            body: tab.body.clone(),
        });
    }
}

fn delivery_steps_from_section(title: &str, body: &str) -> Vec<PlanDeliveryStage> {
    let parsed = parse_delivery_stages(body);
    if !parsed.is_empty() {
        return parsed;
    }
    if !has_reviewable_text(body) {
        return Vec::new();
    }
    vec![PlanDeliveryStage {
        title: if is_delivery_plan_tab(title) {
            "Delivery".to_string()
        } else {
            title.trim().to_string()
        },
        body: body.trim().to_string(),
    }]
}

fn last_heading_section_from_tabs(tabs: &[PlanTab]) -> Option<MarkdownSection> {
    tabs.iter().rev().find_map(|tab| {
        let mut sections = parse_heading_sections(&tab.body, true);
        sections.pop()
    })
}

fn markdown_heading_title(line: &str) -> Option<String> {
    let line = line.trim_start();
    let marker_count = line.chars().take_while(|ch| *ch == '#').count();
    if !(1..=6).contains(&marker_count) {
        return None;
    }
    let rest = line.get(marker_count..)?.trim_start();
    has_reviewable_text(rest).then(|| rest.to_string())
}

fn first_line_title(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| has_reviewable_text(line))
        .map(|line| line.trim_matches(['-', '*', '+', ':', '.']).trim())
        .filter(|line| has_reviewable_text(line))
        .map(ToString::to_string)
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

    // The final delivery-named section is the dedicated stage section. Earlier
    // sections with those names are ordinary tabs, including a sole proposal tab.
    let delivery_index = sections
        .iter()
        .rposition(|section| is_delivery_plan_tab(&section.title));
    let mut tabs = Vec::new();
    let mut delivery_steps = Vec::new();
    for (index, section) in sections.into_iter().enumerate() {
        if Some(index) == delivery_index {
            delivery_steps = parse_delivery_stages(&section.body);
        } else {
            tabs.push(PlanTab {
                title: section.title,
                body: section.body,
            });
        }
    }

    let mut plan = PlanProposal {
        name: kebab_name_or_fallback(fallback_name),
        tabs,
        delivery_steps,
    };
    if plan.delivery_steps.is_empty() {
        repair_delivery_steps(&mut plan);
    }
    let plan = plan.normalized();
    plan.is_reviewable().then_some(plan)
}

fn validate_plan(plan: &PlanProposal) -> std::result::Result<(), String> {
    if plan.tabs.is_empty() {
        return Err("submit requires at least one proposal tab".to_string());
    }
    if plan.delivery_steps.is_empty() {
        return Err("submit requires at least one delivery_plan stage".to_string());
    }

    for tab in &plan.tabs {
        if !has_reviewable_text(&tab.title) || !has_reviewable_text(&tab.body) {
            return Err("submit proposal tabs require name and content text".to_string());
        }
    }
    for stage in &plan.delivery_steps {
        if !has_reviewable_text(&stage.title) || !has_reviewable_text(&stage.body) {
            return Err(
                "submit delivery_plan stages require name and description text".to_string(),
            );
        }
    }

    Ok(())
}

fn has_reviewable_text(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}

fn is_delivery_plan_tab(title: &str) -> bool {
    let normalized = title.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    matches!(normalized.as_str(), "delivery plan" | "delivery steps")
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
    parse_heading_sections(markdown, false)
}

fn parse_heading_sections(markdown: &str, all_heading_levels: bool) -> Vec<MarkdownSection> {
    let mut sections = Vec::new();
    let mut current_title: Option<String> = None;
    let mut current_body = Vec::new();

    for (line, outside_fence) in markdown_lines(markdown) {
        let heading = if !outside_fence || line.starts_with(char::is_whitespace) {
            None
        } else if all_heading_levels {
            markdown_heading_title(line)
        } else {
            line.strip_prefix("# ")
                .map(|title| title.trim().to_string())
        };
        if let Some(title) = heading {
            if let Some(previous_title) = current_title.replace(title) {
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

// Fenced examples are opaque to both section and stage recognition. Indentation
// is handled by the caller, so list-indented canonical fences work here too.
fn markdown_lines(markdown: &str) -> impl Iterator<Item = (&str, bool)> {
    let mut fence: Option<(char, usize)> = None;
    markdown.lines().map(move |line| {
        let text = line.trim_start();
        let marker = text.chars().next().unwrap_or_default();
        let count = text.chars().take_while(|ch| *ch == marker).count();
        let was_fenced = fence.is_some();
        if let Some((open, length)) = fence {
            if marker == open && count >= length && text[count..].trim().is_empty() {
                fence = None;
            }
        } else if matches!(marker, '`' | '~') && count >= 3 {
            fence = Some((marker, count));
        }
        (line, !was_fenced && fence.is_none())
    })
}

fn parse_delivery_stages(body: &str) -> Vec<PlanDeliveryStage> {
    let lines = markdown_lines(body).collect::<Vec<_>>();
    let numbered_indent = lines
        .iter()
        .filter(|(_, outside)| *outside)
        .filter_map(|(line, _)| {
            ordered_list_title(line.trim_start()).map(|_| line.len() - line.trim_start().len())
        })
        .min();
    let headings = numbered_indent.is_none()
        && lines.iter().any(|(line, outside)| {
            *outside
                && !line.starts_with(char::is_whitespace)
                && markdown_heading_title(line).is_some()
        });
    let list_indent = numbered_indent.or_else(|| {
        lines
            .iter()
            .filter(|(_, outside)| *outside)
            .filter_map(|(line, _)| {
                unordered_list_title(line.trim_start())
                    .map(|_| line.len() - line.trim_start().len())
            })
            .min()
    });
    let mut stages = Vec::new();
    let mut current_title = None;
    let mut current_body = Vec::new();
    let mut body_indent = 0;

    for (line, outside_fence) in lines {
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        let title = if !outside_fence {
            None
        } else if numbered_indent == Some(indent) {
            ordered_list_title(trimmed)
        } else if headings && indent == 0 {
            markdown_heading_title(line).map(|title| (title, 0))
        } else if numbered_indent.is_none() && !headings && list_indent == Some(indent) {
            unordered_list_title(trimmed).map(|title| (title, 2))
        } else {
            None
        };
        if let Some((title, marker_width)) = title {
            if let Some(previous_title) = current_title.replace(title) {
                push_delivery_stage(&mut stages, previous_title, &current_body);
                current_body.clear();
            }
            body_indent = indent + marker_width;
        } else if current_title.is_some() {
            // Remove only the list item's own indentation, not nested content.
            let content = if line
                .as_bytes()
                .iter()
                .take(body_indent)
                .all(|byte| *byte == b' ')
                && line.len() >= body_indent
            {
                &line[body_indent..]
            } else {
                line
            };
            current_body.push(content.to_string());
        }
    }
    if let Some(title) = current_title {
        push_delivery_stage(&mut stages, title, &current_body);
    }
    stages
}

fn ordered_list_title(line: &str) -> Option<(String, usize)> {
    let digit_end = line.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return None;
    }
    let rest = line[digit_end..].trim_start();
    let rest = rest
        .strip_prefix('.')
        .or_else(|| rest.strip_prefix(')'))?
        .trim_start();
    let marker_width = line.len() - rest.len();
    let title = strip_delivery_status_marker(rest.trim());
    has_reviewable_text(title).then(|| (title.to_string(), marker_width))
}

fn unordered_list_title(line: &str) -> Option<String> {
    let rest = line
        .strip_prefix("- ")
        .or_else(|| line.strip_prefix("* "))
        .or_else(|| line.strip_prefix("+ "))?;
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
    kebab_name_or_default(value, "saved-plan")
}

fn kebab_name_or_default(value: &str, fallback: &str) -> String {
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
        fallback.to_string()
    }
}

fn plan_details(plan: &PlanProposal) -> Value {
    serde_json::json!({
        "tool": crate::tool_names::SUBMIT,
        "plan": plan,
        "proposal_tabs": plan.tabs.len(),
        "delivery_stages": plan.delivery_steps.len(),
    })
}

fn error_details(error: &str) -> Value {
    serde_json::json!({
        "tool": crate::tool_names::SUBMIT,
        "error": error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "submit-test")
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
                    "content": "Add `SubmitTool` in crates/mimir-tools/src/submit.rs and save it from App.handle_agent_event()."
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
    fn submit_needs_no_user_permission() {
        let tool = SubmitTool;

        assert_eq!(tool.permission_level(), PermissionLevel::None);
        assert_eq!(tool.use_scope(), ToolUseScope::PlanOnly);
        assert_eq!(
            tool.presentation(&Value::Null).display_kind,
            crate::ToolDisplayKind::Plan
        );
    }

    #[test]
    fn existing_plan_contract_allows_new_and_refinement_submissions() {
        let tool = SubmitTool;
        let contract = existing_plan_contract(tool.contract());

        assert_eq!(contract.name, crate::tool_names::SUBMIT);
        assert_eq!(contract.schema, existing_plan_submit_schema());
        assert!(contract.examples.is_empty());
        assert!(contract.usage.contains("without plan content"));
        assert!(contract.usage.contains("creates a new artifact"));
        assert!(contract.recovery.contains("include_anchors=true"));
        assert!(contract.recovery.contains("empty fields"));
        assert!(!contract.recovery.contains("without adding any fields"));

        let description = contract.to_definition().description;
        assert!(description.starts_with("Description:\n"));
        assert!(description.contains("\n\nUsage:\n"));
        assert!(!description.contains("\n\nExamples:\n"));
        assert!(description.contains("\n\nRecovery:\n"));
    }

    #[test]
    fn structured_submit_schema_allows_runtime_repairs() {
        let schema = structured_submit_schema();
        let validator = jsonschema::validator_for(&schema).unwrap();
        for example in SubmitTool.contract().examples {
            let input: Value = serde_json::from_str(&example).unwrap();
            assert!(validator.is_valid(&input));
            let plan = plan_from_submit_input(input, &test_ctx()).unwrap();
            validate_plan(&plan).unwrap();
        }

        assert_eq!(schema["required"], serde_json::json!(["proposal"]));
        assert!(schema.get("additionalProperties").is_none());
        assert!(
            schema["properties"]["proposal"]["items"]
                .get("additionalProperties")
                .is_none()
        );
        assert!(
            schema["properties"]["delivery_plan"]["items"]
                .get("required")
                .is_none()
        );
        assert!(
            schema["properties"]["delivery_plan"]["items"]
                .get("additionalProperties")
                .is_none()
        );
    }

    #[test]
    fn delivery_stage_repair_does_not_accept_malformed_field_types() {
        let schema = structured_submit_schema();
        let description = schema["properties"]["delivery_plan"]["description"]
            .as_str()
            .expect("delivery plan description");
        assert!(description.contains("omitted or empty"));
        assert!(!description.contains("malformed"));

        let mut input = valid_plan_json("invalid-stages");
        input["delivery_plan"] = serde_json::json!([{"name": 42}]);
        assert!(!jsonschema::validator_for(&schema).unwrap().is_valid(&input));
        assert!(plan_from_submit_input(input, &test_ctx()).is_err());
    }

    #[tokio::test]
    async fn submit_outputs_structured_metadata() {
        let tool = SubmitTool;
        let result = tool
            .execute(valid_plan_json("structured-plan"), &test_ctx())
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Plan submitted"));
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::SUBMIT);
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
    async fn empty_submit_reads_existing_plan_artifact() {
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
The submit tool reads the edited artifact.
",
        )
        .expect("plan artifact should be written");
        let tool = SubmitTool;
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(crate::PlanFileArtifact::new(
            plan_path,
            Some("refine-plan".into()),
        ));

        let result = tool.execute(serde_json::json!({}), &ctx).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["plan"]["name"], "refine-plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Wire artifact state"
        );
        assert_eq!(metadata["delivery_stages"], 2);
        for padded in [
            serde_json::json!({"name":"", "proposal":[], "delivery_plan":[]}),
            serde_json::json!({"name":null, "proposal":null, "delivery_plan":null}),
        ] {
            let padded_result = tool.execute(padded, &ctx).await;
            assert!(!padded_result.is_error, "{}", padded_result.content);
            assert_eq!(padded_result.metadata.unwrap(), metadata);
        }
    }

    #[tokio::test]
    async fn empty_submit_reports_invalid_body_and_recovers_the_same_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("plan.md");
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(crate::PlanFileArtifact::new(
            path.clone(),
            Some("Exact Display Name".into()),
        ));
        std::fs::write(&path, "---\nsessionId: plan-session\n---\ninvalid body").unwrap();
        let invalid = SubmitTool.execute(serde_json::json!({}), &ctx).await;
        assert!(invalid.is_error);
        assert!(invalid.content.contains("non-empty proposal sections"));
        assert_eq!(ctx.tool_runtime.plan_file().unwrap().path(), path);
        std::fs::write(
            &path,
            "# Requirements\nKeep edits.\n# Delivery Plan\n1. Verify\n   Run tests.",
        )
        .unwrap();
        let valid = SubmitTool.execute(serde_json::json!({}), &ctx).await;
        assert!(!valid.is_error, "{}", valid.content);
        assert_eq!(
            valid.metadata.unwrap()["updated_artifact_path"],
            serde_json::json!(path)
        );
    }

    #[tokio::test]
    async fn structured_submit_with_existing_artifact_creates_a_new_proposal() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let plan_path = temp.path().join(".mimir/plans/plan-session-refine-plan.md");
        std::fs::create_dir_all(plan_path.parent().expect("plan path should have parent"))
            .expect("plan dir should be created");
        std::fs::write(
            &plan_path,
            "# Requirements\nKeep artifact edits authoritative.\n# Delivery Plan\n1. Preserve file\nRead from disk.",
        )
        .expect("plan artifact should be written");
        let tool = SubmitTool;
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(crate::PlanFileArtifact::new(
            plan_path,
            Some("refine-plan".into()),
        ));

        let original = std::fs::read(ctx.tool_runtime.plan_file().unwrap().path()).unwrap();
        let result = tool.execute(valid_plan_json("new-task"), &ctx).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.unwrap();
        assert_eq!(metadata["plan"]["name"], "new-task");
        assert!(metadata.get("updated_artifact_path").is_none());
        assert_eq!(
            std::fs::read(ctx.tool_runtime.plan_file().unwrap().path()).unwrap(),
            original
        );
    }

    #[tokio::test]
    async fn submit_strips_delivery_status_markers_from_artifact_titles() {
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
The submit tool reads the edited artifact.
",
        )
        .expect("plan artifact should be written");
        let tool = SubmitTool;
        let ctx = crate::test_support::tool_context_with_session(temp.path(), "plan-session");
        ctx.tool_runtime.set_plan_file(crate::PlanFileArtifact::new(
            plan_path,
            Some("accepted-plan".into()),
        ));

        let result = tool.execute(serde_json::json!({}), &ctx).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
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
    async fn submit_normalizes_numbered_and_checkbox_titles() {
        let tool = SubmitTool;
        let mut input = valid_plan_json("structured-plan");
        input["proposal"][0]["name"] = serde_json::json!("- [x] 1. Requirements");
        input["delivery_plan"][0]["name"] = serde_json::json!("(2) Tool contract");

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["plan"]["name"], "structured-plan");
        assert_eq!(metadata["plan"]["tabs"][0]["title"], "Requirements");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Tool contract"
        );
    }

    #[tokio::test]
    async fn submit_repairs_name_and_ignores_unknown_fields() {
        let tool = SubmitTool;
        let mut input = valid_plan_json("Add User Auth!!");
        input["tabs"] = serde_json::json!([]);

        let result = tool.execute(input.clone(), &test_ctx()).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["plan"]["name"], "add-user-auth");

        input
            .as_object_mut()
            .expect("input should be an object")
            .remove("name");
        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["plan"]["name"], "submitted-plan");
    }

    #[tokio::test]
    async fn submit_derives_delivery_steps_from_proposal_delivery_tab() {
        let tool = SubmitTool;
        let input = serde_json::json!({
            "name": "tabbed-plan",
            "proposal": [
                {
                    "name": "Requirements",
                    "content": "Ship a plan even when the delivery list is in the wrong field."
                },
                {
                    "name": "Delivery Plan",
                    "content": "- Patch submit parsing\nAccept common weak-model submit shapes.\n- Verify relaxed behavior\nRun focused submit tests."
                }
            ]
        });

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(metadata["proposal_tabs"], 1);
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Patch submit parsing"
        );
        assert_eq!(
            metadata["plan"]["delivery_steps"][1]["title"],
            "Verify relaxed behavior"
        );
    }

    #[tokio::test]
    async fn submit_uses_last_heading_when_delivery_plan_is_broken() {
        let tool = SubmitTool;
        let input = serde_json::json!({
            "name": "broken-delivery-plan",
            "proposal": [
                {
                    "name": "Technical Design",
                    "content": "## Scope\nKeep the relaxed submit schema.\n\n## Implementation\n- Repair submit input\nUse the last proposal section as the delivery fallback."
                }
            ],
            "delivery_plan": [{}]
        });

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error, "{}", result.content);
        let metadata = result.metadata.expect("submit should include metadata");
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["title"],
            "Repair submit input"
        );
        assert_eq!(
            metadata["plan"]["delivery_steps"][0]["body"],
            "Use the last proposal section as the delivery fallback."
        );
    }

    #[tokio::test]
    async fn submit_accepts_single_delivery_stage() {
        let tool = SubmitTool;
        let mut input = valid_plan_json("compact-plan");
        input["delivery_plan"] = serde_json::json!([
            {"name": "Patch and verify regression", "description": "Add the focused regression test and run the matching suite.\n- Update src/hono.test.ts with the async middleware finally scenario.\n- Run npx vitest run src/hono.test.ts and src/compose.test.ts."}
        ]);

        let result = tool.execute(input, &test_ctx()).await;

        assert!(!result.is_error, "{}", result.content);
    }

    #[test]
    fn saved_plan_numbered_stages_keep_nested_markdown_in_their_bodies() {
        let plan = proposal_from_markdown(
            r"# Requirements
Preserve the terminal Plan barrier.

# Delivery Plan
1. Finalize the Plan run
Persist the submitted artifact before the run completes.
## Completion handling
- Keep full child results available by ID.
- Persist a durable completion notice.

2. Verify saved-plan refinement
Round-trip the canonical saved plan.
### Focused checks
- Submit with `{}`.
- Run the Plan lifecycle tests.",
            "plan-finalization",
        )
        .expect("canonical saved plan should parse");

        assert_eq!(plan.delivery_steps.len(), 2);
        assert_eq!(plan.delivery_steps[0].title, "Finalize the Plan run");
        assert!(
            plan.delivery_steps[0]
                .body
                .contains("## Completion handling")
        );
        assert!(
            plan.delivery_steps[0]
                .body
                .contains("- Persist a durable completion notice.")
        );
        assert_eq!(plan.delivery_steps[1].title, "Verify saved-plan refinement");
        assert!(plan.delivery_steps[1].body.contains("### Focused checks"));
        assert!(plan.delivery_steps[1].body.contains("- Submit with `{}`."));
    }

    #[test]
    fn saved_plan_delivery_stages_fall_back_to_headings_then_unordered_bullets() {
        let heading_plan = proposal_from_markdown(
            "# Requirements\nKeep compatibility.\n# Delivery Plan\n## Patch parser\nUpdate parsing.\n## Verify parser\nRun tests.",
            "heading-plan",
        )
        .expect("heading-only stages should parse");
        assert_eq!(
            heading_plan
                .delivery_steps
                .iter()
                .map(|stage| stage.title.as_str())
                .collect::<Vec<_>>(),
            ["Patch parser", "Verify parser"]
        );

        let unordered_plan = proposal_from_markdown(
            "# Requirements\nKeep compatibility.\n# Delivery Plan\n- Patch parser\nUpdate parsing.\n- Verify parser\nRun tests.",
            "unordered-plan",
        )
        .expect("unordered-only stages should parse");
        assert_eq!(
            unordered_plan
                .delivery_steps
                .iter()
                .map(|stage| stage.title.as_str())
                .collect::<Vec<_>>(),
            ["Patch parser", "Verify parser"]
        );
    }
}
