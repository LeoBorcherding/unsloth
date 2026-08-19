//! Canonical child-visible delegation prompt assembly.

use std::fmt::Write as _;

use cersei_agent::{DelegationContextSnapshot, RunReference, RunSkill};
use cersei_types::SubagentBrief;

use super::assignment::{AttemptHandoff, DelegationOperation};

const PARENT_REQUEST_CHARS: usize = 8_000;
const REQUEST_HISTORY_CHARS: usize = 6_000;
const PLAN_CHARS: usize = 10_000;
const ACTIVE_PLAN_SECTION_CHARS: usize = 11_000;
const CHILD_PROMPT_CHARS: usize = 64_000;
const HANDOFF_CHARS: usize = 2_000;
const DELEGATED_TASK_CHARS: usize = 12_000;
const DEPENDENCY_RESULTS_CHARS: usize = 20_000;
const DEPENDENCY_REPORT_CHARS: usize = 8_000;
const DEPENDENCY_RESULT_CHARS: usize = 4_000;
const DEPENDENCY_CHANGED_FILES_CHARS: usize = 2_000;
const DEPENDENCY_HANDLE_CHARS: usize = 120;
const DEPENDENCY_AGENT_CHARS: usize = 64;
const DEPENDENCY_DESCRIPTION_CHARS: usize = 160;

const HIERARCHY: &str = "The `<delegated_task>` block is your authoritative mandate and completion boundary. The `<parent_task>`, `<active_plan>`, and `<parent_runtime>` blocks provide continuity context only and must not expand the delegated scope.";

#[derive(Debug, Clone)]
pub(crate) struct ChildContext {
    pub(crate) visible_prompt: String,
    pub(crate) references: Vec<RunReference>,
    pub(crate) skills: Vec<RunSkill>,
}

#[derive(Debug, Clone)]
pub(crate) struct DependencyResult {
    pub(crate) handle: String,
    pub(crate) agent: String,
    pub(crate) description: String,
    pub(crate) report: Option<cersei_types::SubagentReport>,
    pub(crate) result: Option<String>,
    pub(crate) changed_files: Vec<String>,
}

pub(crate) fn assemble(
    brief: &SubagentBrief,
    parent: &DelegationContextSnapshot,
    handoff: Option<&AttemptHandoff>,
    dependency_results: &[DependencyResult],
) -> ChildContext {
    let mut prompt = String::from(HIERARCHY);
    if let Some(handoff) = handoff {
        render_handoff(&mut prompt, handoff);
    }

    let mut delegated_task = String::new();
    render_brief(&mut delegated_task, brief);
    push_bounded_section(
        &mut prompt,
        "delegated_task",
        &delegated_task,
        DELEGATED_TASK_CHARS,
        "delegated task",
    );
    render_dependency_results(&mut prompt, dependency_results);

    let mut parent_task = String::new();
    if !parent.current_request.is_empty() {
        parent_task.push_str("## Current request\n");
        push_bounded(
            &mut parent_task,
            &parent.current_request,
            PARENT_REQUEST_CHARS,
            "current request",
        );
    }
    if !parent.issue_updates.is_empty() {
        if !parent_task.is_empty() {
            parent_task.push_str("\n");
        }
        parent_task.push_str("## Request history\n");
        let mut history = String::new();
        for update in &parent.issue_updates {
            let _ = writeln!(history, "- {update}");
        }
        push_bounded(
            &mut parent_task,
            history.trim_end(),
            REQUEST_HISTORY_CHARS,
            "request history",
        );
    }
    push_section(&mut prompt, "parent_task", &parent_task);

    if parent.plan_artifact.is_some() || parent.plan_markdown.is_some() {
        let mut active_plan = String::new();
        if let Some(identity) = &parent.plan_artifact {
            let _ = write!(
                active_plan,
                "## Identity\n- id: {}\n- slug: {}\n- name: {}",
                identity.plan_id, identity.slug, identity.display_name
            );
        }
        if let Some(plan) = parent.plan_markdown.as_deref() {
            if !active_plan.is_empty() {
                active_plan.push('\n');
            }
            active_plan.push_str("## Plan\n");
            push_bounded(&mut active_plan, plan, PLAN_CHARS, "active plan");
        }
        push_bounded_section(
            &mut prompt,
            "active_plan",
            &active_plan,
            ACTIVE_PLAN_SECTION_CHARS,
            "active plan section",
        );
    }

    let mut parent_runtime = String::new();
    let _ = write!(
        parent_runtime,
        "- Session mode: {}\n- Turn mode: {}\n- Task intent: {:?}",
        parent.parent_session_mode.as_str(),
        parent.parent_turn_mode.mode_id(),
        parent.task_intent,
    );
    push_section(&mut prompt, "parent_runtime", &parent_runtime);
    debug_assert!(prompt.chars().count() <= CHILD_PROMPT_CHARS);

    ChildContext {
        visible_prompt: prompt,
        references: parent.references.clone(),
        skills: parent.skills.clone(),
    }
}

fn render_dependency_results(output: &mut String, results: &[DependencyResult]) {
    if results.is_empty() {
        return;
    }
    let entry_budget = DEPENDENCY_RESULTS_CHARS / results.len();
    let mut body = String::new();
    for result in results {
        body.push_str(&render_dependency_result(result, entry_budget));
    }
    debug_assert!(body.chars().count() <= DEPENDENCY_RESULTS_CHARS);
    push_section(output, "dependency_results", &body);
}

fn render_dependency_result(result: &DependencyResult, budget: usize) -> String {
    let handle = bounded_inline(&result.handle, DEPENDENCY_HANDLE_CHARS);
    let agent = bounded_inline(&result.agent, DEPENDENCY_AGENT_CHARS);
    let description = bounded_inline(&result.description, DEPENDENCY_DESCRIPTION_CHARS);
    let mut entry = format!(
        "## {handle}\n- Agent: {agent}\n- Description: {description}\n- Status: completed\n- Retained result handle: {handle}"
    );
    let mut components = Vec::new();
    if let Some(value) = &result.result {
        components.push((
            "\n- Final result:\n",
            value.clone(),
            DEPENDENCY_RESULT_CHARS,
        ));
    }
    if !result.changed_files.is_empty() {
        let mut files = String::new();
        for path in &result.changed_files {
            let _ = writeln!(files, "- {path}");
        }
        components.push((
            "\n- Changed files:\n",
            files.trim_end().to_string(),
            DEPENDENCY_CHANGED_FILES_CHARS,
        ));
    }
    if let Some(report) = &result.report {
        components.push((
            "\n- Structured report:\n",
            report.render_xml(),
            DEPENDENCY_REPORT_CHARS,
        ));
    }

    let labels = components
        .iter()
        .map(|(label, _, _)| label.chars().count())
        .sum::<usize>();
    let available = budget
        .saturating_sub(entry.chars().count())
        .saturating_sub(labels);
    let share = available / components.len().max(1);
    for (label, value, component_limit) in components {
        entry.push_str(label);
        push_exactly_bounded(
            &mut entry,
            &value,
            share.min(component_limit),
            "[dependency detail truncated]",
        );
    }
    entry.push('\n');
    debug_assert!(entry.chars().count() <= budget.saturating_add(1));
    entry
}

fn bounded_inline(value: &str, limit: usize) -> String {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    cersei_types::text::truncate_end_with_marker(&normalized, limit, "…")
}

fn render_handoff(output: &mut String, handoff: &AttemptHandoff) {
    let operation = match &handoff.operation {
        DelegationOperation::Launch => "launch",
        DelegationOperation::Continue { .. } => "continue",
        DelegationOperation::Replace { .. } => "replace",
    };
    let mut body = format!(
        "- Assignment: {}\n- Attempt: {}\n- Operation: {}",
        handoff.assignment_id, handoff.attempt, operation
    );
    if let Some(predecessor) = &handoff.predecessor {
        let _ = write!(body, "\n- Predecessor: {predecessor}");
    }
    if let Some(step) = &handoff.step {
        let _ = write!(body, "\n- Plan step: {}. {}", step.index, step.title);
    }
    if let Some(reviewed_worker) = &handoff.reviews {
        let _ = write!(body, "\n- Reviews: {reviewed_worker}");
    }
    if !handoff.depends_on.is_empty() {
        let _ = write!(body, "\n- Depends on: {}", handoff.depends_on.join(", "));
    }
    push_bounded_section(
        output,
        "delegation_handoff",
        &body,
        HANDOFF_CHARS,
        "delegation handoff",
    );
}

fn render_brief(output: &mut String, brief: &SubagentBrief) {
    let _ = write!(output, "## Objective\n{}", brief.objective);
    if let Some(scope) = &brief.scope {
        let _ = write!(output, "\n\n## Scope\n{scope}");
    }
    append_items(output, "Known findings", &brief.known_findings);
    append_items(output, "Constraints", &brief.constraints);
    append_items(output, "Acceptance criteria", &brief.acceptance_criteria);
    append_items(output, "Verification", &brief.verification);
}

fn append_items(output: &mut String, heading: &str, values: &[String]) {
    if values.is_empty() {
        return;
    }
    let _ = write!(output, "\n\n## {heading}\n");
    for value in values {
        let _ = writeln!(output, "- {value}");
    }
    output.pop();
}
fn push_section(output: &mut String, tag: &str, body: &str) {
    let _ = write!(output, "\n\n<{tag}>");
    if !body.is_empty() {
        output.push('\n');
        output.push_str(body);
    }
    let _ = write!(output, "\n</{tag}>");
}

fn push_bounded_section(output: &mut String, tag: &str, body: &str, limit: usize, label: &str) {
    let marker = format!("\n[{label} truncated]");
    let body = cersei_types::text::truncate_end_with_marker(body, limit, &marker);
    push_section(output, tag, &body);
}

fn push_exactly_bounded(output: &mut String, value: &str, limit: usize, marker: &str) {
    output.push_str(&cersei_types::text::truncate_end_with_marker(
        value, limit, marker,
    ));
}

fn push_bounded(output: &mut String, value: &str, limit: usize, label: &str) {
    let rendered = cersei_types::text::take_chars(value, limit);
    output.push_str(&rendered);
    let omitted = value
        .chars()
        .count()
        .saturating_sub(rendered.chars().count());
    if omitted > 0 {
        let _ = write!(output, "\n[{omitted} {label} characters omitted]");
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cersei_agent::{RunReferenceKind, RunSkill};
    use cersei_types::{BuildSubmode, SessionMode, TaskIntent, TurnMode};

    use super::*;

    fn brief() -> SubagentBrief {
        SubagentBrief {
            objective: "Implement the parser replacement".to_string(),
            scope: Some("Parser module only".to_string()),
            known_findings: vec!["The old parser owns the defect".to_string()],
            constraints: vec!["Delete the superseded path".to_string()],
            acceptance_criteria: vec!["One parser remains".to_string()],
            verification: vec!["Run parser tests".to_string()],
        }
    }

    fn parent() -> DelegationContextSnapshot {
        DelegationContextSnapshot {
            current_request: "Replace the broken parser".to_string(),
            references: vec![RunReference::new(
                "typed reference body",
                "src/parser.rs",
                RunReferenceKind::File,
            )],
            skills: vec![RunSkill::new(
                "typed skill body",
                "parser-skill",
                Some(PathBuf::from("skills/parser/SKILL.md")),
            )],
            task_intent: TaskIntent::CodeTask,
            plan_markdown: Some("# Accepted plan\nReplace the parser".to_string()),
            plan_artifact: Some(cersei_types::PlanArtifactIdentity::new(
                "plan-1",
                "parser-replacement",
                "Parser replacement",
            )),
            issue_updates: vec![
                "Original parser request".to_string(),
                "Keep the public format".to_string(),
            ],
            parent_session_mode: SessionMode::Build,
            parent_turn_mode: TurnMode::Build(BuildSubmode::Code),
        }
    }

    #[test]
    fn canonical_envelope_states_hierarchy_and_preserves_tag_order() {
        let context = assemble(&brief(), &parent(), None, &[]);
        let prompt = &context.visible_prompt;

        assert!(prompt.starts_with(HIERARCHY));
        let delegated = prompt.find("<delegated_task>").unwrap();
        let parent = prompt.find("<parent_task>").unwrap();
        let plan = prompt.find("<active_plan>").unwrap();
        let runtime = prompt.find("<parent_runtime>").unwrap();
        assert!(delegated < parent && parent < plan && plan < runtime);
        for expected in [
            "## Objective\nImplement the parser replacement",
            "## Scope\nParser module only",
            "## Known findings\n- The old parser owns the defect",
            "## Constraints\n- Delete the superseded path",
            "## Acceptance criteria\n- One parser remains",
            "## Verification\n- Run parser tests",
            "## Current request\nReplace the broken parser",
            "## Request history",
            "Original parser request",
            "# Accepted plan",
            "- Session mode: build",
            "- Turn mode: CODE",
        ] {
            assert!(
                prompt.contains(expected),
                "missing {expected:?} in {prompt}"
            );
        }
    }

    #[test]
    fn optional_sections_are_omitted_and_typed_context_stays_separate() {
        let mut brief = brief();
        brief.scope = None;
        brief.known_findings.clear();
        brief.constraints.clear();
        brief.acceptance_criteria.clear();
        brief.verification.clear();
        let mut parent = parent();
        parent.current_request.clear();
        parent.issue_updates.clear();
        parent.plan_artifact = None;
        parent.plan_markdown = None;

        let context = assemble(&brief, &parent, None, &[]);
        assert!(context.visible_prompt.contains("<delegated_task>"));
        assert!(
            context
                .visible_prompt
                .contains("<parent_task>\n</parent_task>")
        );
        assert!(!context.visible_prompt.contains("## Scope"));
        assert!(!context.visible_prompt.contains("## Request history"));
        assert!(!context.visible_prompt.contains("\n\n<active_plan>"));
        assert!(!context.visible_prompt.contains("typed reference body"));
        assert!(!context.visible_prompt.contains("typed skill body"));
        assert_eq!(context.references, parent.references);
        assert_eq!(context.skills, parent.skills);
    }

    #[test]
    fn dependency_results_are_ordered_bounded_and_rendered_once() {
        let report: cersei_types::SubagentReport = serde_json::from_value(serde_json::json!({
            "role": "explore",
            "summary": "structured alpha finding",
            "payload": {
                "kind": "investigation",
                "data": {
                    "findings": [],
                    "uncertainties": [],
                    "recommended_next_steps": []
                }
            }
        }))
        .expect("valid investigation report");
        let results = vec![
            DependencyResult {
                handle: "agent-alpha".to_string(),
                agent: "explore".to_string(),
                description: "Trace alpha".to_string(),
                report: Some(report),
                result: Some("alpha final result".to_string()),
                changed_files: vec!["src/alpha.rs".to_string()],
            },
            DependencyResult {
                handle: "agent-beta".to_string(),
                agent: "general-purpose".to_string(),
                description: "Implement beta".to_string(),
                report: None,
                result: Some("b".repeat(DEPENDENCY_RESULT_CHARS + 7)),
                changed_files: Vec::new(),
            },
        ];

        let prompt = assemble(&brief(), &parent(), None, &results).visible_prompt;
        let section = prompt.find("<dependency_results>").unwrap();
        let alpha = prompt.find("## agent-alpha").unwrap();
        let beta = prompt.find("## agent-beta").unwrap();
        let parent = prompt.find("\n\n<parent_task>").unwrap();
        assert!(section < alpha && alpha < beta && beta < parent);
        assert_eq!(prompt.matches("<dependency_results>").count(), 1);
        assert_eq!(prompt.matches("alpha final result").count(), 1);
        assert_eq!(prompt.matches("structured alpha finding").count(), 1);
        assert!(prompt.contains("src/alpha.rs"));
        assert!(prompt.contains("[dependency detail truncated]"));
        assert!(prompt.contains("## Objective\nImplement the parser replacement"));
        assert!(prompt.contains("## Current request\nReplace the broken parser"));
    }

    #[test]
    fn large_fan_in_preserves_every_dependency_and_parent_section() {
        let report: cersei_types::SubagentReport = serde_json::from_value(serde_json::json!({
            "role": "explore",
            "summary": "report sentinel ".repeat(1_000),
            "payload": {
                "kind": "investigation",
                "data": {
                    "findings": [],
                    "uncertainties": [],
                    "recommended_next_steps": []
                }
            }
        }))
        .expect("valid investigation report");
        let results = (0..8)
            .map(|index| DependencyResult {
                handle: format!("agent-dependency-{index}"),
                agent: "explore".to_string(),
                description: "large dependency description ".repeat(50),
                report: Some(report.clone()),
                result: Some(format!("result-{index}-{}", "r".repeat(10_000))),
                changed_files: (0..200)
                    .map(|file| format!("src/dependency-{index}/file-{file}.rs"))
                    .collect(),
            })
            .collect::<Vec<_>>();
        let mut parent = parent();
        parent.current_request = format!("parent request sentinel {}", "q".repeat(20_000));
        parent.issue_updates = vec![format!("history sentinel {}", "h".repeat(20_000))];
        parent.plan_markdown = Some(format!("plan sentinel {}", "p".repeat(30_000)));

        let prompt = assemble(&brief(), &parent, None, &results).visible_prompt;

        for index in 0..8 {
            assert!(prompt.contains(&format!("## agent-dependency-{index}")));
            assert!(prompt.contains(&format!("result-{index}-")));
        }
        for expected in [
            "</dependency_results>",
            "<parent_task>",
            "parent request sentinel",
            "history sentinel",
            "</parent_task>",
            "<active_plan>",
            "plan sentinel",
            "</active_plan>",
            "<parent_runtime>",
            "</parent_runtime>",
        ] {
            assert!(prompt.contains(expected), "missing {expected:?}");
        }
        assert!(prompt.chars().count() <= CHILD_PROMPT_CHARS);
    }

    #[test]
    fn semantic_blocks_keep_bounded_truncation_markers() {
        let mut parent = parent();
        parent.current_request = "r".repeat(PARENT_REQUEST_CHARS + 7);
        parent.issue_updates = vec!["h".repeat(REQUEST_HISTORY_CHARS + 11)];
        parent.plan_markdown = Some("p".repeat(PLAN_CHARS + 13));

        let prompt = assemble(&brief(), &parent, None, &[]).visible_prompt;
        assert!(prompt.contains("[7 current request characters omitted]"));
        assert!(prompt.contains("[13 active plan characters omitted]"));
        assert!(prompt.contains("request history characters omitted]"));
        assert!(prompt.chars().count() <= CHILD_PROMPT_CHARS);
    }

    #[test]
    fn assignment_and_current_request_are_not_synthesized_or_duplicated() {
        let prompt = assemble(&brief(), &parent(), None, &[]).visible_prompt;
        assert_eq!(
            prompt.matches("Implement the parser replacement").count(),
            1
        );
        assert_eq!(prompt.matches("Replace the broken parser").count(), 1);
    }
}
