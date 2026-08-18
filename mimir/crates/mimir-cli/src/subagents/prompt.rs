//! Canonical child-visible delegation prompt assembly.

use std::fmt::Write as _;

use cersei_agent::{DelegationContextSnapshot, RunReference, RunSkill};
use cersei_types::SubagentBrief;

use super::assignment::{AttemptHandoff, DelegationOperation};

const PARENT_REQUEST_CHARS: usize = 12_000;
const REQUEST_HISTORY_CHARS: usize = 16_000;
const PLAN_CHARS: usize = 20_000;
const CHILD_PROMPT_CHARS: usize = 64_000;

const HIERARCHY: &str = "The `<delegated_task>` block is your authoritative mandate and completion boundary. The `<parent_task>`, `<active_plan>`, and `<parent_runtime>` blocks provide continuity context only and must not expand the delegated scope.";

#[derive(Debug, Clone)]
pub(crate) struct ChildContext {
    pub(crate) visible_prompt: String,
    pub(crate) references: Vec<RunReference>,
    pub(crate) skills: Vec<RunSkill>,
}

pub(crate) fn assemble(
    brief: &SubagentBrief,
    parent: &DelegationContextSnapshot,
    handoff: Option<&AttemptHandoff>,
) -> ChildContext {
    let mut prompt = String::from(HIERARCHY);
    if let Some(handoff) = handoff {
        render_handoff(&mut prompt, handoff);
    }
    prompt.push_str("\n\n<delegated_task>\n");
    render_brief(&mut prompt, brief);
    prompt.push_str("\n</delegated_task>\n\n<parent_task>");
    if !parent.current_request.is_empty() {
        prompt.push_str("\n## Current request\n");
        push_bounded(
            &mut prompt,
            &parent.current_request,
            PARENT_REQUEST_CHARS,
            "current request",
        );
    }
    if !parent.issue_updates.is_empty() {
        prompt.push_str("\n## Request history\n");
        let mut history = String::new();
        for update in &parent.issue_updates {
            let _ = writeln!(history, "- {update}");
        }
        push_bounded(
            &mut prompt,
            history.trim_end(),
            REQUEST_HISTORY_CHARS,
            "request history",
        );
    }
    prompt.push_str("\n</parent_task>");

    if parent.plan_artifact.is_some() || parent.plan_markdown.is_some() {
        prompt.push_str("\n\n<active_plan>");
        if let Some(identity) = &parent.plan_artifact {
            let _ = write!(
                prompt,
                "\n## Identity\n- id: {}\n- slug: {}\n- name: {}",
                identity.plan_id, identity.slug, identity.display_name
            );
        }
        if let Some(plan) = parent.plan_markdown.as_deref() {
            prompt.push_str("\n## Plan\n");
            push_bounded(&mut prompt, plan, PLAN_CHARS, "active plan");
        }
        prompt.push_str("\n</active_plan>");
    }

    let _ = write!(
        prompt,
        "\n\n<parent_runtime>\n- Session mode: {}\n- Turn mode: {}\n- Task intent: {:?}\n</parent_runtime>",
        parent.parent_session_mode.as_str(),
        parent.parent_turn_mode.mode_id(),
        parent.task_intent,
    );

    let prompt = cersei_types::text::truncate_end_with_marker(
        &prompt,
        CHILD_PROMPT_CHARS,
        "\n[automatic child context truncated]",
    );
    ChildContext {
        visible_prompt: prompt,
        references: parent.references.clone(),
        skills: parent.skills.clone(),
    }
}

fn render_handoff(output: &mut String, handoff: &AttemptHandoff) {
    let operation = match &handoff.operation {
        DelegationOperation::Launch => "launch",
        DelegationOperation::Continue { .. } => "continue",
        DelegationOperation::Replace { .. } => "replace",
    };
    let _ = write!(
        output,
        "\n\n<delegation_handoff>\n- Assignment: {}\n- Attempt: {}\n- Operation: {}",
        handoff.assignment_id, handoff.attempt, operation
    );
    if let Some(predecessor) = &handoff.predecessor {
        let _ = write!(output, "\n- Predecessor: {predecessor}");
    }
    if let Some(step) = &handoff.step {
        let _ = write!(output, "\n- Plan step: {}. {}", step.index, step.title);
    }
    if let Some(reviewed_worker) = &handoff.reviews {
        let _ = write!(output, "\n- Reviews: {reviewed_worker}");
    }
    if !handoff.depends_on.is_empty() {
        let _ = write!(output, "\n- Depends on: {}", handoff.depends_on.join(", "));
    }
    output.push_str("\n</delegation_handoff>");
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
        let context = assemble(&brief(), &parent(), None);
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

        let context = assemble(&brief, &parent, None);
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
    fn semantic_blocks_keep_bounded_truncation_markers() {
        let mut parent = parent();
        parent.current_request = "r".repeat(PARENT_REQUEST_CHARS + 7);
        parent.issue_updates = vec!["h".repeat(REQUEST_HISTORY_CHARS + 11)];
        parent.plan_markdown = Some("p".repeat(PLAN_CHARS + 13));

        let prompt = assemble(&brief(), &parent, None).visible_prompt;
        assert!(prompt.contains("[7 current request characters omitted]"));
        assert!(prompt.contains("[13 active plan characters omitted]"));
        assert!(prompt.contains("request history characters omitted]"));
        assert!(prompt.chars().count() <= CHILD_PROMPT_CHARS);
    }

    #[test]
    fn assignment_and_current_request_are_not_synthesized_or_duplicated() {
        let prompt = assemble(&brief(), &parent(), None).visible_prompt;
        assert_eq!(
            prompt.matches("Implement the parser replacement").count(),
            1
        );
        assert_eq!(prompt.matches("Replace the broken parser").count(), 1);
    }
}
