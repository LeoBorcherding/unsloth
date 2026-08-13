//! Common and role-specific context assembly for subagent attempts.

use std::fmt::Write as _;

use cersei_agent::{DelegationContextSnapshot, RunReference, RunSkill};
use cersei_types::{SubagentBrief, SubagentRole};

const PARENT_REQUEST_CHARS: usize = 12_000;
const PLAN_CHARS: usize = 20_000;
const CHILD_PROMPT_CHARS: usize = 64_000;

#[derive(Debug, Clone)]
pub(crate) struct ChildContext {
    pub(crate) visible_prompt: String,
    pub(crate) references: Vec<RunReference>,
    pub(crate) skills: Vec<RunSkill>,
}

pub(crate) fn assemble(brief: &SubagentBrief, parent: &DelegationContextSnapshot) -> ChildContext {
    let mut prompt = render_brief(brief);
    prompt.push_str("\n\n## Automatic parent context\n\nCurrent parent request:\n");
    push_bounded(
        &mut prompt,
        &parent.current_request,
        PARENT_REQUEST_CHARS,
        "parent request",
    );
    let _ = write!(
        prompt,
        "\n\nParent session mode: {}\nParent turn mode: {}\nParent task intent: {:?}\n",
        parent.parent_session_mode.as_str(),
        parent.parent_turn_mode.mode_id(),
        parent.task_intent,
    );
    if !parent.issue_updates.is_empty() {
        prompt.push_str("\n### Originating user request chain\n");
        for update in &parent.issue_updates {
            let _ = writeln!(prompt, "- {update}");
        }
    }
    if let Some(identity) = &parent.plan_artifact {
        let _ = writeln!(
            prompt,
            "\n### Active plan identity\n- id: {}\n- slug: {}\n- name: {}",
            identity.plan_id, identity.slug, identity.display_name
        );
    }
    if let Some(plan) = parent.plan_markdown.as_deref() {
        prompt.push_str("\n### Active plan/spec context\n");
        push_bounded(&mut prompt, plan, PLAN_CHARS, "plan/spec");
    }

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

pub(crate) async fn role_context(
    cwd: &std::path::Path,
    role: Option<SubagentRole>,
) -> Result<Option<String>, String> {
    if role == Some(SubagentRole::Review) {
        return super::review_context::capture(cwd).await.map(Some);
    }
    if !matches!(role, Some(SubagentRole::Explore | SubagentRole::Plan)) {
        return Ok(None);
    }
    let mut context = String::from("### Concise Git context\n");
    if cersei_tools::tool_primitives::git::is_git_worktree(cwd) {
        let status = cersei_tools::tool_primitives::git::status(cwd)
            .await
            .map_err(|error| error.to_string())?;
        let _ = writeln!(
            context,
            "Branch: {}",
            status.branch.as_deref().unwrap_or("(detached)")
        );
        for file in status.files.iter().take(100) {
            let _ = writeln!(context, "- {} {}", file.status, file.path);
        }
        if status.files.len() > 100 {
            let _ = writeln!(
                context,
                "- [{} additional paths omitted]",
                status.files.len() - 100
            );
        }
    } else {
        context.push_str("Not inside a Git worktree.\n");
    }
    Ok(Some(context))
}

pub(crate) fn merge_skills(selected: &[RunSkill], preloaded: &[RunSkill]) -> Vec<RunSkill> {
    let mut merged = Vec::new();
    for skill in selected.iter().chain(preloaded) {
        if !merged.iter().any(|existing: &RunSkill| {
            existing.name() == skill.name() && existing.path() == skill.path()
        }) {
            merged.push(skill.clone());
        }
    }
    merged
}

fn render_brief(brief: &SubagentBrief) -> String {
    let mut output = format!("# Delegated brief\n\n## Objective\n{}", brief.objective);
    if let Some(scope) = &brief.scope {
        let _ = write!(output, "\n\n## Scope\n{scope}");
    }
    append_items(&mut output, "Known findings", &brief.known_findings);
    append_items(&mut output, "Constraints", &brief.constraints);
    append_items(
        &mut output,
        "Acceptance criteria",
        &brief.acceptance_criteria,
    );
    append_items(&mut output, "Verification", &brief.verification);
    output
}

fn append_items(output: &mut String, heading: &str, values: &[String]) {
    if values.is_empty() {
        return;
    }
    let _ = write!(output, "\n\n## {heading}\n");
    for value in values {
        let _ = writeln!(output, "- {value}");
    }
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
