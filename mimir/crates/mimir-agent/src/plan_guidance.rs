// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::fmt::Write as _;

use mimir_types::{AcceptedPlanContext, TaskIntent};

const CURRENT_SESSION_ACCEPTED_PLAN_PREFIX: &str =
    "[system] The user accepted the saved plan. Implement it now.";
const CURRENT_SESSION_PLAN_HEADER: &str = "[CURRENT_SESSION_PLAN]";
const FRESH_SESSION_ACCEPTED_PLAN_PREFIX: &str = concat!(
    "A previous agent produced the plan below to accomplish the user's task. ",
    "Implement the plan in a fresh context. Treat the plan as the source of ",
    "user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);
const FRESH_SESSION_PLAN_HEADER: &str = "[FRESH_SESSION_PLAN]";
const PLAN_REFINEMENT_PREFIX: &str = concat!(
    "[system] A saved plan is available as context. Follow the user's effective request: ",
    "related feedback refines this artifact; a clearly unrelated or explicitly new planning ",
    "task requires a new structured submit and must leave this artifact unchanged. ",
    "For refinement, the file is the source of truth: preserve valid decisions and call submit without parameters after any ",
    "anchored edits. For a side question, call intermediate_answer without changing the plan. ",
    "Before edit_file, read the plan file with include_anchors=true unless current anchors ",
    "for the exact lines are already visible."
);
const ACCEPTED_PLAN_EXECUTION_RULES: &str = r"

[ACCEPTED_PLAN_EXECUTION_RULES]
Treat the accepted plan file as the primary execution guide and reviewed design artifact.
- Execute the `# Delivery Plan` according to its declared ordering and dependencies.
- Do not skip or reorder dependent stages. Run independent stages together only when the accepted plan or user authorizes concurrency and their ownership is safely isolated.
- Do not edit the accepted plan file just to track implementation progress; `update_status` is the live work-status surface during implementation.
- When `update_status` is available, initialize and refresh its complete snapshot from the accepted Delivery Plan stages: completed stages as `completed`, work actually running as `in_progress`, not-yet-started or queued stages as `pending`, unsuccessful stages as `failed`, and abandoned stages as `cancelled`.
- One `in_progress` item is normal for direct work. Use multiple only while independent stages are actually concurrent; before advancing a direct stage, mark it terminal and the next stage `in_progress` in the same snapshot.
- Edit the accepted plan file only when the user explicitly asks to revise the plan itself; otherwise modify project files according to the plan.";

pub(crate) fn render(
    intent: &TaskIntent,
    plan_markdown: Option<&str>,
    cwd: &std::path::Path,
) -> Option<String> {
    match intent {
        TaskIntent::PlanRefine {
            artifact,
            default_new,
        } => {
            let current_plan_markdown = plan_markdown.unwrap_or_default();
            let mut guidance = String::from(PLAN_REFINEMENT_PREFIX);
            guidance.push_str(if *default_new {
                "\nThe previous review is closed (saved/stopped or accepted for implementation). Default to a fresh planning task. Reuse this file only when the user explicitly asks to revise this saved plan."
            } else {
                "\nThis plan is awaiting review. Related feedback continues its review; submission alone does not close it. A clearly new task still creates a new artifact."
            });
            let _ = write!(
                guidance,
                "\n\nCurrent plan file: {}",
                artifact.path_in(cwd).display()
            );
            let _ = write!(guidance, "\n\nCurrent saved plan:\n{current_plan_markdown}");
            Some(guidance)
        }
        TaskIntent::PlanImplement { artifact, context } => {
            let plan_markdown = plan_markdown.unwrap_or_default();
            let (prefix, header) = match context {
                AcceptedPlanContext::CurrentSession => (
                    CURRENT_SESSION_ACCEPTED_PLAN_PREFIX,
                    CURRENT_SESSION_PLAN_HEADER,
                ),
                AcceptedPlanContext::FreshSession => (
                    FRESH_SESSION_ACCEPTED_PLAN_PREFIX,
                    FRESH_SESSION_PLAN_HEADER,
                ),
            };
            let mut guidance = format!("{prefix}\n\n{header}\n{plan_markdown}");
            let _ = write!(
                guidance,
                "\n\n[ACCEPTED_PLAN_FILE]\n{}",
                artifact.path_in(cwd).display()
            );
            guidance.push_str(ACCEPTED_PLAN_EXECUTION_RULES);
            Some(guidance)
        }
        TaskIntent::AutoRoute
        | TaskIntent::CodeTask
        | TaskIntent::Goal { .. }
        | TaskIntent::Mode { .. }
        | TaskIntent::PlanDraft => None,
    }
}
