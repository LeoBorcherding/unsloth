// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::fmt::Write as _;

use cersei_types::{AcceptedPlanContext, TaskIntent};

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
    "[system] The visible user turn is feedback on the current saved plan. ",
    "Treat the saved plan file as the source of truth. Revise the active plan artifact ",
    "only when needed, preserve valid decisions, apply the feedback, and finish by ",
    "calling submit without parameters after artifact changes. If this is a side question ",
    "that does not change the plan, call intermediate_answer and leave the current plan ",
    "pending review. Before edit_file, read the plan file with include_anchors=true ",
    "unless current anchors for the exact lines are already visible."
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
        TaskIntent::PlanRefine { artifact } => {
            let current_plan_markdown = plan_markdown.unwrap_or_default();
            let mut guidance = String::from(PLAN_REFINEMENT_PREFIX);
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
