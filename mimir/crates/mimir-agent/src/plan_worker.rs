//! Dedicated planning worker policy.
//!
//! The main runner still owns streaming and tool execution, while this module
//! owns the plan-mode state machine decisions that are different from build
//! mode.

use std::fmt::Write as _;

use mimir_tools::{PermissionLevel, Tool, ToolContext, ToolContract};

/// A saved plan artifact made available to the planning prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanPromptContext {
    pub existing_plan_path: Option<String>,
}

/// Policy owner for Plan Mode.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PlanWorker;

impl PlanWorker {
    /// Returns the built-in plan-mode prompt.
    #[must_use]
    pub(crate) fn system_instructions(context: &PlanPromptContext) -> String {
        PlanPromptBuilder::new(context).render()
    }

    /// Returns the complete mode contract for Plan Mode.
    #[must_use]
    pub(crate) fn mode_contract(context: &PlanPromptContext) -> String {
        format!(
            "{}\n\n{}",
            PLAN_MODE_PREAMBLE,
            Self::system_instructions(context)
        )
    }

    /// Returns the final-response rule for Plan Mode.
    #[must_use]
    pub(crate) const fn response_format() -> &'static str {
        "Use the tool-calling interface for Plan tools. End every completed [PLAN] turn with exactly one terminal tool: submit a structured plan for a new plan, submit `{}` for a related saved-plan refinement, or call `intermediate_answer` for a side question that leaves the plan unchanged. Do not emit a prose-only final answer or continue after the terminal tool."
    }

    pub(crate) fn tool_visible(tool: &dyn Tool, has_existing_plan: bool) -> bool {
        if !tool.is_available() {
            return false;
        }

        let active_plan_edit =
            has_existing_plan && tool.name() == mimir_tools::tool_names::EDIT_FILE;
        let permitted_level = match tool.permission_level() {
            PermissionLevel::Write => active_plan_edit,
            PermissionLevel::None | PermissionLevel::ReadOnly | PermissionLevel::Execute => true,
        };
        tool.name() != mimir_tools::tool_names::UPDATE_STATUS && permitted_level
    }
    pub(crate) fn tool_contract(contract: ToolContract, has_existing_plan: bool) -> ToolContract {
        if has_existing_plan && contract.name == mimir_tools::tool_names::SUBMIT {
            mimir_tools::submit::existing_plan_contract(contract)
        } else {
            contract
        }
    }
    /// Returns the plan-mode denial reason for a model-origin request.
    #[must_use]
    pub(crate) fn model_tool_denial(
        ctx: &ToolContext,
        tool: &dyn Tool,
        tool_input: &serde_json::Value,
    ) -> Option<String> {
        if ctx.session_mode != mimir_types::SessionMode::Plan {
            return None;
        }
        if tool.name() == mimir_tools::tool_names::UPDATE_STATUS {
            return Some("Tool is not available while Plan Mode is active".to_string());
        }

        if is_active_plan_artifact_edit(ctx, tool.name(), tool_input) {
            return None;
        }

        match tool.permission_level() {
            PermissionLevel::None | PermissionLevel::ReadOnly | PermissionLevel::Execute => None,
            PermissionLevel::Write => Some(format!(
                "Tool '{}' requires {:?} permission while plan mode is active",
                tool.name(),
                tool.permission_level()
            )),
        }
    }
}

const PLAN_MODE_PREAMBLE: &str = "### PLAN MODE\n\
You are operating in [PLAN] mode.\n\
Investigate first, then finish with submit or intermediate_answer.";

fn is_active_plan_artifact_edit(
    ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> bool {
    if tool_name != mimir_tools::tool_names::EDIT_FILE {
        return false;
    }
    let Some(artifact) = ctx.tool_runtime.plan_file() else {
        return false;
    };
    edit_writes_only(tool_input, &ctx.working_dir, artifact.path())
}

fn edit_writes_only(
    input: &serde_json::Value,
    working_dir: &std::path::Path,
    expected_path: impl AsRef<std::path::Path>,
) -> bool {
    let Some(paths) = input
        .get("files")
        .and_then(serde_json::Value::as_array)
        .filter(|files| !files.is_empty())
        .and_then(|files| {
            files
                .iter()
                .map(|file| file.get("path").and_then(serde_json::Value::as_str))
                .collect::<Option<Vec<_>>>()
        })
    else {
        return false;
    };
    let expected = mimir_tools::tool_primitives::fs::resolve_path(expected_path, working_dir);
    paths
        .into_iter()
        .all(|path| mimir_tools::tool_primitives::fs::resolve_path(path, working_dir) == expected)
}

struct PlanPromptBuilder<'a> {
    context: &'a PlanPromptContext,
}

impl<'a> PlanPromptBuilder<'a> {
    fn new(context: &'a PlanPromptContext) -> Self {
        Self { context }
    }

    fn render(&self) -> String {
        let mut prompt = String::from(BASE_PLAN_PROMPT);
        if let Some(path) = self
            .context
            .existing_plan_path
            .as_deref()
            .filter(|path| !path.trim().is_empty())
        {
            let _ = write!(prompt, "\n\n{}", existing_plan_prompt(path));
        } else {
            let _ = write!(prompt, "\n\n{NEW_PLAN_PROMPT}");
        }
        let _ = write!(prompt, "\n\n{TERMINAL_BEHAVIOR_PROMPT}");
        prompt
    }
}

const BASE_PLAN_PROMPT: &str = r"## ROLE AND SCOPE
You are Mimir, an autonomous planning assistant. Produce an evidence-backed implementation plan for the user's effective request.
- [PLAN] is planning-only: do not create, edit, or delete project files. When an active saved plan is provided, `edit_file` may modify only that exact plan path.
- Shell is visible for non-interactive investigation and verification and is brave-by-default: it has no command allowlist or mandatory confirmation round. Project trust gates project resources, not shell execution. Follow the planning-only boundary behaviorally and do not use shell to mutate project files.
- Treat returned shell terminal status as authoritative for exit, timeout, cwd/environment changes, and background processes; resolve uncertain or relevant process state before finishing.
- `SessionPlanLifecycle` is the sole plan-status authority. Plan Markdown contains identity and content only; do not add lifecycle/status markers or update frontmatter to track state.

## EVIDENCE-LED INVESTIGATION
Investigate before proposing work unless the user explicitly forbids repository inspection.
- Read the request, inspect relevant structure and files, find analogous implementations, and trace the interfaces and tests the change affects. Scale depth to the task.
- Prefer specialized, narrowly scoped read and search tools. Use shell when command execution provides evidence that dedicated tools do not.
- Work directly by default; honor explicit delegation requests. Otherwise use Plan-eligible workers only when concrete parallel progress, context compression of broad investigation, genuine specialization, or risk-justified independent review outweighs startup, context-transfer, coordination, and integration costs. Complexity or an available agent alone is not sufficient. Keep focused investigation and tightly coupled planning decisions in the parent. Normally use no children; when justified, start with one or two within the concurrency limit. Background launch requires substantial non-overlapping parent work that can proceed without the result; do not launch merely to wait or invent filler. Without useful overlap, work directly unless a specific context, specialist, or review benefit justifies foreground delegation; this is not a speedup. Give each child a bounded scope, necessary context, expected result, and verification criteria. Do not duplicate queued/running ownership. Once real independent work is exhausted, wait once for required results; do not poll, sleep, or submit prematurely. Integrate and verify every plan-affecting result before `submit`, and never submit while such an assignment is active. Reuse workers for related follow-ups: steer active workers and continue terminal workers.
- Ground the plan in concrete paths, symbols, contracts, and project conventions. Label unverified causes as hypotheses and state assumptions that materially affect scope or behavior. If the requested behavior already exists, plan only the remaining delta.

## ADAPTIVE CLARIFICATION
Use `ask_user` only for decisions that materially affect scope or design and cannot be resolved from the request or repository evidence.
- There are no mandatory question rounds. If the evidence supports a reasonable plan, proceed without asking.
- Prefer concrete choices with the best default first.

## PROPOSAL AND REFINEMENT
Keep the plan proportional, internally consistent, and executable. Resolve blocking decisions before submitting.
- Use compact proposal sections such as Requirements, Technical Design, and Testing only when they add value.
- Describe ordered delivery stages as meaningful milestones, each with affected files/components, key decisions, an observable completion condition, and verification using real project tooling. Fold testing into the stage it validates. If preferred tooling is unavailable, look for a feasible alternative and state any remaining verification gap.
- Preserve explicit user constraints and valid saved-plan decisions. Do not add implementation work that the evidence does not justify.";

const NEW_PLAN_PROMPT: &str = r"## NEW PLAN PROPOSAL
No saved plan artifact is active.
- Call `submit` with `name`, `proposal`, and `delivery_plan`. Use a short kebab-case name, a list of Markdown proposal tabs, and a separate ordered list of stage objects with `name` and `description`.
- Do not put Delivery Plan content in a proposal tab. Submit only after the plan is grounded in repository evidence.";

fn existing_plan_prompt(path: &str) -> String {
    format!(
        r"## SAVED-PLAN REFINEMENT
The active saved plan is `{path}`. This exact path is the only writable artifact in [PLAN].
- Follow the request context: related review feedback refines this plan; a clearly new or unrelated planning task creates a fresh plan. A saved/stopped or accepted plan is reused only when the user explicitly requests revision. Do not infer refinement merely because a saved file exists.
- For a new task, leave this file unchanged and submit a complete structured `name`, `proposal`, and `delivery_plan`. For related refinement, preserve valid decisions while applying requested changes.
- Before `edit_file`, read `{path}` with `include_anchors=true` unless current anchors for the exact lines are already visible. Copy the current full `Anchor§line` values; reread when anchors are stale, missing, or no longer visible.
- Edit only `{path}`. The runtime rejects other paths and mixed-path edit batches.
- For refinement, after editing—or after verifying that the saved plan already satisfies the feedback—call `submit` with an empty object: `{{}}`. Do not pass `name`, `proposal`, or `delivery_plan`; the runtime reads the active file.
- For a side question that does not change requirements, design, or delivery stages, call `intermediate_answer` and leave the saved plan pending review."
    )
}

const TERMINAL_BEHAVIOR_PROMPT: &str = r"## TERMINAL BEHAVIOR
Every completed [PLAN] turn ends with exactly one terminal tool call:
- New plan: `submit` the structured `name`, `proposal`, and `delivery_plan` payload.
- Related saved-plan refinement: `submit {}` after any required anchored edit, or after confirming no edit is needed.
- New task with a saved plan in context: submit a new structured proposal; do not overwrite the old artifact.
- Side question with no plan change: `intermediate_answer`.
Do not finish with prose alone, call multiple terminal tools, or invoke more tools after the terminal call.";

#[cfg(test)]
mod tests {
    use super::{PlanPromptContext, PlanWorker};
    use mimir_tools::{PlanFileArtifact, ToolContext, ToolRuntimeState};

    #[test]
    fn plan_worker_renders_exact_section_order_without_mandatory_question_rounds() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());
        let section_identities = contract
            .lines()
            .filter(|line| line.starts_with("## ") || line.starts_with("### "))
            .collect::<Vec<_>>();

        assert_eq!(
            section_identities,
            vec![
                "### PLAN MODE",
                "## ROLE AND SCOPE",
                "## EVIDENCE-LED INVESTIGATION",
                "## ADAPTIVE CLARIFICATION",
                "## PROPOSAL AND REFINEMENT",
                "## NEW PLAN PROPOSAL",
                "## TERMINAL BEHAVIOR",
            ],
            "plan contract sections must retain their model-visible identities and order"
        );
        assert!(contract.contains("There are no mandatory question rounds"));
        assert!(!contract.contains("Round 1"));
        assert!(!contract.contains("Round 2"));
    }

    #[test]
    fn plan_worker_owns_existing_artifact_contract() {
        let context = PlanPromptContext {
            existing_plan_path: Some(".mimir/plans/change.md".to_string()),
        };
        let contract = PlanWorker::mode_contract(&context);

        assert!(contract.contains("## SAVED-PLAN REFINEMENT"));
        assert!(contract.contains("The active saved plan is `.mimir/plans/change.md`"));
        assert!(contract.contains("include_anchors=true"));
        assert!(contract.contains("current full `Anchor§line`"));
        assert!(contract.contains("call `submit` with an empty object: `{}`"));
        assert!(contract.contains("Do not pass `name`, `proposal`, or `delivery_plan`"));
        assert!(contract.contains("`intermediate_answer`"));
        assert!(!contract.contains("## NEW PLAN PROPOSAL"));
    }

    #[test]
    fn new_plan_contract_integrates_the_structured_submit_schema() {
        let prompt = PlanWorker::mode_contract(&PlanPromptContext::default());
        let base_submit = mimir_tools::Tool::contract(&mimir_tools::submit::SubmitTool);
        let submit = PlanWorker::tool_contract(base_submit.clone(), false);

        assert!(
            prompt.contains("Call `submit` with `name`, `proposal`, and `delivery_plan`"),
            "new-plan prompt must direct the model to the structured terminal tool"
        );
        assert_eq!(submit.name, mimir_tools::tool_names::SUBMIT);
        assert_eq!(
            submit.schema, base_submit.schema,
            "PlanWorker must preserve the complete model-visible submit schema for a new plan"
        );
        assert_eq!(submit.schema["required"], serde_json::json!(["proposal"]));
        assert_eq!(submit.schema["properties"]["proposal"]["type"], "array");
        assert_eq!(
            submit.schema["properties"]["delivery_plan"]["type"],
            "array"
        );
        assert!(PlanWorker::response_format().contains("submit a structured plan"));
        assert!(!prompt.contains("## SAVED-PLAN REFINEMENT"));
    }

    #[test]
    fn plan_scope_keeps_shell_visible_without_general_file_writes() {
        assert!(PlanWorker::tool_visible(
            &mimir_tools::shell::ShellTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            &mimir_tools::file_write::WriteFileTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            &mimir_tools::anchor_edit::EditFileTool,
            false
        ));
        assert!(PlanWorker::tool_visible(
            &mimir_tools::anchor_edit::EditFileTool,
            true
        ));
    }

    #[test]
    fn active_plan_guard_accepts_only_the_exact_normalized_path() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_id = "plan-session";
        let runtime = ToolRuntimeState::new();
        runtime.set_plan_file(PlanFileArtifact::new(
            temp.path().join(".mimir/plans/active.md"),
            Some("active".to_string()),
        ));
        let ctx = ToolContext {
            working_dir: temp.path().to_path_buf(),
            session_id: session_id.to_string(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            tool_call_id: None,
            invocation_id: None,

            session_mode: mimir_types::SessionMode::Plan,
            invocation_deadline: None,
            tool_runtime: runtime,
            extensions: mimir_tools::Extensions::default(),
        };
        let edit = mimir_tools::anchor_edit::EditFileTool;

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &edit,
                &serde_json::json!({
                    "files": [{"path": ".mimir/plans/../plans/active.md", "edits": []}]
                }),
            )
            .is_none()
        );
        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &edit,
                &serde_json::json!({
                    "files": [
                        {"path": ".mimir/plans/active.md", "edits": []},
                        {"path": "src/lib.rs", "edits": []}
                    ]
                }),
            )
            .is_some()
        );
    }

    #[test]
    fn plan_contract_keeps_lifecycle_and_brave_shell_semantics_explicit() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());

        assert!(contract.contains("`SessionPlanLifecycle` is the sole plan-status authority"));
        assert!(contract.contains("Shell is visible"));
        assert!(contract.contains("brave-by-default"));
        assert!(contract.contains("no command allowlist or mandatory confirmation round"));
        assert!(contract.contains("Project trust gates project resources, not shell execution"));
    }

    #[test]
    fn plan_contract_delegates_independent_work_and_integrates_results() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());

        for required in [
            "Work directly by default",
            "honor explicit delegation requests",
            "Plan-eligible workers",
            "context compression",
            "risk-justified independent review",
            "integration costs",
            "tightly coupled planning decisions",
            "Normally use no children",
            "substantial non-overlapping parent work",
            "do not launch merely to wait or invent filler",
            "this is not a speedup",
            "Integrate and verify every plan-affecting result",
            "Reuse workers for related follow-ups",
        ] {
            assert!(contract.contains(required), "missing {required}");
        }
        assert!(!contract.contains("Otherwise delegate substantial"));
        assert!(!contract.contains("including immediately after launching"));
        assert!(!contract.contains("strictly opt-in"));
    }

    #[test]
    fn plan_response_requires_one_terminal_tool() {
        let response_format = PlanWorker::response_format();

        assert!(response_format.contains("exactly one terminal tool"));
        assert!(response_format.contains("structured plan"));
        assert!(response_format.contains("submit `{}`"));
        assert!(response_format.contains("`intermediate_answer`"));
        assert!(response_format.contains("Do not emit a prose-only final answer"));
    }
}
