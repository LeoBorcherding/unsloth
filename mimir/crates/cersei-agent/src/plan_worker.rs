//! Dedicated planning worker policy.
//!
//! The main runner still owns streaming and tool execution, while this module
//! owns the plan-mode state machine decisions that are different from build
//! mode.

use std::fmt::Write as _;

use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolContract};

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
        "Use the tool-calling interface for Plan tools. End every completed [PLAN] turn with exactly one terminal tool: submit a structured plan for a new plan, submit `{}` for an active saved plan, or call `intermediate_answer` for a side question that leaves the plan unchanged. Do not emit a prose-only final answer or continue after the terminal tool."
    }

    pub(crate) fn tool_visible(tool: &dyn Tool, has_existing_plan: bool) -> bool {
        if !tool.is_available() {
            return false;
        }

        let active_plan_edit =
            has_existing_plan && tool.name() == cersei_tools::tool_names::EDIT_FILE;
        let permitted_level = match tool.permission_level() {
            PermissionLevel::Write => active_plan_edit,
            PermissionLevel::None | PermissionLevel::ReadOnly | PermissionLevel::Execute => true,
        };
        tool.name() != cersei_tools::tool_names::UPDATE_STATUS && permitted_level
    }
    pub(crate) fn tool_contract(contract: ToolContract, has_existing_plan: bool) -> ToolContract {
        if has_existing_plan && contract.name == cersei_tools::tool_names::SUBMIT {
            cersei_tools::submit::existing_plan_contract(contract)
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
        if ctx.session_mode != cersei_types::SessionMode::Plan {
            return None;
        }
        if tool.name() == cersei_tools::tool_names::UPDATE_STATUS {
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
    if tool_name != cersei_tools::tool_names::EDIT_FILE {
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
    let expected = cersei_tools::tool_primitives::fs::resolve_path(expected_path, working_dir);
    paths
        .into_iter()
        .all(|path| cersei_tools::tool_primitives::fs::resolve_path(path, working_dir) == expected)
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
- Direct planner investigation is the default. Delegation is an escalation: delegate only a substantial read-only investigation when expected leverage clearly outweighs fresh-context cold-start, repeated discovery, coordination latency, and integration cost. Valid leverage comes from broad or high-volume investigation whose noisy intermediate output can be compressed, independent investigation that can run concurrently, or specialist instructions or tool restrictions that materially improve the outcome. Being self-contained, multi-step, or matched by an agent description is not sufficient; keep targeted lookups and work requiring shared evolving context in the planner. Use foreground only when a substantial delegated investigation clears this leverage gate and determines the next planning step. Use background only while substantial concrete non-overlapping investigation remains; do not launch a background child merely to wait for it. After a successful background launch, the queued or running child exclusively owns its stated assignment: do not perform it directly or redelegate overlapping work, and continue only concrete non-overlapping investigation. If that work later runs out, one dependency-boundary `get_subagent_result` call with `wait=true` is allowed. If the child fails or is stopped, you may take over or redelegate its assignment; after completion, you may integrate its result and verify its findings. Retrieve and incorporate every plan-affecting result before `submit`; never submit while a plan-affecting assignment is still active, and never poll or sleep while waiting.
- Ground the plan in concrete paths, symbols, contracts, and project conventions. If the requested behavior already exists, plan only the remaining delta.

## ADAPTIVE CLARIFICATION
Use `ask_user` only for decisions that materially affect scope or design and cannot be resolved from the request or repository evidence.
- There are no mandatory question rounds. If the evidence supports a reasonable plan, proceed without asking.
- Prefer concrete choices with the best default first. When structural alternatives genuinely need user selection, compare them with compact Mermaid diagrams.

## PROPOSAL AND REFINEMENT
Keep the plan proportional, internally consistent, and free of unresolved questions.
- Use compact proposal sections such as Requirements, Technical Design, and Testing only when they add value.
- Describe ordered, executable delivery stages as meaningful implementation milestones. Include affected files/components, key decisions, and relevant verification; fold testing into the stage it validates instead of adding a generic final testing stage.
- Preserve explicit user constraints and valid saved-plan decisions. Do not add implementation work that the evidence does not justify.";

const NEW_PLAN_PROMPT: &str = r"## NEW PLAN PROPOSAL
No saved plan artifact is active.
- Call `submit` with `name`, `proposal`, and `delivery_plan`. Use a short kebab-case name, a list of Markdown proposal tabs, and a separate ordered list of stage objects with `name` and `description`.
- Do not put Delivery Plan content in a proposal tab. Submit only after the plan is grounded in repository evidence.";

fn existing_plan_prompt(path: &str) -> String {
    format!(
        r"## SAVED-PLAN REFINEMENT
The active saved plan is `{path}`. This exact path is the only writable artifact in [PLAN].
- Treat the visible user turn as feedback on this plan unless it is clearly a side question. Preserve valid decisions while applying requested changes.
- Before `edit_file`, read `{path}` with `include_anchors=true` unless current anchors for the exact lines are already visible. Copy the current full `Anchor§line` values; reread when anchors are stale, missing, or no longer visible.
- Edit only `{path}`. The runtime rejects other paths and mixed-path edit batches.
- After editing—or after verifying that the saved plan already satisfies the feedback—call `submit` with an empty object: `{{}}`. Do not pass `name`, `proposal`, or `delivery_plan`; the runtime reads the active file.
- For a side question that does not change requirements, design, or delivery stages, call `intermediate_answer` and leave the saved plan pending review."
    )
}

const TERMINAL_BEHAVIOR_PROMPT: &str = r"## TERMINAL BEHAVIOR
Every completed [PLAN] turn ends with exactly one terminal tool call:
- New plan: `submit` the structured `name`, `proposal`, and `delivery_plan` payload.
- Active saved plan: `submit {}` after any required anchored edit, or after confirming no edit is needed.
- Side question with no plan change: `intermediate_answer`.
Do not finish with prose alone, call multiple terminal tools, or invoke more tools after the terminal call.";

#[cfg(test)]
mod tests {
    use super::{PlanPromptContext, PlanWorker};
    use cersei_tools::{PlanFileArtifact, ToolContext, ToolRuntimeState};

    #[test]
    fn plan_worker_renders_canonical_blocks_without_mandatory_question_rounds() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());
        let role = contract.find("## ROLE AND SCOPE").expect("role block");
        let investigation = contract
            .find("## EVIDENCE-LED INVESTIGATION")
            .expect("investigation block");
        let clarification = contract
            .find("## ADAPTIVE CLARIFICATION")
            .expect("clarification block");
        let proposal = contract
            .find("## PROPOSAL AND REFINEMENT")
            .expect("proposal block");
        let terminal = contract
            .find("## TERMINAL BEHAVIOR")
            .expect("terminal block");

        assert!(role < investigation);
        assert!(investigation < clarification);
        assert!(clarification < proposal);
        assert!(proposal < terminal);
        assert!(contract.contains("You are operating in [PLAN] mode."));
        assert!(contract.contains("There are no mandatory question rounds"));
        assert!(!contract.contains("Round 1"));
        assert!(!contract.contains("Round 2"));
        assert!(!contract.contains("<UPDATE>"));
        assert!(!contract.contains("<COMMAND>"));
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
    fn new_plan_contract_uses_structured_submit() {
        let contract = PlanWorker::mode_contract(&PlanPromptContext::default());

        assert!(contract.contains("## NEW PLAN PROPOSAL"));
        assert!(contract.contains("Direct planner investigation is the default"));
        assert!(contract.contains("Delegation is an escalation"));
        assert!(contract.contains("Being self-contained, multi-step"));
        assert!(contract.contains("do not launch a background child merely to wait"));
        assert!(
            contract.contains("queued or running child exclusively owns its stated assignment")
        );
        assert!(contract.contains("do not perform it directly or redelegate overlapping work"));
        assert!(contract.contains("continue only concrete non-overlapping investigation"));
        assert!(contract.contains("one dependency-boundary `get_subagent_result` call"));
        assert!(contract.contains("child fails or is stopped"));
        assert!(contract.contains("integrate its result and verify its findings"));
        assert!(contract.contains("Retrieve and incorporate every plan-affecting result"));
        assert!(
            contract.contains("never submit while a plan-affecting assignment is still active")
        );
        assert!(contract.contains("Call `submit` with `name`, `proposal`, and `delivery_plan`"));
        assert!(contract.contains("separate ordered list of stage objects"));
        assert!(!contract.contains("## SAVED-PLAN REFINEMENT"));
    }

    #[test]
    fn plan_scope_keeps_shell_visible_without_general_file_writes() {
        assert!(PlanWorker::tool_visible(
            &cersei_tools::shell::ShellTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            &cersei_tools::file_create::CreateFileTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            &cersei_tools::anchor_edit::EditFileTool,
            false
        ));
        assert!(PlanWorker::tool_visible(
            &cersei_tools::anchor_edit::EditFileTool,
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

            session_mode: cersei_types::SessionMode::Plan,
            invocation_deadline: None,
            tool_runtime: runtime,
            extensions: cersei_tools::Extensions::default(),
        };
        let edit = cersei_tools::anchor_edit::EditFileTool;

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
    fn plan_response_requires_one_terminal_tool() {
        let response_format = PlanWorker::response_format();

        assert!(response_format.contains("exactly one terminal tool"));
        assert!(response_format.contains("structured plan"));
        assert!(response_format.contains("submit `{}`"));
        assert!(response_format.contains("`intermediate_answer`"));
        assert!(response_format.contains("Do not emit a prose-only final answer"));
    }
}
