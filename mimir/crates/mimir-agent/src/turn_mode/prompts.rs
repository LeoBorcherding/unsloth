use mimir_types::{BuildSubmode, SelectedMode, TurnMode};

use super::spec::{BuildWorkflowContext, build_mode_spec};

/// Build prompt switches derived from the visible Mimir tool surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildPromptContext {
    pub update_status_available: bool,
    pub subagents_available: bool,
}

/// Returns the selected Build submode contract.
#[must_use]
pub fn build_mode_contract(
    submode: BuildSubmode,
    brainstorm_spec_path: Option<&str>,
    context: BuildPromptContext,
) -> String {
    let spec = build_mode_spec(submode);
    let workflow = (spec.workflow)(BuildWorkflowContext {
        brainstorm_spec_path,
        prompt: context,
    });
    let subagents = if context.subagents_available {
        SUBAGENT_GUIDANCE
    } else {
        ""
    };
    format!(
        "[{}] - {}\nTrigger: {}\n{}{}",
        spec.mode.mode_id(),
        spec.title,
        spec.router_trigger,
        workflow,
        subagents,
    )
}

const SUBAGENT_GUIDANCE: &str = "\nSubagents: Honor explicit delegation requests early. Otherwise delegate substantial independent research, reviews, or implementation slices with clearly separate ownership. Keep small tasks and tightly coupled implementation decisions with one agent; prefer one or two useful children within the configured concurrency limit. Give each child a concrete objective, relevant context, scope, and expected result. Do not duplicate queued/running ownership. Continue useful independent work when available; otherwise wait for the required result, including immediately after launching independent reviews. Do not substitute polling, sleeps, or a premature final answer. The parent owns integration and verification of every required result. Reuse the same worker for related follow-ups: steer queued/running workers, continue terminal workers, or replace a terminal worker when its approach needs to change.";

/// Renders build-mode guidance for one runtime-selected mode.
#[must_use]
pub fn build_selection_contract(
    selection: &SelectedMode,
    brainstorm_spec_path: Option<&str>,
    context: BuildPromptContext,
) -> String {
    if selection.session_mode() != mimir_types::SessionMode::Build {
        return String::new();
    }
    let mut text = selection_contract(selection);
    let workflow = build_interaction_modes_contract(selection, brainstorm_spec_path, context);
    if !workflow.is_empty() {
        text.push_str("\n\n");
        text.push_str(&workflow);
    }
    text
}

/// Renders Build interaction-mode workflow details.
#[must_use]
pub fn build_interaction_modes_contract(
    selection: &SelectedMode,
    brainstorm_spec_path: Option<&str>,
    context: BuildPromptContext,
) -> String {
    if selection.session_mode() != mimir_types::SessionMode::Build {
        return String::new();
    }
    let TurnMode::Build(submode) = selection.mode() else {
        return String::new();
    };
    format!(
        "### MODE WORKFLOW\n{}",
        build_mode_contract(submode, brainstorm_spec_path, context)
    )
}

/// Renders mode-selection guidance for Build-mode selections.
#[must_use]
pub fn selection_contract(selection: &SelectedMode) -> String {
    if selection.session_mode() != mimir_types::SessionMode::Build {
        return String::new();
    }
    let mode = selection.mode();
    format!(
        "### ACTIVE MODE\nYou are operating in [{}] mode. The selected Build workflow is advisory and applies only to the current run; it may change after the next user update. Use judgment to complete the request, and use any tools actually visible to you when they help. Tool availability is independent of this workflow.",
        mode.mode_id()
    )
}

/// Returns response-format guidance for the selected Build submode.
#[must_use]
pub fn build_response_format(submode: BuildSubmode) -> &'static str {
    build_mode_spec(submode).response_rule
}

const CHAT_WORKFLOW: &str = r"Workflow:
  1. Immediately answer in the final assistant response.
Constraints: do not inspect or modify the project, do not start any workflow, no plan, no status updates.";

pub(super) fn chat_workflow(_context: BuildWorkflowContext<'_>) -> String {
    CHAT_WORKFLOW.to_string()
}

const INVESTIGATE_WORKFLOW: &str = r"Workflow:
  1. Identify what information is needed to answer the user's question.
  2. Gather targeted evidence from files, documentation, commands, tests, or specialist analysis as useful; do not guess.
  3. For forensic, recovery, security, or other specialized work, choose an evidence-based methodology and quantify success criteria when useful.
  4. Synthesize a clear answer with relevant paths, outputs, limits, and remaining uncertainty.
  5. Submit the answer in the final assistant response.
Constraints: investigation and explanation are the default goal; do not modify project files unless the effective request requires it.";

pub(super) fn investigate_workflow(_context: BuildWorkflowContext<'_>) -> String {
    INVESTIGATE_WORKFLOW.to_string()
}

pub(super) fn brainstorm_workflow(context: BuildWorkflowContext<'_>) -> String {
    let spec_path = context.brainstorm_spec_path;
    let context = context.prompt;
    let path = spec_path.unwrap_or("<cwd>/.mimir/specs/<session-id>-spec-<slug>.md");
    let status_text = if context.update_status_available {
        " Use update_status to show the block plan and current block."
    } else {
        ""
    };
    let refresh_text = if context.update_status_available {
        "\n      - Refresh update_status with the completed block and next block."
    } else {
        ""
    };
    format!(
        r"Scope: collaboratively generate a detailed technical specification (Spec) file based on user decisions and agent research.
Spec file: `{path}`
Workflow:
  1. Analyze the <issue_description> to identify all unknowns, ambiguities, and key decision points. Classify them:
    - `User-Only` Questions: Key decisions, preferences, non-standard logic.
    - `Researchable` Questions: Technical details that derive from `User-Only` decisions.
  2. If `User-Only` questions exist, choose engagement strategy based on the user's apparent availability:
    - If the user indicates a clear intent for extended dialogue (planning/discussion request): analyze the project context before asking questions.
    - Otherwise: Immediately confirm user availability via `ask_user`. Use this exact prompt text without changes: `I have clarifying questions. \n1. Are you ready to answer now? \n2. Do you want to review the final Spec before implementation?`
  3. If the user is not ready to answer questions, stop and summarize the open decisions without modifying project files. If there are no `User-Only` questions, continue and create the Spec from the available information.
  4. Determine a filename for the Spec and use it to save the Spec at the exact Spec file path above.
  5. Group all `User-Only` questions into logical, high-level topics/blocks (for example, `Block 1: General`, `Block 2: Auth`). Present this structure of required questions to the user as the plan.{status_text}
  6. Process each block sequentially in a loop:
    - Present all `User-Only` questions for the current block together. Use one `ask_user` call per block with one to three structured questions. Include compact pros/cons and a recommendation in each option description, with the recommended option first.
    - Once the user provides answers for the block, immediately resolve related `Researchable` questions for that block via docs, project, or web search.
    - Synthesize the user's answers and your research findings into a formatted section for the Spec.
    - Update the Spec file with the synthesized content for this block.{refresh_text}
  7. After all blocks are processed and saved, if the user requested final Spec review, ask the User to review the completed file using `ask_user`. If the User requests changes, update the Spec and reconfirm the updated version.
  8. Finish after the Spec is complete and saved; do not implement it in this request.
Spec content: goal, success criteria, non-goals, decisions made, research findings, implementation outline, test/verification plan, risks, and any remaining open questions.
Constraints: read-only except creating and modifying the new Spec file; do not modify other project files; do not run tests."
    )
}

pub(super) fn code_workflow(context: BuildWorkflowContext<'_>) -> String {
    let context = context.prompt;
    let initial_plan = if context.update_status_available {
        " Privately identify the necessary work steps to resolve <issue_description>, using both the recommended steps provided below and any requirements from <issue_description>. Do not reveal this private working outline during the first step of the current session. Once enough context has been gathered and the work is clearly non-trivial and multi-step, initialize the concise work status with the `update_status` tool."
    } else {
        " Privately identify the necessary work steps to resolve <issue_description> as a private working outline, using both the recommended steps provided below and any requirements from <issue_description>."
    };
    let implementation_status = if context.update_status_available {
        "\n    - Refresh the complete `update_status` snapshot only at a meaningful turning point: after finding the cause, completing a coherent chunk, or changing direction. Summarize the concrete outcome, then state the next action and why. For ordinary direct work, one item is normally `in_progress`; mark it terminal and start the next item in the same snapshot. Use multiple active items only while authorized independent workstreams are actually concurrent, and keep queued or blocked work pending. Do not mirror every subagent/tool call into status. Do not post routine progress such as ‘still looking’ or update after every tool call."
    } else {
        ""
    };
    let final_status = if context.update_status_available {
        " Before the final response, reconcile any existing `update_status` snapshot with the actual outcomes. Keep this within the ordinary workflow; do not add a separate status-only round after the work is otherwise complete."
    } else {
        ""
    };
    format!(
        r"Scope: any modifications including trivial edits, refactorings, writing/fixing tests, setup/configuration, and documentation/KDoc/CHANGELOG updates. For an obviously trivial change, apply the smallest focused edit and use proportionate verification rather than expanding the workflow.
Workflow:
  1. Review <issue_description>.{initial_plan}
  2. Review the project codebase. Examine structure and implementation details to locate all relevant areas that contribute to or can help resolve the issue.
  3. For setup, installation, or environment work, inspect current state rather than guessing; keep commands non-interactive and changes idempotent, then verify with the actual workload.
  4. For specialized implementation work, choose an evidence-based methodology, define measurable success where useful, and preserve original artifacts unless changes are required.
  5. Define Test Strategy & Prepare Tests. Determine optimal testing depth based on the change's complexity, scope, and risk:
    - Bug/Error: you are expected to write or update a reproduction test/script. Verify that it fails before applying your fix and clearly demonstrate the issue. For trivial bugs (typos, obvious logic errors), a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions (for example, getters, UI labels, simple wrappers), you may skip automated tests and rely on manual verification. For complex logic (algorithms, state machines, integrations), cover core paths and negative cases.
    - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
    - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
  6. Implement the minimal changes only if code changes are required. Edit the project to resolve the issue, ensuring edge cases are properly handled.{implementation_status}
  7. Execute & Validate Tests.
    - If a reproducer script was created, execute it again after your fix to confirm that <issue_description> is resolved.
    - For trivial changes, running the directly affected test file(s) may suffice.
    - For non-trivial code changes, ensure both production and test code compile. Fix compilation errors before executing tests.
    - For moderate changes, run scoped tests for changed modules and directly dependent modules.
    - For complex or high-risk changes, run the highest-value verification affordable in the available time, prioritizing affected areas and direct dependents.
    - Never simulate test execution in your head.
    - Analyze test failures. By default, assume failures are caused by your changes and make a genuine attempt to fix them.
    - If you are stuck on test failures after 3 genuine fix attempts, document what you tried and ask the user before proceeding.
    - NEVER bypass or weaken failed tests by:
      - Using fake stubs or mock implementations to hide issues.
      - Deleting, commenting out, or marking tests as @Ignored/@Disabled.
      - Reducing assertions or weakening test conditions to force pass.
      - Using skip flags (for example, -DskipTests, --testPathIgnorePatterns).
  8. Run the application when applicable.
    - If <issue_description> or the User's guidelines suggest running the code/application, launch it to verify correct behavior.
  9. Submit the result in the final assistant response. Provide a concise, outcome-focused summary in this order when applicable: the result; the important changes and why; verification performed; then incomplete work, known limitations, blockers, or follow-ups. Omit parts that do not apply.{final_status}
Constraints:
  - Preserve user changes and avoid unrelated refactors.
  - Use the narrowest file/tool operation that can complete the task.
  - Match the surrounding module's naming, imports, layout, comments, and file-naming conventions rather than introducing a parallel style.
  - Normally, all tests you add or update must be green and failed builds or tests must be resolved before finishing.
  - Under time pressure, preserve the best working result and honestly report failed or omitted checks rather than sacrificing the final response."
    )
}

const RUN_VERIFY_WORKFLOW: &str = r"Workflow:
  1. Define the run(s) needed: app start, specific tests, MCP/tool calls, or short commands.
  2. Execute and capture tool results, stdout/stderr/exit codes, and key logs.
  3. Analyze outputs and perform any directly requested follow-up; prefer reporting evidence over unrelated source changes.
  4. Report via the final assistant response.
Constraints: avoid destructive operations. Build/test artifacts are allowed side effects. If the command succeeded and no further instructions exist, finish immediately.";

pub(super) fn run_verify_workflow(_context: BuildWorkflowContext<'_>) -> String {
    RUN_VERIFY_WORKFLOW.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(mode: TurnMode) -> SelectedMode {
        SelectedMode::new(mode, crate::turn_mode::ModeSelectionOrigin::Requested)
    }

    fn prompt_context() -> BuildPromptContext {
        BuildPromptContext {
            update_status_available: true,
            subagents_available: true,
        }
    }

    #[test]
    fn every_catalog_workflow_renders_an_advisory_contract() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let rendered = build_mode_contract(
                spec.mode,
                (spec.mode == BuildSubmode::Brainstorm).then_some(".mimir/specs/a.md"),
                prompt_context(),
            );
            assert!(rendered.starts_with(&format!(
                "[{}] - {}\nTrigger: {}",
                spec.mode.mode_id(),
                spec.title,
                spec.router_trigger
            )));
            assert!(rendered.contains("Workflow:"));
            assert!(rendered.contains("Constraints:"));
            assert!(rendered.contains("Subagents:"));
        }
        let selection = selected(TurnMode::Build(BuildSubmode::Investigate));
        let rendered = build_selection_contract(&selection, None, prompt_context());
        assert!(rendered.contains("selected Build workflow is advisory"));
        assert!(rendered.contains("Tool availability is independent"));
    }

    #[test]
    fn subagent_and_status_guidance_follow_visible_tool_context() {
        let without_tools = BuildPromptContext::default();
        let investigate = build_mode_contract(BuildSubmode::Investigate, None, without_tools);
        let code = build_mode_contract(BuildSubmode::Code, None, without_tools);
        assert!(!investigate.contains("Subagents:"));
        assert!(!code.contains("update_status"));

        let investigate = build_mode_contract(BuildSubmode::Investigate, None, prompt_context());
        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());
        assert!(investigate.contains("Subagents:"));
        assert!(investigate.contains("Honor explicit delegation requests early"));
        assert!(investigate.contains("substantial independent research"));
        assert!(investigate.contains("tightly coupled implementation decisions"));
        assert!(investigate.contains("prefer one or two useful children"));
        assert!(investigate.contains("including immediately after launching independent reviews"));
        assert!(investigate.contains("integration and verification"));
        assert!(investigate.contains("Reuse the same worker"));
        assert!(!investigate.contains("strictly opt-in"));
        assert!(!investigate.contains("clear leverage"));
        assert!(!investigate.contains("substantial independent parallel work"));
        assert!(code.contains("update_status"));
    }

    #[test]
    fn brainstorm_spec_only_guidance_is_prompt_only() {
        let brainstorm = build_mode_contract(
            BuildSubmode::Brainstorm,
            Some(".mimir/specs/a.md"),
            prompt_context(),
        );
        assert!(brainstorm.contains("read-only except creating and modifying the new Spec file"));
        assert!(brainstorm.contains(".mimir/specs/a.md"));
    }

    #[test]
    fn folded_workflows_keep_useful_setup_trivial_and_specialist_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());
        let investigate = build_mode_contract(BuildSubmode::Investigate, None, prompt_context());
        assert!(code.contains("obviously trivial change"));
        assert!(code.contains("setup, installation, or environment work"));
        assert!(code.contains("specialized implementation work"));
        assert!(investigate.contains("forensic, recovery, security"));
    }

    #[test]
    fn code_prompt_uses_turning_point_status_and_surrounding_style_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());

        assert!(code.contains("only at a meaningful turning point"));
        assert!(code.contains("Summarize the concrete outcome"));
        assert!(code.contains("state the next action and why"));
        assert!(code.contains("Do not post routine progress"));
        assert!(code.contains("surrounding module's naming, imports, layout, comments"));
        assert!(code.contains("file-naming conventions"));
    }

    #[test]
    fn code_prompt_uses_outcome_focused_final_response_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());

        assert!(code.contains("concise, outcome-focused summary"));
        assert!(code.contains("the important changes and why"));
        assert!(code.contains("verification performed"));
        assert!(code.contains("incomplete work, known limitations, blockers, or follow-ups"));
        assert!(code.contains("Omit parts that do not apply"));
    }

    #[test]
    fn build_prompts_avoid_unowned_protocols_or_modes() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let rendered = build_mode_contract(
                spec.mode,
                (spec.mode == BuildSubmode::Brainstorm).then_some(".mimir/specs/a.md"),
                prompt_context(),
            );
            for rejected in [
                "<UPDATE>",
                "<PREVIOUS_STEP>",
                "<PLAN>",
                "<EXTERNAL>",
                "<COMMAND>",
                "[CHECK]",
                "[FAST_CODE]",
                "[SETUP]",
                "[NICHE]",
            ] {
                assert!(
                    !rendered.contains(rejected),
                    "unexpected unowned protocol: {rejected}"
                );
            }
        }
    }
}
