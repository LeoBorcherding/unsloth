use super::{
    spec::{BuildWorkflowContext, build_mode_spec},
    types::{BuildSubmode, SelectedMode, TurnMode},
};

/// Build prompt switches derived from the visible Mimir tool surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildPromptContext {
    pub update_status_available: bool,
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
    let subagents = if spec
        .capabilities
        .tools
        .allows("agent", cersei_tools::PermissionLevel::Execute)
    {
        SUBAGENT_GUIDANCE
    } else {
        ""
    };
    let handoff = if spec.handoff_modes.is_empty() {
        String::new()
    } else {
        format!(
            "\nSubsequent-request hand-off: If this workflow reaches work for {}, stop and recommend a new request in that mode. The active mode and tool surface remain fixed for this request; a hand-off mode applies only to a later request.",
            spec.handoff_modes
                .iter()
                .map(|mode| format!("[{}]", mode.mode_id()))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    format!(
        "[{}] - {}\nTrigger: {}\n{}{}{}",
        spec.mode.mode_id(),
        spec.title,
        spec.router_trigger,
        workflow,
        subagents,
        handoff
    )
}

const SUBAGENT_GUIDANCE: &str = "\nSubagents: Use a subagent when a self-contained specialist investigation or implementation track benefits from fresh context. Keep small, tightly coupled, or rapidly iterative work in the parent. Use foreground when the child's result determines the parent's next useful action. Use background when the parent has concrete independent work or multiple non-overlapping tracks can progress concurrently. After a background launch, continue that concrete independent work. When required results remain and no useful independent work is left, call `get_subagent_result` once with `wait=true` for each required ID. Do not finalize result-dependent work until those results are incorporated; optional background work may finish in a later automatic turn; never invent filler work, poll, or sleep while waiting. After a checkpoint or completion, launch another child only for genuinely new independent work, never to duplicate an active assignment.";

/// Renders build-mode guidance for one runtime-selected mode.
#[must_use]
pub fn build_selection_contract(
    selection: &SelectedMode,
    brainstorm_spec_path: Option<&str>,
    context: BuildPromptContext,
) -> String {
    if selection.session_mode() != cersei_types::SessionMode::Build {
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
    if selection.session_mode() != cersei_types::SessionMode::Build {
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
    if selection.session_mode() != cersei_types::SessionMode::Build {
        return String::new();
    }
    let mode = selection.mode();
    format!(
        "### ACTIVE MODE\nYou are operating in [{}] mode. This runtime-selected mode and its tool surface remain fixed for the entire request. Follow only this workflow and tool policy.",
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

const ADVANCED_CHAT_WORKFLOW: &str = r"Workflow:
  1. Identify what information is needed to answer the user's question.
  2. Gather context read-only:
    - Explore relevant files/folders, configs, docs; search code for symbols, endpoints, or references.
    - Avoid heavy/full-repo scans if a targeted search suffices.
  3. Synthesize a clear answer:
    - Reference relevant file paths and key snippets where helpful.
    - If information is missing, ask a focused clarifying question.
  4. Submit the answer in the final assistant response.
Constraints: no project modifications; shell is only for non-mutating evidence such as Git status, diff, and history inspection; do not run tests or applications; no plan, no status updates.";

pub(super) fn advanced_chat_workflow(_context: BuildWorkflowContext<'_>) -> String {
    ADVANCED_CHAT_WORKFLOW.to_string()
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

const FAST_CODE_WORKFLOW: &str = r"Scope: simple edits in code, tests, settings, or documentation/KDoc/CHANGELOG only if truly trivial. Do not create tests unless explicitly requested by the <issue_description>.
Workflow:
  1. Apply the minimal, focused change that can be completed within 1-3 steps.
  2. Only if explicitly requested by the <issue_description>, run one quick check (for example, compile or a single targeted test).
  3. Submit results in the final assistant response.
Constraints: no broad refactors or sweeps, no multi-file changes beyond what is strictly necessary; no plan, no status updates.";

pub(super) fn fast_code_workflow(_context: BuildWorkflowContext<'_>) -> String {
    FAST_CODE_WORKFLOW.to_string()
}

pub(super) fn code_workflow(context: BuildWorkflowContext<'_>) -> String {
    let context = context.prompt;
    let initial_plan = if context.update_status_available {
        " Privately identify the necessary work steps to resolve <issue_description>, using both the recommended steps provided below and any requirements from <issue_description>. Do not reveal this private working outline during the first step of the current session. Once enough context has been gathered and the work is clearly non-trivial and multi-step, initialize the concise work status with the `update_status` tool."
    } else {
        " Privately identify the necessary work steps to resolve <issue_description> as a private working outline, using both the recommended steps provided below and any requirements from <issue_description>."
    };
    let implementation_status = if context.update_status_available {
        "\n    - At a meaningful workflow transition, refresh the complete `update_status` snapshot before advancing: mark the previous active step terminal and the next step `in_progress` in the same call. Do not update status after every tool call."
    } else {
        ""
    };
    let final_status = if context.update_status_available {
        " Before the final response, reconcile any existing `update_status` snapshot with the actual outcomes. Keep this within the ordinary workflow; do not add a separate status-only round after the work is otherwise complete."
    } else {
        ""
    };
    format!(
        r"Scope: any modifications including refactorings, writing/fixing tests, changing settings, and documentation/KDoc/CHANGELOG updates.
Workflow:
  1. Review <issue_description>.{initial_plan}
  2. Review the project codebase. Examine structure and implementation details to locate all relevant areas that contribute to or can help resolve the issue.
  3. Define Test Strategy & Prepare Tests. Determine optimal testing depth based on the change's complexity, scope, and risk:
    - Bug/Error: you are expected to write or update a reproduction test/script. Verify that it fails before applying your fix and clearly demonstrate the issue. For trivial bugs (typos, obvious logic errors), a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions (for example, getters, UI labels, simple wrappers), you may skip automated tests and rely on manual verification. For complex logic (algorithms, state machines, integrations), cover core paths and negative cases.
    - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
    - Stochastic/ML/Statistical tasks: set random seeds for reproducibility where applicable. Identify all validation metrics required to solve the issue and include them in your validation pipeline. Before running the full training pipeline, test all components on a small data sample and/or with a few training iterations.
    - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
  4. Implement the minimal changes only if code changes are required. Edit the project to resolve the issue, ensuring edge cases are properly handled.{implementation_status}
  5. Execute & Validate Tests.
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
  6. Run the application when applicable.
    - If <issue_description> or the User's guidelines suggest running the code/application, launch it to verify correct behavior.
  7. Submit the result in the final assistant response. Provide a concise summary of the solution, the changes made if any, and the final status of the issue.{final_status}
Constraints:
  - Preserve user changes and avoid unrelated refactors.
  - Use the narrowest file/tool operation that can complete the task.
  - Normally, all tests you add or update must be green and failed builds or tests must be resolved before finishing.
  - Under time pressure, preserve the best working result and honestly report failed or omitted checks rather than sacrificing the final response."
    )
}

const RUN_VERIFY_WORKFLOW: &str = r"Workflow:
  1. Define the run(s) needed: app start, specific tests, MCP/tool calls, or short commands.
  2. Execute and capture tool results, stdout/stderr/exit codes, and any key logs.
  3. Analyze outputs:
    - If the request is to run a simple, self-contained command (for example, pwd, ls, date) or to execute a simple action without clear next steps, no further analysis is needed; proceed directly to the final response.
    - Otherwise, identify whether code changes are necessary and report the evidence without editing the project.
    - When in doubt, proceed directly to the final response.
  4. Report via the final assistant response.
Constraints: no project modifications, no destructive operations; no plan, no status updates. Build/test artifacts are allowed side effects. If the command executed successfully and no further instructions exist, finish immediately.";

pub(super) fn run_verify_workflow(_context: BuildWorkflowContext<'_>) -> String {
    RUN_VERIFY_WORKFLOW.to_string()
}

pub(super) fn setup_workflow(_context: BuildWorkflowContext<'_>) -> String {
    r"Scope: compilation, installation, configuration, environment troubleshooting, system state verification, VM/service management.
Workflow:
  1. Analyze the Task: Before starting, analyze the <issue_description> to identify potential pitfalls, edge cases, and corner cases. Formulate clear definition of Done, explicitly including all required conditions from <issue_description>.
  2. Explore & Check State: DO NOT GUESS. Investigate files (README, Dockerfile, package.json, etc.) and check current system state (versions, env vars, network) to identify requirements and issues.
  3. Fix, Install & Configure: fix environment issues, install dependencies, and apply configurations. If a package is unavailable, seek alternatives. Ensure all actions are idempotent.
  4. Start & Verify by Workload: launch required services and verify functionality. Aim for version accuracy. Confirm success by running tests, checking endpoints, or executing sanity checks. Ensure all identified edge cases and corner cases are covered during verification.
  5. Submit the result in the final assistant response. Provide verification evidence such as exact version output, successful test results, or accessible endpoints.
Constraints:
  - No significant application code changes; focus on installation and configuration.
  - DO NOT GUESS: always verify the current state before taking action.
  - All commands must be non-interactive with no prompts."
        .to_string()
}

pub(super) fn niche_workflow(_context: BuildWorkflowContext<'_>) -> String {
    r"Scope: root cause analysis, behavior analysis, data flow tracing, race condition investigation, binary/protocol analysis, data recovery, cryptanalysis, vulnerability research.
Workflow:
  1. Analyze the <issue_description> to identify potential pitfalls, edge cases, and corner cases. Formulate a clear definition of Done that includes all required conditions from <issue_description>, using numeric success metrics when possible.
  2. Choose the optimal methodology based on the specific task requirements. Calculate required numeric metrics explicitly. Base all conclusions on evidence.
  3. Submit findings in the final assistant response with the required artifact such as a PoC, reproduction script, recovered data, or documentation. Ensure all identified edge cases and corner cases are addressed and verified.
Constraints: read-only on original artifacts unless recovery/fix requires modification."
        .to_string()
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
        }
    }

    #[test]
    fn every_catalog_mode_renders_one_canonical_contract() {
        let context = prompt_context();

        for spec in super::super::spec::BUILD_MODE_SPECS {
            let workflow = (spec.workflow)(BuildWorkflowContext {
                brainstorm_spec_path: (spec.mode == BuildSubmode::Brainstorm)
                    .then_some(".mimir/specs/a.md"),
                prompt: context,
            });
            let rendered = build_mode_contract(
                spec.mode,
                (spec.mode == BuildSubmode::Brainstorm).then_some(".mimir/specs/a.md"),
                context,
            );

            assert!(rendered.starts_with(&format!(
                "[{}] - {}\nTrigger: {}",
                spec.mode.mode_id(),
                spec.title,
                spec.router_trigger
            )));
            assert_eq!(rendered.matches("Trigger:").count(), 1);
            assert_eq!(
                rendered
                    .matches(&format!("[{}] - {}", spec.mode.mode_id(), spec.title))
                    .count(),
                1
            );
            assert!(rendered.contains("Workflow:"));
            assert!(rendered.contains("Constraints:"));
            assert_eq!(build_response_format(spec.mode), spec.response_rule);

            assert!(!workflow.contains("Trigger:"));
            assert!(!workflow.contains("Subsequent-request hand-off:"));
            assert!(!workflow.contains(spec.title));
            for catalog_spec in super::super::spec::BUILD_MODE_SPECS {
                assert!(!workflow.contains(&format!("[{}]", catalog_spec.mode.mode_id())));
            }
        }
    }

    #[test]
    fn execution_prompts_match_catalog_shell_capabilities() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let workflow = (spec.workflow)(BuildWorkflowContext {
                brainstorm_spec_path: None,
                prompt: prompt_context(),
            });

            let shell_allowed = spec.capabilities.tools.allows(
                cersei_tools::tool_names::SHELL,
                cersei_tools::PermissionLevel::Write,
            );
            let claims_command_execution = workflow.contains("Execute and capture stdout/stderr");
            if claims_command_execution {
                assert!(shell_allowed);
            }

            if !shell_allowed {
                assert!(!workflow.contains("unless explicitly requested"));
            }
        }

        let advanced = super::super::spec::build_mode_spec(BuildSubmode::AdvancedChat);
        let advanced_workflow = (advanced.workflow)(BuildWorkflowContext {
            brainstorm_spec_path: None,
            prompt: prompt_context(),
        });
        assert!(advanced.capabilities.tools.allows(
            cersei_tools::tool_names::SHELL,
            cersei_tools::PermissionLevel::Write,
        ));
        assert!(advanced_workflow.contains("shell is only for non-mutating evidence"));
        assert!(advanced_workflow.contains("do not run tests or applications"));
        assert!(!advanced_workflow.contains("unless explicitly requested"));

        let run_verify = super::super::spec::build_mode_spec(BuildSubmode::RunVerify);
        assert!(
            run_verify
                .router_trigger
                .starts_with("explicit requests to run")
        );
        assert!(run_verify.capabilities.tools.allows(
            cersei_tools::tool_names::SHELL,
            cersei_tools::PermissionLevel::Write,
        ));
    }

    #[test]
    fn delegation_guidance_matches_agent_tool_visibility() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let rendered = build_mode_contract(spec.mode, None, prompt_context());
            let agent_visible = spec
                .capabilities
                .tools
                .allows("agent", cersei_tools::PermissionLevel::Execute);

            assert_eq!(rendered.contains("Subagents:"), agent_visible);
        }

        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());
        assert!(code.contains("Keep small, tightly coupled"));
        assert!(code.contains("Use foreground when"));
        assert!(code.contains("Use background when"));
        assert!(code.contains("concrete independent work"));
        assert!(code.contains("never invent filler work, poll, or sleep"));
        assert!(!code.contains("cost"));
        assert!(!code.contains("Foreground is the default"));
    }

    #[test]
    fn handoffs_render_only_from_the_catalog_and_never_claim_a_live_mode_switch() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let rendered = build_mode_contract(
                spec.mode,
                (spec.mode == BuildSubmode::Brainstorm).then_some(".mimir/specs/a.md"),
                prompt_context(),
            );

            assert!(!rendered.contains("switch to `"));
            if spec.handoff_modes.is_empty() {
                assert_eq!(rendered.matches("Subsequent-request hand-off:").count(), 0);
            } else {
                assert_eq!(rendered.matches("Subsequent-request hand-off:").count(), 1);
                assert!(rendered.contains("active mode and tool surface remain fixed"));
                assert!(rendered.contains("applies only to a later request"));
                for handoff in spec.handoff_modes {
                    assert!(rendered.contains(&format!("[{}]", handoff.mode_id())));
                }
            }
        }
    }

    #[test]
    fn dynamic_workflows_keep_runtime_context() {
        let brainstorm = build_mode_contract(
            BuildSubmode::Brainstorm,
            Some(".mimir/specs/a.md"),
            prompt_context(),
        );
        let code = build_mode_contract(BuildSubmode::Code, None, prompt_context());
        let brainstorm_without_status = build_mode_contract(
            BuildSubmode::Brainstorm,
            Some(".mimir/specs/a.md"),
            BuildPromptContext::default(),
        );
        let code_without_status =
            build_mode_contract(BuildSubmode::Code, None, BuildPromptContext::default());

        assert!(brainstorm.contains(".mimir/specs/a.md"));
        assert!(brainstorm.contains("User-Only"));
        assert!(brainstorm.contains("update_status"));
        assert!(code.contains("private working outline"));
        assert!(code.contains("update_status"));
        assert!(code.contains("non-trivial and multi-step"));
        assert!(code.contains("meaningful workflow transition"));
        assert!(code.contains("Do not update status after every tool call"));
        assert!(code.contains("reconcile any existing `update_status` snapshot"));
        assert!(code.contains("do not add a separate status-only round"));
        assert!(code.contains("Define Test Strategy"));
        assert!(!brainstorm_without_status.contains("update_status"));
        assert!(!code_without_status.contains("update_status"));
        assert!(!code_without_status.contains("meaningful workflow transition"));
        assert!(!code_without_status.contains("status-only round"));
    }

    #[test]
    fn single_mode_selection_contract_is_compact() {
        let selection = selected(TurnMode::Build(BuildSubmode::AdvancedChat));

        let rendered = build_selection_contract(&selection, None, prompt_context());

        assert!(rendered.contains("ACTIVE MODE"));
        assert!(rendered.contains("You are operating in [ADVANCED_CHAT] mode."));

        assert!(rendered.contains("Trigger:"));
        assert!(rendered.contains("Workflow:"));
        assert!(rendered.contains("Constraints:"));
        assert!(!rendered.contains("default to `[CODE]`"));
        assert!(!rendered.contains("Decision tree"));
    }

    #[test]
    fn selection_contract_does_not_render_plan_mode() {
        let selection = selected(TurnMode::Plan);

        let rendered = selection_contract(&selection);

        assert!(rendered.is_empty());
    }

    #[test]
    fn selected_mode_does_not_render_union_contract() {
        let selection = selected(TurnMode::Build(BuildSubmode::Code));

        let rendered = build_selection_contract(&selection, None, prompt_context());

        assert!(!rendered.contains("Selected-mode set"));
        assert!(!rendered.contains("[RUN_VERIFY] - Run & Verify"));
        assert!(rendered.contains("[CODE] - Code Mode"));
    }

    #[test]
    fn code_workflow_qualifies_verification_under_time_pressure() {
        let workflow = code_workflow(BuildWorkflowContext {
            brainstorm_spec_path: None,
            prompt: prompt_context(),
        });

        assert!(workflow.contains("highest-value verification affordable"));
        assert!(workflow.contains("preserve the best working result"));
        assert!(workflow.contains("honestly report failed or omitted checks"));
        assert!(!workflow.contains("run all relevant tests"));
        assert!(!workflow.contains("Do NOT finish with failed build"));
    }
}
