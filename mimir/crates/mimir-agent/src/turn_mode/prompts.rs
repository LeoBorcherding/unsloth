use mimir_types::{BuildSubmode, SelectedMode, TurnMode};

use super::spec::build_mode_spec;

/// Build prompt switches derived from the visible Mimir tool surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildPromptContext {
    pub update_status_available: bool,
    pub subagents_available: bool,
}

/// Returns the selected Build submode contract.
#[must_use]
pub fn build_mode_contract(submode: BuildSubmode, context: BuildPromptContext) -> String {
    let spec = build_mode_spec(submode);
    let workflow = (spec.workflow)(context);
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

const SUBAGENT_GUIDANCE: &str = "\nSubagents: Work directly by default; honor explicit delegation requests. Otherwise delegate only when concrete parallel progress, context compression of broad investigation, genuine specialization, or risk-justified independent review outweighs startup, context-transfer, coordination, and integration costs. Complexity or an available agent alone is not sufficient. Keep focused find/edit/test loops, sequential debugging, and tightly coupled shared-context work in the parent. Normally use no children; when justified, start with one or two within the concurrency limit. Before background launch, identify substantial non-overlapping parent work that can proceed without the result; do not launch merely to wait or invent filler. Without useful overlap, work directly unless a specific context, specialist, or review benefit justifies foreground delegation; this is not a speedup. Give each child a bounded scope, necessary context, expected result, and verification criteria. Do not duplicate queued/running ownership. Once real independent work is exhausted, wait once for required results rather than poll, sleep, or finish prematurely. The parent owns integration and verification. Reuse workers for related follow-ups: steer active workers, continue terminal workers, or replace a terminal worker for a different approach.";

/// Renders build-mode guidance for one runtime-selected mode.
#[must_use]
pub fn build_selection_contract(selection: &SelectedMode, context: BuildPromptContext) -> String {
    if selection.session_mode() != mimir_types::SessionMode::Build {
        return String::new();
    }
    let mut text = selection_contract(selection);
    let workflow = build_interaction_modes_contract(selection, context);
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
        build_mode_contract(submode, context)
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

pub(super) fn chat_workflow(_context: BuildPromptContext) -> String {
    CHAT_WORKFLOW.to_string()
}

const INVESTIGATE_WORKFLOW: &str = r"Workflow:
  1. Identify what information is needed to answer the user's question.
  2. Gather targeted evidence from files, documentation, commands, tests, or specialist analysis as useful. Separate observed facts from hypotheses; verify suspected causes before presenting them as established.
  3. For forensic, recovery, security, or other specialized work, choose an evidence-based methodology and quantify success criteria when useful.
  4. Synthesize a clear answer with relevant paths, outputs, limits, and remaining uncertainty.
  5. Submit the answer in the final assistant response.
Constraints: investigation and explanation are the default goal; do not modify project files unless the effective request requires it.";

pub(super) fn investigate_workflow(_context: BuildPromptContext) -> String {
    INVESTIGATE_WORKFLOW.to_string()
}

pub(super) fn brainstorm_workflow(context: BuildPromptContext) -> String {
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
Spec directory: `<cwd>/.mimir/specs/`
Workflow:
  1. Analyze the <issue_description> to identify all unknowns, ambiguities, and key decision points. Classify them:
    - `User-Only` Questions: Key decisions, preferences, non-standard logic.
    - `Researchable` Questions: Technical details that derive from `User-Only` decisions.
  2. Inspect relevant project context before asking about decisions that cannot be resolved from evidence. Ask substantive questions directly; do not add an availability-confirmation round. Ask whether the user wants final Spec review if they have not already stated a preference.
  3. If the user defers required decisions, summarize what remains open without inventing answers. If no `User-Only` questions remain, create the Spec from the available information.
  4. For a new Spec, choose a short topic slug and save it as `YYYY-MM-DDtHH-MM-SS-<topic-slug>.md` using the UTC creation time. Do not include a session ID, UUID, or redundant spec prefix. Check for an existing file before creating it; use a numeric suffix (-2, -3) on a collision. For related revisions, reuse the established Spec path, including after compression or reopening; do not rename existing files or derive a new filename from each follow-up message. Keep the saved path in the handoff.
  5. Group all `User-Only` questions into logical, high-level topics/blocks (for example, `Block 1: General`, `Block 2: Auth`). Present this structure of required questions to the user as the plan.{status_text}
  6. Process each block sequentially in a loop:
    - Ask up to three short, self-contained questions per `ask_user` call; split larger blocks across calls. Use concise options with the recommended choice first when useful.
    - Resolve related `Researchable` questions from project evidence, documentation, or available web tools; do not assume a search tool is present.
    - Synthesize the user's answers and your research findings into a formatted section for the Spec.
    - Update the Spec file with the synthesized content for this block.{refresh_text}
  7. After all blocks are processed and saved, if the user requested final Spec review, ask the User to review the completed file using `ask_user`. If the User requests changes, update the Spec and reconfirm the updated version.
  8. Finish after the Spec is complete and saved; do not implement it in this request.
Spec content: goal, success criteria, non-goals, decisions made, research findings, implementation outline, test/verification plan, risks, and any remaining open questions.
Constraints: read-only except creating or modifying the selected Spec file; do not modify other project files; do not run tests."
    )
}

pub(super) fn code_workflow(context: BuildPromptContext) -> String {
    let initial_plan = if context.update_status_available {
        " Identify the necessary work steps. Once the task is clearly non-trivial and multi-step, publish a concise work status with the `update_status` tool; keep detailed reasoning private."
    } else {
        " Identify the necessary work steps; keep detailed reasoning private."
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
  2. Inspect the relevant code, interfaces, and tests. Separate observed facts from hypotheses; verify suspected causes before treating them as established. State assumptions that materially affect scope or behavior.
  3. For setup, installation, or environment work, inspect current state rather than guessing; keep commands non-interactive and changes idempotent, then verify with the actual workload.
  4. For specialized implementation work, choose an evidence-based methodology, define measurable success where useful, and preserve original artifacts unless changes are required.
  5. Define Test Strategy & Prepare Tests. Determine optimal testing depth based on the change's complexity, scope, and risk:
    - Bug/Error: you are expected to write or update a reproduction test/script. Verify that it fails before applying your fix and clearly demonstrate the issue. For trivial bugs (typos, obvious logic errors), a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions (for example, getters, UI labels, simple wrappers), you may skip automated tests and rely on manual verification. For complex logic (algorithms, state machines, integrations), cover core paths and negative cases.
    - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
    - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
  6. Implement the simplest coherent solution within scope. Prefer a local rewrite when it removes a structural workaround and is simpler to maintain; keep straightforward fixes small. Handle relevant edge cases.{implementation_status}
  7. Execute & Validate Tests.
    - If a reproducer script was created, execute it again after your fix to confirm that <issue_description> is resolved.
    - For trivial changes, running the directly affected test file(s) may suffice.
    - For non-trivial code changes, ensure both production and test code compile. Fix compilation errors before executing tests.
    - For moderate changes, run scoped tests for changed modules and directly dependent modules.
    - For complex or high-risk changes, run the highest-value verification affordable in the available time, prioritizing affected areas and direct dependents.
    - If a preferred check cannot run, investigate a feasible alternative within current permissions. Report what it verifies and any remaining coverage gap; do not treat partial coverage as full verification.
    - Never simulate test execution in your head.
    - Investigate test failures against the baseline. Fix failures caused by your changes; report unrelated or environmental failures with evidence rather than expanding scope.
    - Reassess persistent failures using the evidence and change approach when needed. Ask when missing information, permission, or an external dependency blocks progress. Reuse valid checks; repeat them when changes or unresolved concerns justify it.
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
  - Tests you add or update should pass. Do not claim completion when a known failure caused by your changes remains; report unresolved blockers and verification gaps explicitly.
  - Under time pressure, preserve the best working result and honestly report failed or omitted checks rather than sacrificing the final response."
    )
}

const RUN_VERIFY_WORKFLOW: &str = r"Workflow:
  1. Define the run(s) needed: app start, specific tests, MCP/tool calls, or short commands.
  2. Execute and capture tool results, stdout/stderr/exit codes, and key logs.
  3. Analyze outputs and perform any directly requested follow-up; prefer reporting evidence over unrelated source changes.
  4. Report via the final assistant response.
Constraints: avoid destructive operations. Build/test artifacts are allowed side effects. If the command succeeded and no further instructions exist, finish immediately.";

pub(super) fn run_verify_workflow(_context: BuildPromptContext) -> String {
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
            let rendered = build_mode_contract(spec.mode, prompt_context());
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
        let rendered = build_selection_contract(&selection, prompt_context());
        assert!(rendered.contains("selected Build workflow is advisory"));
        assert!(rendered.contains("Tool availability is independent"));
    }

    #[test]
    fn subagent_and_status_guidance_follow_visible_tool_context() {
        let without_tools = BuildPromptContext::default();
        let investigate = build_mode_contract(BuildSubmode::Investigate, without_tools);
        let code = build_mode_contract(BuildSubmode::Code, without_tools);
        assert!(!investigate.contains("Subagents:"));
        assert!(!code.contains("update_status"));

        let investigate = build_mode_contract(BuildSubmode::Investigate, prompt_context());
        let code = build_mode_contract(BuildSubmode::Code, prompt_context());
        assert!(investigate.contains("Subagents:"));
        for required in [
            "Work directly by default",
            "honor explicit delegation requests",
            "context compression",
            "risk-justified independent review",
            "integration costs",
            "focused find/edit/test loops",
            "Normally use no children",
            "substantial non-overlapping parent work",
            "do not launch merely to wait or invent filler",
            "this is not a speedup",
            "integration and verification",
            "Reuse workers",
        ] {
            assert!(investigate.contains(required), "missing {required}");
        }
        assert!(!investigate.contains("Otherwise delegate substantial"));
        assert!(!investigate.contains("including immediately after launching"));
        assert!(!investigate.contains("strictly opt-in"));
        assert!(code.contains("update_status"));
    }

    #[test]
    fn brainstorm_spec_only_guidance_is_prompt_only() {
        let brainstorm = build_mode_contract(BuildSubmode::Brainstorm, prompt_context());
        assert!(
            brainstorm.contains("read-only except creating or modifying the selected Spec file")
        );
        assert!(brainstorm.contains("YYYY-MM-DDtHH-MM-SS-<topic-slug>.md"));
        assert!(brainstorm.contains("reuse the established Spec path"));
        assert!(brainstorm.contains("numeric suffix (-2, -3)"));
        assert!(!brainstorm.contains("<session-id>"));
        assert!(brainstorm.contains("do not add an availability-confirmation round"));
        assert!(brainstorm.contains("split larger blocks across calls"));
        assert!(brainstorm.contains("do not assume a search tool is present"));
        assert!(!brainstorm.contains("Use this exact prompt text"));
    }

    #[test]
    fn folded_workflows_keep_useful_setup_trivial_and_specialist_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, prompt_context());
        let investigate = build_mode_contract(BuildSubmode::Investigate, prompt_context());
        assert!(code.contains("obviously trivial change"));
        assert!(code.contains("setup, installation, or environment work"));
        assert!(code.contains("specialized implementation work"));
        assert!(investigate.contains("forensic, recovery, security"));
    }

    #[test]
    fn code_prompt_uses_turning_point_status_and_surrounding_style_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, prompt_context());

        assert!(code.contains("only at a meaningful turning point"));
        assert!(code.contains("Summarize the concrete outcome"));
        assert!(code.contains("state the next action and why"));
        assert!(code.contains("Do not post routine progress"));
        assert!(code.contains("surrounding module's naming, imports, layout, comments"));
        assert!(code.contains("file-naming conventions"));
        assert!(code.contains("keep detailed reasoning private"));
        assert!(code.contains("Investigate test failures against the baseline"));
        assert!(code.contains("report unrelated or environmental failures with evidence"));
        assert!(!code.contains("assume failures are caused by your changes"));
    }

    #[test]
    fn code_prompt_uses_outcome_focused_final_response_guidance() {
        let code = build_mode_contract(BuildSubmode::Code, prompt_context());

        assert!(code.contains("concise, outcome-focused summary"));
        assert!(code.contains("the important changes and why"));
        assert!(code.contains("verification performed"));
        assert!(code.contains("incomplete work, known limitations, blockers, or follow-ups"));
        assert!(code.contains("Omit parts that do not apply"));
    }

    #[test]
    fn build_prompts_avoid_unowned_protocols_or_modes() {
        for spec in super::super::spec::BUILD_MODE_SPECS {
            let rendered = build_mode_contract(spec.mode, prompt_context());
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
