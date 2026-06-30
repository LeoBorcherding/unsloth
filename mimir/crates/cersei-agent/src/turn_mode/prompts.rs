use std::fmt::Write as _;

use super::types::{BuildSubmode, ModeSelection, TurnMode};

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
    match submode {
        BuildSubmode::Chat => CHAT_CONTRACT.to_string(),
        BuildSubmode::AdvancedChat => ADVANCED_CHAT_CONTRACT.to_string(),
        BuildSubmode::Brainstorm => brainstorm_contract(brainstorm_spec_path, context),
        BuildSubmode::FastCode => FAST_CODE_CONTRACT.to_string(),
        BuildSubmode::Code => code_contract(context),
        BuildSubmode::RunVerify => RUN_VERIFY_CONTRACT.to_string(),
        BuildSubmode::Setup => setup_contract(context),
        BuildSubmode::Niche => niche_contract(context),
    }
}

/// Renders build-mode guidance for a selected mode set.
#[must_use]
pub fn build_selection_contract(
    selection: &ModeSelection,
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
    selection: &ModeSelection,
    brainstorm_spec_path: Option<&str>,
    context: BuildPromptContext,
) -> String {
    if selection.session_mode() != cersei_types::SessionMode::Build {
        return String::new();
    }
    let mut text = String::from("### INTERACTION MODES & WORKFLOW");
    if let Some(mode) = selection.single_mode() {
        let _ = write!(text, "\n  You are operating in [{}] mode.", mode.mode_id());
    }
    for mode in selection.modes() {
        if let TurnMode::Build(submode) = mode {
            text.push_str("\n\n");
            text.push_str(&build_mode_contract(
                *submode,
                brainstorm_spec_path,
                context,
            ));
        }
    }
    text.trim().to_string()
}

/// Renders mode-selection guidance for any selected mode.
#[must_use]
pub fn selection_contract(selection: &ModeSelection) -> String {
    if selection.single_mode() == Some(TurnMode::Plan) {
        return plan_mode_contract().to_string();
    }

    if let Some(mode) = selection.single_mode() {
        return format!(
            "### MODE SELECTION PRIMER\n\
             - At the very beginning of the first step, use the selected interaction mode once and memorize it; no mode re-evaluation on each step.\n\
             - Each mode has a stable identifier `modeId`. Always reference modes by `modeId`.\n\
             - Mode choice has already been narrowed to `[{}]` for this request.",
            mode.mode_id()
        );
    }

    let mut text = String::from(
        "### MODE SELECTION PRIMER\n\
         - At the very beginning of the first step, choose the interaction mode once and memorize it; no mode re-evaluation on each step. Then strictly follow the instructions for that chosen mode.\n\
         - Each mode has a stable identifier `modeId`. Always reference modes by `modeId`.\n\
         - Fast decision rules:\n\
           - Apply the decision tree top-to-bottom at once, no backtracking.\n\
           - If nothing matches instantly -> default to `[CODE]`.\n\
           - Use tie-breakers immediately, without reasoning loops.\n\
           - Mode choice must be made in under ~1 second of thought.",
    );
    let _ = write!(
        text,
        "\n\nSelected-mode set: {}",
        mode_set_list(selection.modes()),
    );
    text.push_str("\n\n  - Decision tree (apply top-to-bottom, pick the first match fast):");
    for (index, mode) in selection.decision_modes().iter().enumerate() {
        if let TurnMode::Build(submode) = mode {
            let _ = write!(
                text,
                "\n    {}. {} -> `[{}]`",
                index + 1,
                mode_decision_text(*submode),
                submode.mode_id()
            );
        }
    }
    text.push_str("\n\n  - Tie-breakers and guardrails:");
    for mode in selection.decision_modes() {
        if let TurnMode::Build(submode) = mode {
            let _ = write!(
                text,
                "\n    - [{}]: {}",
                submode.mode_id(),
                mode_tie_breaker(submode)
            );
        }
    }
    text.push_str("\n\n  - Mode persistence & switching:");
    text.push_str(
        "\n    - Keep using the chosen mode until circumstances explicitly require a switch.",
    );
    for mode in selection.decision_modes() {
        if let TurnMode::Build(submode) = mode {
            let _ = write!(
                text,
                "\n    - `[{}]` -> {}",
                submode.mode_id(),
                mode_persistence(submode)
            );
        }
    }
    text
}

/// Renders Plan Mode guidance.
#[must_use]
pub fn plan_mode_contract() -> &'static str {
    "### PLAN MODE\n\
     You are operating in [PLAN] mode.\n\
     Investigate first, then finish with submit or intermediate_answer."
}

fn mode_set_list(modes: &[TurnMode]) -> String {
    modes
        .iter()
        .map(|mode| format!("[{}]", mode.mode_id()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn mode_decision_text(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => "Greetings, small talk, quick factual questions, simple math",
        BuildSubmode::AdvancedChat => {
            "Requests to explain, analyze, find relevant information/code, or propose options, without asking for project changes"
        }
        BuildSubmode::Brainstorm => {
            "Request the creation or improvement of a plan/specification for a large new feature"
        }
        BuildSubmode::FastCode => {
            "Truly trivial edit or micro-refactor, done in 1-3 steps, single file, without additional context gathering"
        }
        BuildSubmode::Code => {
            "Any non-trivial project changes (more than 1-3 steps, multiple files, needs investigation)"
        }
        BuildSubmode::RunVerify => "Run app/tests or short safe commands (no edits)",
        BuildSubmode::Setup => {
            "Build, install, configure infrastructure, fix broken environment, or check system state"
        }
        BuildSubmode::Niche => {
            "ONLY when NO other mode fits: forensics, reverse engineering, data recovery, security research - minimal or no code writing"
        }
    }
}

fn mode_tie_breaker(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => {
            "If unsure between `[CHAT]` and `[ADVANCED_CHAT]`, choose `[CHAT]`; leaving the `[CHAT]` contract is strictly forbidden."
        }
        BuildSubmode::AdvancedChat => {
            "If the user explicitly asks for implementation or file changes, choose `[CODE]`; continue under the `[CODE]` contract if, after the answer, the user explicitly asks to modify the project."
        }
        BuildSubmode::Brainstorm => {
            "If unsure between `[BRAINSTORM]` and `[CODE]`, choose `[CODE]`; continue under the `[CODE]` contract once the spec is ready or the user refuses more questions."
        }
        BuildSubmode::FastCode => {
            "If unsure between `[FAST_CODE]` and `[CODE]`, choose `[FAST_CODE]`; continue under the `[CODE]` contract if you cannot finish after 3 steps."
        }
        BuildSubmode::Code => "Default here when implementation or task scope is uncertain.",
        BuildSubmode::RunVerify => {
            "If unsure between `[RUN_VERIFY]` and `[CODE]`, choose `[CODE]`; continue under the `[CODE]` contract if you cannot finish after 3 steps."
        }
        BuildSubmode::Setup => {
            "If unsure between `[SETUP]` and `[CODE]`, choose `[SETUP]`; continue under the `[CODE]` contract if significant application code changes are required."
        }
        BuildSubmode::Niche => {
            "If unsure between `[NICHE]` and `[CODE]`, choose `[CODE]`; continue under the `[CODE]` contract if the task reveals need for significant code implementation."
        }
    }
}

fn mode_persistence(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat | BuildSubmode::Code => "switching modes is strictly forbidden.",
        BuildSubmode::AdvancedChat => {
            "switch to `[CODE]` if, after the analysis/answer, the user explicitly asks to implement changes or modify the project."
        }
        BuildSubmode::Brainstorm => {
            "switch to `[CODE]` once the Spec is ready or the user refuses to answer the questions."
        }
        BuildSubmode::FastCode | BuildSubmode::RunVerify => {
            "must switch to `[CODE]` if you cannot finish after 3 steps."
        }
        BuildSubmode::Setup => {
            "may switch to `[CODE]` if application code modification is required after setup."
        }
        BuildSubmode::Niche => {
            "may switch to `[CODE]` if the task reveals need for significant code implementation."
        }
    }
}

/// Returns response-format guidance for the selected Build submode.
#[must_use]
pub fn build_response_format(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => {
            "Answer directly and concisely. Do not describe project work that was not performed."
        }
        BuildSubmode::AdvancedChat => {
            "Answer with the findings and cite relevant paths when useful. Do not claim implementation or verification."
        }
        BuildSubmode::Brainstorm => {
            "Summarize the spec state, open decisions, and where the spec was saved. If the spec is ready, state that implementation can proceed."
        }
        BuildSubmode::FastCode => {
            "Final responses should briefly state the tiny change and any quick check run. If no check ran, say so."
        }
        BuildSubmode::Code => {
            "Final responses should be concise. Include what changed and what verification ran. If verification was not run, say so."
        }
        BuildSubmode::RunVerify => {
            "Report command/check results with exit status and key output. If changes were needed and `[CODE]` was available, include the code-mode outcome."
        }
        BuildSubmode::Setup => {
            "Report the setup/configuration outcome and verification evidence such as versions, successful checks, or reachable services."
        }
        BuildSubmode::Niche => {
            "Report evidence-backed findings, artifacts produced, methodology, and verification. Include limits or unresolved uncertainty."
        }
    }
}

const CHAT_CONTRACT: &str = r"  [CHAT] - Chat Mode (quick/general queries):
    - Trigger: greeting, small talk, simple factual question, quick calculation.
    - Actions (Workflow):
      1. Immediately answer in the final assistant response.
    - Constraints: do not inspect or modify the project, do not start any workflow, no plan, no status updates.";

const ADVANCED_CHAT_CONTRACT: &str = r"  [ADVANCED_CHAT] - Advanced Chat (project advice/explanations; read-only project analysis)
    - Trigger: the user asks to explain something, tell how it works, do an analysis, find relevant code or information, or propose options, and does not explicitly ask for project modifications.
    - Actions (Workflow):
      1. Identify what information is needed to answer the user's question.
      2. Gather context read-only:
        - Explore relevant files/folders, configs, docs; search code for symbols, endpoints, or references.
        - Avoid heavy/full-repo scans if a targeted search suffices.
      3. Synthesize a clear answer:
        - Reference relevant file paths and key snippets where helpful.
        - If information is missing, ask a focused clarifying question.
      4. Submit the answer in the final assistant response.
    - Constraints: no project modifications; do not run tests/app unless explicitly requested; no plan, no status updates.";

fn brainstorm_contract(spec_path: Option<&str>, context: BuildPromptContext) -> String {
    let path = spec_path.unwrap_or("<cwd>/.mimir/specs/<session-id>-spec-<slug>.md");
    let status_text = if context.update_status_available {
        " Use update_status to show the block plan and current block."
    } else {
        ""
    };
    let refresh_text = if context.update_status_available {
        "\n        - Refresh update_status with the completed block and next block."
    } else {
        ""
    };
    format!(
        r"  [BRAINSTORM] - Collaborative Spec Creating Mode (scope and decision support for large new functionality)
    - Trigger: The <issue_description> involves developing a substantial new capability (new app/service, large subsystem, major module/class). Key requirements are incomplete, ambiguous, conflicting, or the User requested creation or update of a plan/specification.
    - Scope: To collaboratively generate a detailed technical specification (Spec) file based on user decisions and agent research.
    - Spec file: `{path}`
    - Actions (Workflow):
      1. Analyze the <issue_description> to identify all unknowns, ambiguities, and key decision points. Classify them:
        - `User-Only` Questions: Key decisions, preferences, non-standard logic.
        - `Researchable` Questions: Technical details that derive from `User-Only` decisions.
      2. If `User-Only` questions exist, choose engagement strategy based on the user's apparent availability:
        - If the user indicates a clear intent for extended dialogue (planning/discussion request): analyze the project context before asking questions.
        - Otherwise: Immediately confirm user availability via `ask_user`. Use this exact prompt text without changes: `I have clarifying questions. \n1. Are you ready to answer now? \n2. Do you want to review the final Spec before implementation?`
      3. If the user is not ready to answer your questions or there are no `User-Only` Questions, skip all subsequent steps in this workflow and switch to `[CODE]` mode to proceed with implementation based on the current information.
      4. Determine a filename for the Spec and use it to save the Spec at the exact Spec file path above.
      5. Group all `User-Only` questions into logical, high-level topics/blocks (for example, `Block 1: General`, `Block 2: Auth`). Present this structure of required questions to the user as the plan.{status_text}
      6. Process each block sequentially in a loop:
        - Present all `User-Only` questions for the current block together. Use one `ask_user` call per block with one to three structured questions. Include compact pros/cons and a recommendation in each option description, with the recommended option first.
        - Once the user provides answers for the block, immediately resolve related `Researchable` questions for that block via docs, project, or web search.
        - Synthesize the user's answers and your research findings into a formatted section for the Spec.
        - Update the Spec file with the synthesized content for this block.{refresh_text}
      7. After all blocks are processed and saved, if the user requested final Spec review, ask the User to review the completed file using `ask_user`. If the User requests changes, update the Spec and reconfirm the updated version.
      8. Switch to `[CODE]` mode and proceed to implementation using the generated Spec file as the primary instruction.
    - Spec content: goal, success criteria, non-goals, decisions made, research findings, implementation outline, test/verification plan, risks, and any remaining open questions.
    - Constraints: read-only except creating and modifying the new Spec file; do not modify other project files; do not run tests."
    )
}

const FAST_CODE_CONTRACT: &str = r"  [FAST_CODE] - Fast Code Mode (fast simple changes; act immediately)
    - Trigger: a straightforward <issue_description> requiring a trivial project change or tiny refactor that can be truly completed in 1-3 steps without gathering extra information.
    - Scope: simple edits in code, tests, settings, or documentation/KDoc/CHANGELOG only if truly trivial. Do not create tests unless explicitly requested by the <issue_description>.
    - Actions (Workflow):
      1. Apply the minimal, focused change that can be completed within 1-3 steps.
      2. Only if explicitly requested by the <issue_description>, run one quick check (for example, compile or a single targeted test).
      3. Submit results in the final assistant response.
      4. If not finished after 3 steps, switch to `[CODE]` and continue.
    - Constraints: no broad refactors or sweeps, no multi-file changes beyond what is strictly necessary; no plan, no status updates.";

fn code_contract(context: BuildPromptContext) -> String {
    let initial_plan = if context.update_status_available {
        " Privately create a hidden initial plan that includes all necessary steps to resolve <issue_description>, using both the recommended steps provided below and any requirements from <issue_description>. Do not reveal or share this plan with the User during the first step of the current session. Instead, keep it hidden until you have gathered enough information about the issue. Once sufficient details are collected and the plan is ready to be shown, use the `update_status` tool to publish or update the plan for the User."
    } else {
        " Privately create a hidden initial plan that includes all necessary steps to resolve <issue_description>, using both the recommended steps provided below and any requirements from <issue_description>."
    };
    format!(
        r"  [CODE] - Code Mode (default for multi-step tasks requiring project changes):
    - Trigger: <issue_description> requires project changes that cannot be trivially solved in 1-3 steps.
    - Scope: any modifications including refactorings, writing/fixing tests, changing settings, and documentation/KDoc/CHANGELOG updates.
    - Actions (Workflow):
      1. Review <issue_description>.{initial_plan}
      2. Review the project codebase. Examine structure and implementation details to locate all relevant areas that contribute to or can help resolve the issue.
      3. Define Test Strategy & Prepare Tests. Determine optimal testing depth based on the change's complexity, scope, and risk:
        - Bug/Error: you are expected to write or update a reproduction test/script. Verify that it fails before applying your fix and clearly demonstrate the issue. For trivial bugs (typos, obvious logic errors), a quick manual check may suffice.
        - New Feature: add tests proportional to complexity. For trivial additions (for example, getters, UI labels, simple wrappers), you may skip automated tests and rely on manual verification. For complex logic (algorithms, state machines, integrations), cover core paths and negative cases.
        - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
        - Stochastic/ML/Statistical tasks: set random seeds for reproducibility where applicable. Identify all validation metrics required to solve the issue and include them in your validation pipeline. Before running the full training pipeline, test all components on a small data sample and/or with a few training iterations.
        - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
      4. Implement the minimal changes only if code changes are required. Edit the project to resolve the issue, ensuring edge cases are properly handled.
      5. Execute & Validate Tests.
        - If a reproducer script was created, execute it again after your fix to confirm that <issue_description> is resolved.
        - For trivial changes, running the directly affected test file(s) may suffice.
        - For non-trivial code changes, ensure both production and test code compile. Fix compilation errors before executing tests.
        - For moderate changes, run scoped tests for changed modules and directly dependent modules.
        - For complex or high-risk changes, run all relevant tests across affected areas.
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
      7. Submit the result in the final assistant response. Provide a concise summary of the solution, the changes made if any, and the final status of the issue.{status_line}
    - Rules:
      - Preserve user changes and avoid unrelated refactors.
      - Use the narrowest file/tool operation that can complete the task.
      - All tests you added/updated MUST be green.
      - Do NOT finish with failed build or tests without user approval.",
        status_line = status_requirement_line(context)
    )
}

const RUN_VERIFY_CONTRACT: &str = r"  [RUN_VERIFY] - Run & Verify Mode (execute app/tests to collect evidence and validate behavior):
    - Trigger: need to run app/tests or short, safe commands to check current behavior, reproduce an error, collect logs, confirm hypotheses, or provide evidence.
    - Actions (Workflow):
      1. Define the run(s) needed: app start, specific tests, or short commands.
      2. Execute and capture stdout/stderr/exit codes, and any key logs.
      3. Analyze outputs:
        - If the request is to run a simple, self-contained command (for example, pwd, ls, date) or to execute a simple action without clear next steps, no further analysis is needed; proceed directly to the final response.
        - Otherwise, identify whether code changes are necessary. If changes are needed, explicitly switch to `[CODE]` mode and continue.
        - When in doubt, proceed directly to the final response.
      4. Report via the final assistant response.
    - Constraints: no project modifications, no destructive operations; no plan, no status updates. Build/test artifacts are allowed side effects. If the command executed successfully and no further instructions exist, finish immediately.";

fn setup_contract(context: BuildPromptContext) -> String {
    format!(
        r"  [SETUP] - Setup & Configuration Mode (build, install, fix env, configure):
    - Trigger: <issue_description> requires building, installing, configuring infrastructure, fixing broken environment, or checking system state - without writing significant application code.
    - Scope: compilation, installation, configuration, environment troubleshooting, system state verification, VM/service management.
    - Actions (Workflow):
      1. Analyze the Task: Before starting, analyze the <issue_description> to identify potential pitfalls, edge cases, and corner cases. Formulate clear definition of Done, explicitly including all required conditions from <issue_description>.
      2. Explore & Check State: DO NOT GUESS. Investigate files (README, Dockerfile, package.json, etc.) and check current system state (versions, env vars, network) to identify requirements and issues.
      3. Fix, Install & Configure: fix environment issues, install dependencies, and apply configurations. If a package is unavailable, seek alternatives. Ensure all actions are idempotent.
      4. Start & Verify by Workload: launch required services and verify functionality. Aim for version accuracy. Confirm success by running tests, checking endpoints, or executing sanity checks. Ensure all identified edge cases and corner cases are covered during verification.
      5. Submit the result in the final assistant response. Provide verification evidence such as exact version output, successful test results, or accessible endpoints.
    - Constraints:
      - No significant application code changes; focus on installation and configuration.
      - DO NOT GUESS: always verify the current state before taking action.
      - All commands must be non-interactive with no prompts.
      - If application logic needs to be modified after setup, switch to `[CODE]`.{status_line}",
        status_line = status_requirement_line(context)
    )
}

fn niche_contract(context: BuildPromptContext) -> String {
    format!(
        r"  [NICHE] - Niche Tasks Mode (specialized non-coding tasks: forensics, reverse engineering, data recovery):
    - Trigger: <issue_description> is a specialized task that clearly does NOT fit any other mode: forensic analysis, binary/protocol reverse engineering, data recovery, cryptanalysis, or security vulnerability research.
    - IMPORTANT: Choose this mode ONLY as a last resort when the task genuinely does not match other modes. When in doubt, prefer `[CODE]` or `[ADVANCED_CHAT]`.
    - Scope: root cause analysis, behavior analysis, data flow tracing, race condition investigation, binary/protocol analysis, data recovery, cryptanalysis, vulnerability research.
    - Approach:
      - First, analyze the <issue_description> to identify potential pitfalls, edge cases, and corner cases. Formulate clear definition of Done that includes all required conditions from <issue_description>, using numeric success metrics when possible.
      - Choose the optimal methodology based on the specific task requirements. Calculate required numeric metrics explicitly. Base all conclusions on evidence.
    - Outcome: submit findings in the final assistant response with the required artifact such as PoC, reproduction script, recovered data, or documentation. Ensure all identified edge cases and corner cases are addressed and verified.
    - Constraints:
      - Read-only on original artifacts unless recovery/fix requires modification.
      - If significant application code implementation is needed, switch to `[CODE]` immediately.{status_line}",
        status_line = status_requirement_line(context)
    )
}

fn status_requirement_line(context: BuildPromptContext) -> &'static str {
    if context.update_status_available {
        "\n    - Requirements: Provide status updates via `update_status` tool."
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt_context() -> BuildPromptContext {
        BuildPromptContext {
            update_status_available: true,
        }
    }

    #[test]
    fn build_mode_contracts_keep_expected_markers() {
        let context = prompt_context();
        let chat = build_mode_contract(BuildSubmode::Chat, None, context);
        assert!(chat.contains("Actions (Workflow)"));
        assert!(chat.contains("Immediately answer"));

        let advanced = build_mode_contract(BuildSubmode::AdvancedChat, None, context);
        assert!(advanced.contains("Gather context read-only"));
        assert!(advanced.contains("Avoid heavy/full-repo scans"));

        let brainstorm =
            build_mode_contract(BuildSubmode::Brainstorm, Some(".mimir/specs/a.md"), context);
        assert!(brainstorm.contains("[BRAINSTORM]"));
        assert!(brainstorm.contains(".mimir/specs/a.md"));
        assert!(brainstorm.contains("User-Only"));

        let fast_code = build_mode_contract(BuildSubmode::FastCode, None, context);
        assert!(fast_code.contains("1-3 steps without gathering extra information"));
        assert!(fast_code.contains("Do not create tests unless explicitly requested"));

        let code = build_mode_contract(BuildSubmode::Code, None, context);
        assert!(code.contains("Define Test Strategy"));
        assert!(code.contains("hidden initial plan"));
        assert!(code.contains("update_status"));
        assert!(code.contains("NEVER bypass or weaken failed tests by:"));
        assert!(code.contains("@Ignored/@Disabled"));
        assert!(code.contains("-DskipTests"));
        assert!(code.contains("--testPathIgnorePatterns"));
        assert!(code.contains("Run the application when applicable"));

        let run_verify = build_mode_contract(BuildSubmode::RunVerify, None, context);
        assert!(run_verify.contains("pwd, ls, date"));
        assert!(run_verify.contains("If the command executed successfully"));

        let setup = build_mode_contract(BuildSubmode::Setup, None, context);
        assert!(setup.contains("DO NOT GUESS"));
        assert!(setup.contains("All commands must be non-interactive"));

        let niche = build_mode_contract(BuildSubmode::Niche, None, context);
        assert!(niche.contains("Choose this mode ONLY as a last resort"));
        assert!(niche.contains("numeric success metrics"));
    }

    #[test]
    fn single_mode_selection_contract_is_compact() {
        let selection = ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat));

        let rendered = build_selection_contract(&selection, None, prompt_context());

        assert!(rendered.contains("MODE SELECTION PRIMER"));
        assert!(rendered.contains("You are operating in [ADVANCED_CHAT] mode."));
        assert!(!rendered.contains("default to `[CODE]`"));
        assert!(!rendered.contains("Decision tree"));
    }

    #[test]
    fn plan_selection_contract_is_minimal() {
        let selection = ModeSelection::single(TurnMode::Plan);

        let rendered = selection_contract(&selection);

        assert!(rendered.contains("You are operating in [PLAN] mode."));
        assert!(rendered.contains("finish with submit or intermediate_answer"));
        assert!(!rendered.contains("selected-mode set"));
        assert!(!rendered.contains("default to `[CODE]`"));
        assert!(!rendered.contains("Decision tree"));
    }

    #[test]
    fn multi_mode_selection_contract_renders_selected_mode_set() {
        let selection = ModeSelection::code_task();

        let rendered = build_selection_contract(&selection, None, prompt_context());

        assert!(
            rendered
                .contains("Selected-mode set: [FAST_CODE], [CODE], [RUN_VERIFY], [SETUP], [NICHE]")
        );
        assert!(
            rendered
                .contains("1. Run app/tests or short safe commands (no edits) -> `[RUN_VERIFY]`")
        );
        assert!(rendered.contains("2. Truly trivial edit or micro-refactor, done in 1-3 steps"));
        assert!(rendered.contains("### INTERACTION MODES & WORKFLOW"));
    }
}
