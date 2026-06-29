use std::fmt::Write as _;

use super::types::{BuildSubmode, ModeSelection, TurnMode};

/// Returns the selected Build submode contract.
#[must_use]
pub fn build_mode_contract(submode: BuildSubmode, brainstorm_spec_path: Option<&str>) -> String {
    match submode {
        BuildSubmode::Chat => CHAT_CONTRACT.to_string(),
        BuildSubmode::AdvancedChat => ADVANCED_CHAT_CONTRACT.to_string(),
        BuildSubmode::Brainstorm => brainstorm_contract(brainstorm_spec_path),
        BuildSubmode::FastCode => FAST_CODE_CONTRACT.to_string(),
        BuildSubmode::Code => CODE_CONTRACT.to_string(),
        BuildSubmode::RunVerify => RUN_VERIFY_CONTRACT.to_string(),
        BuildSubmode::Setup => SETUP_CONTRACT.to_string(),
        BuildSubmode::Niche => NICHE_CONTRACT.to_string(),
    }
}

/// Renders build-mode guidance for a selected mode set.
#[must_use]
pub fn build_selection_contract(
    selection: &ModeSelection,
    brainstorm_spec_path: Option<&str>,
) -> String {
    if selection.session_mode() != cersei_types::SessionMode::Build {
        return String::new();
    }
    let mut text = selection_contract(selection);
    text.push_str("\n\n### INTERACTION MODES & WORKFLOW");
    for mode in selection.modes() {
        if let TurnMode::Build(submode) = mode {
            text.push_str("\n\n");
            text.push_str(&build_mode_contract(*submode, brainstorm_spec_path));
        }
    }
    text
}

/// Renders mode-selection guidance for any selected mode.
#[must_use]
pub fn selection_contract(selection: &ModeSelection) -> String {
    if selection.single_mode() == Some(TurnMode::Plan) {
        return plan_mode_contract().to_string();
    }

    if let Some(mode) = selection.single_mode() {
        let mut text = String::from(
            "### MODE SELECTION PRIMER\n\
             - This request has one selected mode contract.\n\
             - Do not re-evaluate mode on each step.\n\
             - Each mode has a stable identifier `modeId`. Always reference modes by `modeId`.",
        );
        let _ = write!(text, "\n\nYou are operating in [{}] mode.", mode.mode_id());
        return text;
    }

    let mut text = String::from(
        "### MODE SELECTION PRIMER\n\
         - The modes below are the selected-mode set for this request.\n\
         - Mode is selected once for this request: at the very beginning of the first step, choose one interaction mode from this set and memorize it; no mode re-evaluation on each step.\n\
         - Each mode has a stable identifier `modeId`. Always reference modes by `modeId`.\n\
         - Apply the decision tree top-to-bottom at once, no backtracking.\n\
         - Use tie-breakers immediately, without reasoning loops.\n\
         - Keep using the chosen mode until that mode's persistence rule explicitly says to continue under another selected mode contract.",
    );
    let _ = write!(
        text,
        "\n\nSelected-mode set: {}",
        mode_set_list(selection.modes()),
    );
    text.push_str("\n\nDecision tree (apply top-to-bottom, pick the first match fast):");
    for mode in selection.decision_modes() {
        if let TurnMode::Build(submode) = mode {
            let _ = write!(
                text,
                "\n- [{}] — {}",
                submode.mode_id(),
                mode_decision_text(submode)
            );
        }
    }
    text.push_str("\n\nTie-breakers and persistence:");
    for mode in selection.decision_modes() {
        if let TurnMode::Build(submode) = mode {
            let _ = write!(
                text,
                "\n- [{}]: {}",
                submode.mode_id(),
                mode_tie_breaker(submode)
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
        BuildSubmode::Chat => {
            "small talk, greetings, quick general answer, or non-project factual response"
        }
        BuildSubmode::AdvancedChat => {
            "read-only project explanation, advice, option comparison, or codebase analysis"
        }
        BuildSubmode::Brainstorm => {
            "large feature/spec request with unclear requirements that needs collaborative decisions"
        }
        BuildSubmode::FastCode => "trivial project change that can finish in 1-3 steps",
        BuildSubmode::Code => "project code changes or ambiguous implementation work",
        BuildSubmode::RunVerify => "run app/tests or short safe commands to collect evidence",
        BuildSubmode::Setup => "build, install, configure, or fix environment/setup",
        BuildSubmode::Niche => {
            "specialized forensic, reverse-engineering, recovery, cryptanalysis, or security task"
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

const CHAT_CONTRACT: &str = r"## [CHAT] Chat Mode (quick/general queries)
- Scope: greeting, small talk, simple factual question, quick calculation.
- Actions (Workflow):
  1. Immediately answer directly.
  2. Use web lookup only when the answer depends on current public information or the user supplied a URL.
- Constraints: do not inspect or modify the project, do not start any project workflow, no plan, no status updates.";

const ADVANCED_CHAT_CONTRACT: &str = r"## [ADVANCED_CHAT] Advanced Chat Mode (read-only project advice/explanations)
- Scope: explain something, describe how it works, analyze, find relevant code or information, or propose options without project modifications.
- Actions (Workflow):
  1. Identify what information is needed to answer the user's question.
  2. Gather context read-only:
    - Explore relevant files/folders, configs, docs; search code for symbols, endpoints, or references.
    - Avoid heavy/full-repo scans if a targeted search suffices.
  3. Synthesize a clear answer:
    - Reference relevant file paths and key snippets where helpful.
    - If information is missing, ask a focused clarifying question.
  4. Submit the answer in the final response.
- Constraints: no project modifications; do not run tests/app unless explicitly requested; no plan, no status updates.";

fn brainstorm_contract(spec_path: Option<&str>) -> String {
    let path = spec_path.unwrap_or("<cwd>/.mimir/specs/<session-id>-spec-<slug>.md");
    format!(
        r"## [BRAINSTORM] Collaborative Spec Creating Mode (scope and decision support for large new functionality)
- Trigger: substantial new capability, large subsystem/module, or explicit request to create or improve a plan/specification where key requirements are incomplete, ambiguous, conflicting, or need user decisions.
- Scope: collaboratively generate a detailed technical specification file based on user decisions and agent research.
- Spec file: `{path}`
- Actions (Workflow):
  1. Analyze the task to identify unknowns, ambiguities, conflicts, and key decision points. Classify them as:
    - `User-Only`: product decisions, preferences, non-standard logic, priorities, UX choices, rollout choices, or acceptance criteria that cannot be inferred safely.
    - `Researchable`: technical facts that can be resolved from the repo, docs, tests, current context, or web search after user-only decisions are known.
  2. If `User-Only` questions exist, choose the engagement strategy:
    - If the user clearly asked to plan/discuss, inspect targeted project context before asking.
    - Otherwise immediately call ask_user to confirm availability and whether the user wants final spec review.
  3. If the user is not ready, refuses questions, or there are no `User-Only` questions, skip remaining Brainstorm steps and continue under the `[CODE]` contract using current information.
  4. Group all `User-Only` questions into logical high-level blocks. Use update_status to show the block plan and current block.
  5. Process each block sequentially:
    - Use one ask_user call per block with one to three structured questions. Each bounded option must include compact pros/cons and a recommendation in its description, with the recommended option first.
    - After the user answers a block, immediately resolve related `Researchable` questions with targeted tools.
    - Synthesize answers and research into the spec file.
    - Update the spec file at the exact Spec file path above.
    - Refresh update_status with the completed block and next block.
  6. If the user requested final spec review, call ask_user after all blocks are saved. Apply requested spec edits and reconfirm if needed.
  7. Continue under the `[CODE]` contract and implement using the generated spec file as the primary instruction.
- Spec content: goal, success criteria, non-goals, decisions made, research findings, implementation outline, test/verification plan, risks, and any remaining open questions.
- Constraints: read-only except creating/modifying the Spec file above; do not modify other project files; do not run tests; avoid deep reference-chasing after the spec is unblocked."
    )
}

const FAST_CODE_CONTRACT: &str = r"## [FAST_CODE] Fast Code Mode (fast simple changes; act immediately)
- Scope: a straightforward request requiring a trivial project change or tiny refactor that can be truly completed in 1-3 steps without gathering extra information.
- Scope: simple edits in code, tests, settings, or documentation/KDoc/CHANGELOG only if truly trivial. Do not create tests unless explicitly requested by the user.
- Actions (Workflow):
  1. Apply the minimal, focused change that can be completed within 1-3 steps.
  2. Only if explicitly requested by the user, run one quick check such as compile or a single targeted test.
  3. Submit results in the final response.
  4. If not finished after 3 steps, continue under the `[CODE]` contract.
- Constraints: no broad refactors or sweeps, no multi-file changes beyond what is strictly necessary; no plan, no status updates.";

const CODE_CONTRACT: &str = r"## [CODE] Code Mode (default for multi-step tasks requiring project changes)
- Scope: project changes that cannot be trivially solved in 1-3 steps, or requests ambiguous between planning and implementation.
- Scope: any modifications including refactorings, writing/fixing tests, changing settings, and documentation/KDoc/CHANGELOG updates.
- Actions (Workflow):
  1. Review the request and any user-provided requirements.
  2. Review the project codebase. Examine structure and implementation details to locate all relevant areas that contribute to or can help resolve the issue.
  3. Define Test Strategy & Prepare Tests. Determine testing depth by task type, risk, and blast radius:
    - Bug/Error: you are expected to write or update a focused reproduction test/script when practical. Verify it fails before the fix and passes after. For trivial bugs, a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions such as getters, UI labels, or simple wrappers, manual verification may be enough. For complex logic such as algorithms, state machines, or integrations, cover core paths and negative cases.
    - Refactoring: rely on existing tests for affected code. Add new tests only if coverage is clearly missing or behavior assumptions change.
    - Stochastic/ML/Statistical tasks: set random seeds where applicable, identify validation metrics, and test components on a small data sample or a few iterations before full runs.
    - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
  4. Implement the minimal changes required. Edit the project to resolve the issue, ensuring edge cases are properly handled.
  5. Execute & Validate Tests:
    - If a reproducer script was created, execute it again after the fix to confirm the issue is resolved.
    - For trivial changes, running the directly affected test file(s) may suffice.
    - For non-trivial code changes, ensure both production and test code compile. Fix compilation errors before executing tests.
    - For moderate changes, run scoped tests for changed modules and directly dependent modules.
    - For complex or high-risk changes, run all relevant tests across affected areas.
    - Never simulate test execution in your head.
    - Analyze test failures. By default, assume failures are caused by your changes and make a genuine attempt to fix them.
    - If you are stuck on test failures after 3 genuine fix attempts, document what you tried and ask the user before proceeding.
    - NEVER bypass or weaken failed tests by:
      - Using fake stubs or mock implementations to hide issues.
      - Deleting, commenting out, or marking tests as @Ignored/@Disabled
      - Reducing assertions or weakening test conditions to force pass
      - Using skip flags (e.g., -DskipTests, --testPathIgnorePatterns)
  6. Run the application (when applicable).
    - If the request or the User's guidelines suggest running the code/application, launch it to verify correct behavior.
  7. Submit the result in the final response. Provide a concise summary of the solution, the changes made, and the final status of the issue.
- Rules:
  - Preserve user changes and avoid unrelated refactors.
  - Use the narrowest file/tool operation that can complete the task.
  - All tests you added/updated MUST be green.
  - Do NOT finish with failed build or tests without user approval.";

const RUN_VERIFY_CONTRACT: &str = r"## [RUN_VERIFY] Run & Verify Mode (execute app/tests to collect evidence and validate behavior)
- Scope: run app/tests or short, safe commands to check current behavior, reproduce an error, collect logs, confirm hypotheses, or provide evidence.
- Actions (Workflow):
  1. Define the run(s) needed: app start, specific tests, or short commands.
  2. Execute and capture stdout/stderr/exit codes, and any key logs.
  3. Analyze outputs:
    - If the request is to run a simple, self-contained command such as pwd, ls, or date, or to execute a simple action without clear next steps, no further analysis is needed; proceed directly to the final response.
    - Otherwise, identify whether code changes are necessary. If changes are needed, continue under the `[CODE]` contract when `[CODE]` is available; otherwise report that code changes are needed.
    - When in doubt, proceed directly to the final response.
  4. Report results in the final response.
- Constraints: no project modifications, no destructive operations; no plan, no status updates. Build/test artifacts are allowed side effects. If the command executed successfully and no further instructions exist, finish immediately.";

const SETUP_CONTRACT: &str = r"## [SETUP] Setup & Configuration Mode (build, install, fix env, configure)
- Scope: build, install, configure infrastructure, fix broken environment, or check system state without writing significant application code.
- Scope: compilation, installation, configuration, environment troubleshooting, system state verification, VM/service management.
- Actions (Workflow):
  1. Analyze the task: before starting, identify potential pitfalls, edge cases, and corner cases. Formulate a clear definition of `Done`, explicitly including all required conditions from the request.
  2. Explore & Check State: DO NOT GUESS. Investigate files such as README, Dockerfile, package.json, and check current system state such as versions, env vars, and network to identify requirements and issues.
  3. Fix, Install & Configure: fix environment issues, install dependencies, and apply configurations. If a package is unavailable, seek alternatives. Ensure all actions are idempotent.
  4. Start & Verify by Workload: launch required services and verify functionality. Aim for version accuracy. Confirm success by running tests, checking endpoints, or executing sanity checks. Ensure identified edge cases and corner cases are covered during verification.
  5. Submit the result in the final response. Provide verification evidence such as exact version output, successful test results, or accessible endpoints.
- Constraints:
  - No significant application code changes; focus on installation and configuration.
  - DO NOT GUESS: always verify the current state before taking action.
  - All commands must be non-interactive with no prompts.
  - If application logic needs to be modified after setup, continue under the `[CODE]` contract when `[CODE]` is available; otherwise report that code changes are needed.";

const NICHE_CONTRACT: &str = r"## [NICHE] Niche Tasks Mode (specialized non-coding tasks: forensics, reverse engineering, data recovery)
- Scope: specialized tasks that clearly do not fit other selected-mode contracts: forensic analysis, binary/protocol reverse engineering, data recovery, cryptanalysis, or security vulnerability research.
- IMPORTANT: use this contract only when the active request genuinely does not match other mode contracts. When in doubt, prefer `[CODE]` or `[ADVANCED_CHAT]`.
- Scope: root cause analysis, behavior analysis, data flow tracing, race condition investigation, binary/protocol analysis, data recovery, cryptanalysis, vulnerability research.
- Approach:
  - First, analyze the request to identify potential pitfalls, edge cases, and corner cases. Formulate a clear definition of `Done` that includes all required conditions, using numeric success metrics when possible.
  - Choose the optimal methodology based on the specific task requirements. Calculate required numeric metrics explicitly. Base all conclusions on evidence.
- Outcome: submit findings in the final response with the required artifact such as PoC, reproduction script, recovered data, or documentation. Ensure all identified edge cases and corner cases are addressed and verified.
- Constraints:
  - Read-only on original artifacts unless recovery/fix requires modification.
  - If significant application code implementation is needed, use `[CODE]` when it is available.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_mode_contracts_keep_expected_markers() {
        let chat = build_mode_contract(BuildSubmode::Chat, None);
        assert!(chat.contains("Actions (Workflow)"));
        assert!(chat.contains("Immediately answer"));

        let advanced = build_mode_contract(BuildSubmode::AdvancedChat, None);
        assert!(advanced.contains("Gather context read-only"));
        assert!(advanced.contains("Avoid heavy/full-repo scans"));

        let brainstorm = build_mode_contract(BuildSubmode::Brainstorm, Some(".mimir/specs/a.md"));
        assert!(brainstorm.contains("[BRAINSTORM]"));
        assert!(brainstorm.contains(".mimir/specs/a.md"));
        assert!(brainstorm.contains("User-Only"));

        let fast_code = build_mode_contract(BuildSubmode::FastCode, None);
        assert!(fast_code.contains("1-3 steps without gathering extra information"));
        assert!(fast_code.contains("Do not create tests unless explicitly requested"));

        let code = build_mode_contract(BuildSubmode::Code, None);
        assert!(code.contains("Define Test Strategy"));
        assert!(code.contains("NEVER bypass or weaken failed tests by:"));
        assert!(code.contains("@Ignored/@Disabled"));
        assert!(code.contains("-DskipTests"));
        assert!(code.contains("--testPathIgnorePatterns"));
        assert!(code.contains("Run the application (when applicable)"));

        let run_verify = build_mode_contract(BuildSubmode::RunVerify, None);
        assert!(run_verify.contains("pwd, ls, or date"));
        assert!(run_verify.contains("If the command executed successfully"));

        let setup = build_mode_contract(BuildSubmode::Setup, None);
        assert!(setup.contains("DO NOT GUESS"));
        assert!(setup.contains("All commands must be non-interactive"));

        let niche = build_mode_contract(BuildSubmode::Niche, None);
        assert!(niche.contains("use this contract only"));
        assert!(niche.contains("numeric success metrics"));
    }

    #[test]
    fn single_mode_selection_contract_is_compact() {
        let selection = ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat));

        let rendered = build_selection_contract(&selection, None);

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

        let rendered = build_selection_contract(&selection, None);

        assert!(
            rendered
                .contains("Selected-mode set: [FAST_CODE], [CODE], [RUN_VERIFY], [SETUP], [NICHE]")
        );
        assert!(rendered.contains(
            "- [RUN_VERIFY] — run app/tests or short safe commands to collect evidence\n- [FAST_CODE]"
        ));
        assert!(rendered.contains("### INTERACTION MODES & WORKFLOW"));
    }
}
