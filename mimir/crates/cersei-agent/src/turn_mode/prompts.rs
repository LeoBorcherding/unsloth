use super::types::{BuildSubmode, ModeSelection, TurnMode};

/// Returns the selected Build submode contract.
#[must_use]
pub fn build_mode_contract(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => CHAT_CONTRACT,
        BuildSubmode::Analyze => ANALYZE_CONTRACT,
        BuildSubmode::FastCode => FAST_CODE_CONTRACT,
        BuildSubmode::Code => CODE_CONTRACT,
        BuildSubmode::RunVerify => RUN_VERIFY_CONTRACT,
        BuildSubmode::Setup => SETUP_CONTRACT,
        BuildSubmode::Niche => NICHE_CONTRACT,
    }
}

/// Renders build-mode guidance for a selected mode.
#[must_use]
pub fn build_selection_contract(selection: &ModeSelection) -> String {
    let Some(selected) = selection.selected().build_submode() else {
        return String::new();
    };
    let preamble = selection_contract(selection);
    if selection.family().allowed_modes().len() == 1 {
        return format!("{}\n\n{}", preamble, build_mode_contract(selected));
    }

    let mut text = format!(
        "{}\n\n\
         Use the selected mode contract for this request. Switch targets record the compatible task shape; they do not broaden the visible tool set.\n\n\
         Selected mode contract:\n\n{}",
        preamble,
        build_mode_contract(selected)
    );

    let related = selection
        .family()
        .allowed_modes()
        .iter()
        .filter_map(|mode| match mode {
            TurnMode::Build(submode) if *submode != selected => Some(format!(
                "- [{}]: {}",
                submode.mode_id(),
                mode_summary(*submode)
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    if !related.is_empty() {
        text.push_str("\n\nOther switch targets in this family:\n");
        text.push_str(&related.join("\n"));
    }
    text
}

/// Renders mode-selection guidance for any selected mode.
#[must_use]
pub fn selection_contract(selection: &ModeSelection) -> String {
    let contract = format!(
        "{}\n{}",
        MODE_SELECTION_BASE_CONTRACT,
        mode_selection_contract_text(selection)
    );
    let allowed = selection.family().allowed_modes();
    if allowed.len() == 1 {
        return format!(
            "{}\n\nYou are operating in [{}] mode.",
            contract,
            selection.selected().mode_id()
        );
    }

    format!(
        "{}\n\nSelected mode: [{}]\nPersisted mode family: `{}`\nSwitch targets for this family: {}",
        contract,
        selection.selected().mode_id(),
        selection.family().as_str(),
        allowed_mode_list(allowed),
    )
}

const MODE_SELECTION_BASE_CONTRACT: &str =
    "Mode is selected once for this request and persisted across compatible follow-ups.";
const MODE_SELECTION_BUILD_SWITCH_CONTRACT: &str = "Do not re-evaluate the mode at every step. Call `switch_mode` only when the active request cannot be completed under the current selected build mode's constraints.";
const MODE_SELECTION_LOCKED_CONTRACT: &str =
    "Do not re-evaluate the mode at every step. Continue under the selected mode contract.";

fn mode_selection_contract_text(selection: &ModeSelection) -> &'static str {
    match selection.selected() {
        TurnMode::Build(_) => MODE_SELECTION_BUILD_SWITCH_CONTRACT,
        TurnMode::Plan => MODE_SELECTION_LOCKED_CONTRACT,
    }
}

fn allowed_mode_list(modes: &[TurnMode]) -> String {
    modes
        .iter()
        .map(|mode| mode.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn mode_summary(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => "direct chat or quick general answer",
        BuildSubmode::Analyze => "read-only project analysis",
        BuildSubmode::FastCode => "tiny focused edit",
        BuildSubmode::Code => "full implementation workflow",
        BuildSubmode::RunVerify => "run commands and report evidence",
        BuildSubmode::Setup => "environment or configuration work",
        BuildSubmode::Niche => "specialized evidence-heavy analysis",
    }
}

/// Returns response-format guidance for the selected Build submode.
#[must_use]
pub fn build_response_format(submode: BuildSubmode) -> &'static str {
    match submode {
        BuildSubmode::Chat => {
            "Answer directly and concisely. Do not describe project work that was not performed."
        }
        BuildSubmode::Analyze => {
            "Answer with the findings and cite relevant paths when useful. Do not claim implementation or verification."
        }
        BuildSubmode::FastCode => {
            "Final responses should briefly state the tiny change and any quick check run. If no check ran, say so."
        }
        BuildSubmode::Code => {
            "Final responses should be concise. Include what changed and what verification ran. If verification was not run, say so."
        }
        BuildSubmode::RunVerify => {
            "Report the command/check results with exit status and key output. If changes are needed, call switch_mode and continue in Code mode before editing."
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

const ANALYZE_CONTRACT: &str = r"## [ANALYZE] Analyze Mode (project advice/explanations; read-only project analysis)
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

const FAST_CODE_CONTRACT: &str = r"## [FAST_CODE] Fast Code Mode (fast simple changes; act immediately)
- Scope: a straightforward request requiring a trivial project change or tiny refactor that can be truly completed in 1-3 steps without gathering extra information.
- Scope: simple edits in code, tests, settings, or documentation/KDoc/CHANGELOG only if truly trivial. Do not create tests unless explicitly requested by the user.
- Actions (Workflow):
  1. Apply the minimal, focused change that can be completed within 1-3 steps.
  2. Only if explicitly requested by the user, run one quick check such as compile or a single targeted test.
  3. Submit results in the final response.
  4. If not finished after 3 steps, call `switch_mode` and continue in Code mode.
- Constraints: no broad refactors or sweeps, no multi-file changes beyond what is strictly necessary; no plan, no status updates.";

const CODE_CONTRACT: &str = r"## [CODE] Code Mode (default for multi-step tasks requiring project changes)
- Scope: project changes that cannot be trivially solved in 1-3 steps, or requests ambiguous between planning and implementation.
- Scope: any modifications including refactorings, writing/fixing tests, changing settings, and documentation/KDoc/CHANGELOG updates.
- Actions (Workflow):
  1. Review the request and any user-provided requirements.
  2. Review the project codebase. Examine structure and implementation details to locate all relevant areas that contribute to or can help resolve the issue.
  3. Define Test Strategy & Prepare Tests. Determine optimal testing depth based on the change's complexity, scope, and risk:
    - Bug/Error: you are expected to write or update a reproduction test/script when practical. Verify that it fails before applying your fix, and clearly demonstrate the issue. For trivial bugs, a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions such as getters, UI labels, or simple wrappers, manual verification may be enough. For complex logic such as algorithms, state machines, or integrations, cover core paths and negative cases.
    - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
    - Stochastic/ML/Statistical tasks: set random seeds for reproducibility where applicable. Identify validation metrics and test components on a small data sample or a few iterations before full runs.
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
    - If you are stuck on test failures after 3 genuine fix attempts:
      - Document what you tried and why it didn't work.
      - Ask the user for guidance before proceeding.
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
    - Otherwise, identify whether code changes are necessary. If changes are needed, call `switch_mode` and continue in Code mode.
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
  - If application logic needs to be modified after setup, call `switch_mode` and continue in Code mode.";

const NICHE_CONTRACT: &str = r"## [NICHE] Niche Tasks Mode (specialized non-coding tasks: forensics, reverse engineering, data recovery)
- Scope: specialized tasks that clearly do not fit other selected-mode contracts: forensic analysis, binary/protocol reverse engineering, data recovery, cryptanalysis, or security vulnerability research.
- IMPORTANT: use this contract only when the active request genuinely does not match other mode contracts. When in doubt, call `switch_mode` to continue in `[CODE]` or `[ANALYZE]`.
- Scope: root cause analysis, behavior analysis, data flow tracing, race condition investigation, binary/protocol analysis, data recovery, cryptanalysis, vulnerability research.
- Approach:
  - First, analyze the request to identify potential pitfalls, edge cases, and corner cases. Formulate a clear definition of `Done` that includes all required conditions, using numeric success metrics when possible.
  - Choose the optimal methodology based on the specific task requirements. Calculate required numeric metrics explicitly. Base all conclusions on evidence.
- Outcome: submit findings in the final response with the required artifact such as PoC, reproduction script, recovered data, or documentation. Ensure all identified edge cases and corner cases are addressed and verified.
- Constraints:
  - Read-only on original artifacts unless recovery/fix requires modification.
  - If significant application code implementation is needed, call `switch_mode` and continue in Code mode.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_mode_contracts_keep_expected_markers() {
        let chat = build_mode_contract(BuildSubmode::Chat);
        assert!(chat.contains("Actions (Workflow)"));
        assert!(chat.contains("Immediately answer"));

        let analyze = build_mode_contract(BuildSubmode::Analyze);
        assert!(analyze.contains("Gather context read-only"));
        assert!(analyze.contains("Avoid heavy/full-repo scans"));

        let fast_code = build_mode_contract(BuildSubmode::FastCode);
        assert!(fast_code.contains("1-3 steps without gathering extra information"));
        assert!(fast_code.contains("Do not create tests unless explicitly requested"));

        let code = build_mode_contract(BuildSubmode::Code);
        assert!(code.contains("Define Test Strategy & Prepare Tests"));
        assert!(code.contains("NEVER bypass or weaken failed tests by:"));
        assert!(code.contains("@Ignored/@Disabled"));
        assert!(code.contains("-DskipTests"));
        assert!(code.contains("--testPathIgnorePatterns"));
        assert!(code.contains("Run the application (when applicable)"));

        let run_verify = build_mode_contract(BuildSubmode::RunVerify);
        assert!(run_verify.contains("pwd, ls, or date"));
        assert!(run_verify.contains("If the command executed successfully"));

        let setup = build_mode_contract(BuildSubmode::Setup);
        assert!(setup.contains("DO NOT GUESS"));
        assert!(setup.contains("All commands must be non-interactive"));

        let niche = build_mode_contract(BuildSubmode::Niche);
        assert!(niche.contains("use this contract only"));
        assert!(niche.contains("numeric success metrics"));
    }

    #[test]
    fn single_mode_selection_contract_is_compact() {
        let selection = ModeSelection::single(TurnMode::Build(BuildSubmode::Analyze));

        let rendered = build_selection_contract(&selection);

        assert!(rendered.starts_with(MODE_SELECTION_BASE_CONTRACT));
        assert!(rendered.contains("You are operating in [ANALYZE] mode."));
        assert!(!rendered.contains("Persisted mode family"));
    }

    #[test]
    fn multi_mode_selection_contract_renders_selected_and_switch_targets() {
        let selection = ModeSelection::new(
            TurnMode::Build(BuildSubmode::Code),
            super::super::types::ModeFamily::CodeTask,
        );

        let rendered = build_selection_contract(&selection);

        assert!(rendered.contains("Selected mode: [CODE]"));
        assert!(rendered.contains("Persisted mode family: `code_task`"));
        assert!(
            rendered.contains(
                "Switch targets for this family: fast_code, code, run_verify, setup, niche"
            )
        );
        assert!(rendered.contains("- [RUN_VERIFY]: run commands and report evidence"));
    }
}
