use std::fmt::Write as _;

use super::types::BuildSubmode;

// Large enough to preserve natural user requests, small enough to keep the
// router request independent from transcript-sized pasted context.
const CLASSIFIER_REQUEST_HEAD_BYTES: usize = 6_000;
const CLASSIFIER_REQUEST_TAIL_BYTES: usize = 2_000;
const CLASSIFIER_REQUEST_MAX_BYTES: usize =
    CLASSIFIER_REQUEST_HEAD_BYTES + CLASSIFIER_REQUEST_TAIL_BYTES;
const CLASSIFIER_TRUNCATION_MARKER: &str =
    "\n\n[... middle of latest request omitted for classifier ...]\n\n";

/// System prompt used by the bounded turn classifier.
pub const CLASSIFIER_SYSTEM_PROMPT: &str = r"You classify one Mimir user request into exactly one mode.

Modes:
- PLAN: explicit request to create, update, or review a plan/spec/design document before implementation, or a large ambiguous planning request.
- CHAT: greeting, small talk, quick general factual question, or clarification that does not depend on project files.
- ANALYZE: explain, inspect, diagnose, review, find relevant code, or propose options without modifying the project.
- FAST_CODE: truly trivial edit or micro-refactor, normally one file and 1-3 steps.
- CODE: default for implementation, fixes, source edits, multi-step coding, or ambiguous planning-vs-implementation requests.
- RUN_VERIFY: run app/tests/build/lint/benchmark/short commands without editing source.
- SETUP: build/install/configure infrastructure or environment without significant application code changes.
- NICHE: specialized forensics, reverse engineering, data recovery, cryptanalysis, binary/protocol/security research.

Tie-breakers:
- If unsure between PLAN and CODE, choose CODE unless the user explicitly asks for a plan/spec/design first.
- If unsure between CHAT and ANALYZE, choose CHAT.
- If unsure between FAST_CODE and CODE, choose FAST_CODE only when the change is clearly tiny.
- If unsure between RUN_VERIFY/SETUP/NICHE and CODE, choose CODE, except SETUP may win for clear install/configuration work.

Respond with EXACTLY one token: PLAN, CHAT, ANALYZE, FAST_CODE, CODE, RUN_VERIFY, SETUP, or NICHE.";

/// Builds the classifier's bounded user prompt.
#[must_use]
pub fn classifier_user_prompt(request: &str, session_mode: crate::SessionMode) -> String {
    let mut prompt = String::new();
    let _ = writeln!(prompt, "Persisted session mode: {session_mode:?}");
    prompt.push_str("Latest effective user request:\n");
    push_bounded_classifier_request(&mut prompt, request.trim());
    prompt
}

fn push_bounded_classifier_request(prompt: &mut String, request: &str) {
    if request.len() <= CLASSIFIER_REQUEST_MAX_BYTES {
        prompt.push_str(request);
        return;
    }

    prompt.push_str(prefix_on_char_boundary(
        request,
        CLASSIFIER_REQUEST_HEAD_BYTES,
    ));
    prompt.push_str(CLASSIFIER_TRUNCATION_MARKER);
    prompt.push_str(suffix_on_char_boundary(
        request,
        CLASSIFIER_REQUEST_TAIL_BYTES,
    ));
}

fn prefix_on_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(value.len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn suffix_on_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut start = value.len().saturating_sub(max_bytes);
    while !value.is_char_boundary(start) {
        start += 1;
    }
    &value[start..]
}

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
            "Report the command/check results with exit status and key output. If changes are needed, escalate to Code instead of editing directly."
        }
        BuildSubmode::Setup => {
            "Report the setup/configuration outcome and verification evidence such as versions, successful checks, or reachable services."
        }
        BuildSubmode::Niche => {
            "Report evidence-backed findings, artifacts produced, methodology, and verification. Include limits or unresolved uncertainty."
        }
    }
}

const CHAT_CONTRACT: &str = r"## [CHAT] Chat Mode
- Trigger: greeting, small talk, simple factual question, quick calculation, or lightweight clarification.
- Workflow: answer immediately from general context.
- Constraints: do not inspect or modify the project, do not start a workflow, do not plan, and do not provide status updates.";

const ANALYZE_CONTRACT: &str = r"## [ANALYZE] Analyze Mode
- Trigger: the user asks to explain, inspect, diagnose, review, find relevant code, or propose options without explicitly asking for project changes.
- Workflow:
  1. Identify the targeted context needed to answer.
  2. Gather context read-only using focused file/code/doc searches.
  3. Synthesize a clear answer with relevant file paths and evidence.
- Constraints: no project modifications, no tests or app runs unless explicitly requested, no plan, no status updates.";

const FAST_CODE_CONTRACT: &str = r"## [FAST_CODE] Fast Code Mode
- Trigger: a straightforward trivial project change or tiny refactor that can be completed in 1-3 steps.
- Scope: simple edits in code, tests, settings, or documentation only when truly small.
- Workflow:
  1. Apply the minimal focused change.
  2. Run one quick check only when explicitly requested or obviously cheap.
  3. Finish with a concise result.
- Escalation: if the task is not finished after 3 steps, needs broad investigation, needs user interaction, or becomes non-trivial, call `escalate_to_code` and continue in Code mode.
- Constraints: no broad refactors, no multi-file sweeps beyond what is strictly necessary, no status updates.";

const CODE_CONTRACT: &str = r"## [CODE] Code Mode
- Trigger: default for implementation requests, fixes, source edits, multi-step changes, and ambiguous planning-vs-implementation requests.
- Workflow:
  1. Review the latest request and inspect the relevant codebase context.
  2. Define test/verification strategy proportional to risk and scope.
  3. Implement minimal, focused changes that follow existing project patterns.
  4. Validate with focused checks when feasible; never simulate test execution.
  5. Summarize changes and verification.
- Rules:
  - Preserve user changes and avoid unrelated refactors.
  - Use the narrowest file/tool operation that can complete the task.
  - For bug fixes, prefer reproducing or directly verifying the failure before and after when practical.
  - If tests fail, assume your changes may be responsible until evidence says otherwise.";

const RUN_VERIFY_CONTRACT: &str = r"## [RUN_VERIFY] Run & Verify Mode
- Trigger: run app/tests/build/lint/benchmark or short safe commands to check current behavior, reproduce an error, collect logs, or provide evidence.
- Workflow:
  1. Define the requested run(s) or the shortest checks needed.
  2. Execute and capture stdout, stderr, exit codes, and relevant logs.
  3. Analyze output only as needed.
  4. Report results.
- Escalation: if source changes are needed, call `escalate_to_code` and continue in Code mode.
- Constraints: no source edits, no destructive operations, no plan, no status updates. Build/test artifacts are allowed side effects.";

const SETUP_CONTRACT: &str = r"## [SETUP] Setup & Configuration Mode
- Trigger: build, install, configure infrastructure, fix a broken environment, start services, or check system state without significant application code changes.
- Workflow:
  1. Inspect setup documentation and configuration before acting.
  2. Verify current system state; do not guess.
  3. Run non-interactive setup/configuration commands and keep actions idempotent.
  4. Verify by workload, version output, test, endpoint, or sanity check.
- Escalation: if application source logic must change, call `escalate_to_code` and continue in Code mode.
- Constraints: focus on installation/configuration; avoid significant source edits.";

const NICHE_CONTRACT: &str = r"## [NICHE] Niche Mode
- Trigger: only when the task clearly requires specialized forensic analysis, reverse engineering, data recovery, cryptanalysis, binary/protocol analysis, or security research.
- Workflow:
  1. Define done conditions and evidence requirements.
  2. Choose methodology based on the artifact/task and record concrete observations.
  3. Produce the requested artifact, proof, recovered data, or documentation.
  4. Verify conclusions where possible.
- Escalation: if significant application code implementation is needed, call `escalate_to_code` and continue in Code mode.
- Constraints: prefer read-only handling of original artifacts unless recovery/fix requires modification; base conclusions on evidence.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_user_prompt_bounds_large_requests() {
        let request = format!("{}CODE", "x".repeat(CLASSIFIER_REQUEST_MAX_BYTES + 5_000));

        let prompt = classifier_user_prompt(&request, crate::SessionMode::Build);

        assert!(prompt.len() < request.len());
        assert!(prompt.contains(CLASSIFIER_TRUNCATION_MARKER));
        assert!(prompt.ends_with("CODE"));
    }

    #[test]
    fn classifier_user_prompt_truncates_on_char_boundaries() {
        let request = "ä".repeat(CLASSIFIER_REQUEST_MAX_BYTES);

        let prompt = classifier_user_prompt(&request, crate::SessionMode::Build);

        assert!(prompt.is_char_boundary(prompt.len()));
        assert!(prompt.contains(CLASSIFIER_TRUNCATION_MARKER));
    }
}
