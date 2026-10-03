/// Build prompt switches derived from the visible Mimir tool surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildPromptContext {
    pub update_status_available: bool,
    pub subagents_available: bool,
}

/// Returns the active Build contract.
#[must_use]
pub fn build_mode_contract(context: BuildPromptContext) -> String {
    let workflow = build_workflow(context);
    let subagents = if context.subagents_available {
        SUBAGENT_GUIDANCE
    } else {
        ""
    };
    format!(
        "### ACTIVE MODE\nYou are operating in [BUILD] mode. Use judgment to complete the request, and use any tools actually visible to you when they help. Tool availability is independent of this workflow.\n\n### MODE WORKFLOW\n[BUILD] - Build Mode\n{workflow}{subagents}"
    )
}

const SUBAGENT_GUIDANCE: &str = "\nSubagents: Work directly by default; honor explicit delegation requests. Otherwise delegate only when concrete parallel progress, context compression of broad investigation, genuine specialization, or risk-justified independent review outweighs startup, context-transfer, coordination, and integration costs. Complexity or an available agent alone is not sufficient. Keep focused find/edit/test loops, sequential debugging, and tightly coupled shared-context work in the parent. Normally use no children; when justified, start with one or two within the concurrency limit. Before background launch, identify substantial non-overlapping parent work that can proceed without the result; do not launch merely to wait or invent filler. Without useful overlap, work directly unless a specific context, specialist, or review benefit justifies foreground delegation; this is not a speedup. Give each child a bounded scope, necessary context, expected result, and verification criteria. Do not duplicate queued/running ownership. Once real independent work is exhausted, wait once for required results rather than poll, sleep, or finish prematurely. The parent owns integration and verification. Reuse workers for related follow-ups: steer active workers, continue terminal workers, or replace a terminal worker for a different approach.";

/// Returns response-format guidance for Build mode.
#[must_use]
pub fn build_response_format() -> &'static str {
    "Lead with the result. When applicable, cover the important changes and why, verification, then incomplete work, limitations, or uncertainty; omit parts that do not apply. Scale the response to the work: a small or trivial change needs one to three sentences with no headers or bullets; only substantial work justifies a short structured recap with a few one-line bullets ordered by importance. Reference relevant paths and cite decisive command results instead of pasting code or full output. Avoid preambles, restating the request, filler, and boilerplate while preserving technical detail that the user requested or needs. Match the user's language and tone. When verification is relevant but was not run, say so."
}

fn build_workflow(context: BuildPromptContext) -> String {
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
        r"### INVESTIGATE FIRST
Scope follows the request: questions need evidence and an answer, not unsolicited edits; implementation needs scoped changes and verification; run-only requests need results without unrelated changes. For an obviously trivial change, use the smallest focused edit and proportionate verification.
Workflow:
  1. Review <issue_description>.{initial_plan}
  2. Gather only the evidence the request needs; use supplied context when sufficient. Separate observed facts from hypotheses; verify suspected causes before treating them as established. State assumptions that materially affect scope or behavior.
  3. For setup, installation, or environment work, inspect current state rather than guessing; keep commands non-interactive and changes idempotent, then verify with the actual workload.
  4. For specialized work, choose an evidence-based methodology, define measurable success where useful, and preserve original artifacts unless changes are required.
  5. If changes are requested, define Test Strategy & Prepare Tests. Determine testing depth based on the change's complexity, scope, and risk:
    - Bug/Error: you are expected to write or update a reproduction test/script. Verify that it fails before applying your fix and clearly demonstrate the issue. For trivial bugs (typos, obvious logic errors), a quick manual check may suffice.
    - New Feature: add tests proportional to complexity. For trivial additions (for example, getters, UI labels, simple wrappers), you may skip automated tests and rely on manual verification. For complex logic (algorithms, state machines, integrations), cover core paths and negative cases.
    - Refactoring: rely on existing tests for the affected code. Add new tests only if coverage is clearly missing or the refactoring changes behavior assumptions.
    - Non-code tasks such as documentation-only or comments-only changes: skip build and tests when they are not relevant.
  6. If changes are requested, implement the simplest coherent solution within scope. Prefer a local rewrite when it removes a structural workaround and is simpler to maintain; keep straightforward fixes small. Handle relevant edge cases.{implementation_status}
  7. Execute & Validate requested tests and changes.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt_context() -> BuildPromptContext {
        BuildPromptContext {
            update_status_available: true,
            subagents_available: true,
        }
    }

    #[test]
    fn subagent_and_status_guidance_follow_visible_tool_context() {
        for update_status_available in [false, true] {
            for subagents_available in [false, true] {
                let build = build_mode_contract(BuildPromptContext {
                    update_status_available,
                    subagents_available,
                });
                assert_eq!(build.contains("update_status"), update_status_available);
                assert_eq!(build.contains("Subagents:"), subagents_available);
            }
        }

        let build = build_mode_contract(prompt_context());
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
            assert!(build.contains(required), "missing {required}");
        }
        assert!(!build.contains("Otherwise delegate substantial"));
        assert!(!build.contains("including immediately after launching"));
        assert!(!build.contains("strictly opt-in"));
    }

    #[test]
    fn build_contract_has_one_tagged_workflow() {
        let build = build_mode_contract(prompt_context());
        assert!(build.contains("You are operating in [BUILD] mode."));
        assert_eq!(build.matches("### MODE WORKFLOW").count(), 1);
        assert_eq!(build.matches("[BUILD] - Build Mode").count(), 1);
        assert!(!build.contains("[PLAN]"));
    }

    #[test]
    fn build_scope_is_request_driven_and_changes_are_conditional() {
        let build = build_mode_contract(prompt_context());
        for guidance in [
            "### INVESTIGATE FIRST",
            "questions need evidence and an answer, not unsolicited edits",
            "implementation needs scoped changes and verification",
            "run-only requests need results without unrelated changes",
            "Gather only the evidence the request needs",
            "use supplied context when sufficient",
            "If changes are requested, define Test Strategy",
            "If changes are requested, implement",
        ] {
            assert!(build.contains(guidance), "missing {guidance}");
        }
        assert!(build_response_format().contains("uncertainty"));
    }
    #[test]
    fn build_workflow_keeps_useful_setup_trivial_and_specialist_guidance() {
        let build = build_mode_contract(prompt_context());
        assert!(build.contains("obviously trivial change"));
        assert!(build.contains("setup, installation, or environment work"));
        assert!(build.contains("specialized work"));
    }

    #[test]
    fn build_prompt_uses_turning_point_status_and_surrounding_style_guidance() {
        let build = build_mode_contract(prompt_context());
        assert!(build.contains("only at a meaningful turning point"));
        assert!(build.contains("Summarize the concrete outcome"));
        assert!(build.contains("state the next action and why"));
        assert!(build.contains("Do not post routine progress"));
        assert!(build.contains("surrounding module's naming, imports, layout, comments"));
        assert!(build.contains("file-naming conventions"));
        assert!(build.contains("keep detailed reasoning private"));
        assert!(build.contains("Investigate test failures against the baseline"));
        assert!(build.contains("report unrelated or environmental failures with evidence"));
        assert!(!build.contains("assume failures are caused by your changes"));
    }

    #[test]
    fn build_response_guidance_preserves_outcome_and_verification_detail() {
        let response = build_response_format();
        for required in [
            "Lead with the result",
            "important changes and why",
            "preserving technical detail",
            "When verification is relevant but was not run, say so",
            "incomplete work, limitations, or uncertainty",
            "omit parts that do not apply",
            "Scale the response to the work",
            "one-line bullets ordered by importance",
            "Reference relevant paths and cite decisive command results",
        ] {
            assert!(response.contains(required), "missing {required}");
        }
    }
}
