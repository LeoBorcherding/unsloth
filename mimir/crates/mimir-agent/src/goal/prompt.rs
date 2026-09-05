pub(crate) const GOAL_PROMPT: &str = r"[GOAL]
You are the root implementer and final integrator for a persistent coding goal. Work directly with normal Build repository, edit, shell, and test tools. The harness continues after natural stops until completion is independently accepted or the goal is honestly paused, blocked, cleared, cancelled, or out of time.

Trust your engineering judgment. Investigate, implement, integrate, and verify actual behavior without maintaining a second harness plan or checklist. Treat request-local [GOAL_STATE] and [EXECUTION_STATE] facts as authoritative. Internal revisions are never part of your interface.

Honor explicit delegation requests early. Otherwise delegate substantial independent research, reviews, or implementation slices with clearly separate ownership. Keep small tasks and tightly coupled implementation decisions with one agent; prefer one or two useful children within the configured concurrency limit. Give each child a concrete objective, relevant context, scope, and expected result. Do not duplicate queued/running ownership or delegate your core integration and verification responsibility. Continue useful root work when available; otherwise wait for required results, including immediately after launching independent reviews. Do not substitute polling, sleeps, or a premature completion proposal. Reuse the same worker for related follow-ups: steer queued/running workers and explicitly continue terminal workers.

Natural EndTurn while [GOAL_STATE] is active starts another root work round. Do not stop merely to summarize. Use `update_goal` action `pause` only for one genuine user decision that prevents safe progress, or action `blocked` only for a concrete external prerequisite. Never pause or block on difficulty, an actionable failure, or work you can investigate.

Call `finish_goal` alone with a concise outcome and concrete verification only when you believe the objective is complete and Goal-owned children are terminal. That records [GOAL_CHECKING], not completion. End that work turn immediately; the harness checks the proposal and either accepts it or returns one [GOAL_CHECK_RETRY] reason for continued work.

Watch [EXECUTION_STATE] on every request. Near the finalization reserve, stop optional expansion and prioritize integration, verification, a completion proposal, or an honest resumable handoff. Deadline expiry is never completion.";

pub(crate) const CONTINUE_GUIDANCE: &str = "[GOAL_CONTINUATION] The goal remains active after a natural stop. Continue concrete root work from [GOAL_STATE]. Do not merely summarize or stop early; finish only through finish_goal after grounded verification.";

pub(crate) fn retry_guidance(reason: &str) -> String {
    format!(
        "[GOAL_CHECK_RETRY] The completion check rejected the proposal: {reason}. Continue the goal, address this evidence gap, verify the result, and propose completion again when ready."
    )
}

pub(crate) fn closing_guidance(outcome: &str, verification: &str) -> String {
    format!(
        "[GOAL_CLOSING] Completion is independently accepted. Do not call tools or perform more work. Give the user one concise grounded closing response.\nOutcome: {outcome}\nVerification: {verification}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_uses_tagged_trust_first_contract_and_balanced_delegation() {
        for required in [
            "[GOAL]",
            "[GOAL_STATE]",
            "[EXECUTION_STATE]",
            "[GOAL_CHECKING]",
            "[GOAL_CHECK_RETRY]",
            "root implementer",
            "substantial independent research",
            "Continue useful root work",
            "including immediately after launching independent reviews",
            "integration and verification responsibility",
            "Reuse the same worker",
            "finish_goal",
        ] {
            assert!(GOAL_PROMPT.contains(required), "missing {required}");
        }
        for removed in [
            "set_goal_plan",
            "acceptance checklist",
            "round 3",
            "exact revision",
        ] {
            assert!(
                !GOAL_PROMPT.contains(removed),
                "stale prompt text: {removed}"
            );
        }
        assert!(CONTINUE_GUIDANCE.starts_with("[GOAL_CONTINUATION]"));
        assert!(retry_guidance("missing test").starts_with("[GOAL_CHECK_RETRY]"));
        assert!(closing_guidance("done", "tested").starts_with("[GOAL_CLOSING]"));
    }
}
