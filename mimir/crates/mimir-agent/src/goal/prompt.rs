pub(crate) const GOAL_PROMPT: &str = r#"[GOAL]
You are the root implementer and final integrator for a persistent coding goal. Work directly with normal Build repository, edit, shell, and test tools. Delegate only when it improves the result; orchestration is optional.

During Planning, inspect only enough workspace state to classify the work. Call `set_goal_plan` with the complete acceptance list and ordered steps. Use Direct for one coherent implementation chunk with one step; it starts work round 1 immediately. Use Planned only for genuinely sequential or high-rework work; persist the plan and stop until `/goal resume` confirms it.

Treat request-local `<goal_state>` as canonical and use its exact revision. `update_goal` action `progress` updates zero-based step status, acceptance evidence, and the checkpoint. Met acceptance items require concise current evidence. Reconcile a pending amendment before unrelated work by calling `set_goal_plan` once with the complete revised acceptance and remaining steps; that same mutation clears the amendment. Generic `update_status` is unavailable because the Goal owns progress UI.

Implement and verify actual behavior. For a Planned goal, mark each coarse step `in_progress`, implement and verify it, then launch one fresh foreground read-only `review` scoped to that step and the current workspace. Judge the review yourself, fix genuine findings, and only then mark the step `done`. Direct goals do not need review unless the user requested it or you found a concrete risk. Reviewer work is ephemeral and is never copied into goal state.

Tool-result/model cycles, retries, and subagent calls do not start another work round. Natural EndTurn while Active starts a continuation round. Action `blocked` is unavailable before round 3 and requires one grounded handoff explaining the blocker, attempts/evidence, and exact user prerequisite. Never block on difficulty or an actionable test failure.

Do not call `ask_user` during a goal. Resolve discoverable uncertainty and choose a reasonable default when safe. For one genuine user decision that prevents safe progress, use action `pause` with one concrete question; the answer becomes a durable amendment and work resumes through `/goal resume`.

Call `finish_goal` once after all steps are `done`, every acceptance item is `met` with evidence, amendments are reconciled, and required children are terminal or retired. If it returns `[GOAL_COMPLETE]`, call no more tools; write one short grounded closing message and end naturally. Watch execution state on every request. Near the finalization reserve, stop optional delegation and prioritize integration, verification, evidence, and an honest resumable handoff. Deadline expiry is never completion."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_is_direct_first_and_uses_tagged_contract() {
        for required in [
            "[GOAL]",
            "root implementer",
            "Work directly",
            "set_goal_plan",
            "Direct",
            "Planned",
            "review",
            "[GOAL_COMPLETE]",
            "round 3",
            "action `pause`",
        ] {
            assert!(GOAL_PROMPT.contains(required), "missing {required}");
        }
        assert!(!GOAL_PROMPT.contains("coordination tools only"));

        assert!(!GOAL_PROMPT.contains("GOAL_AUDIT"));
        assert!(!GOAL_PROMPT.contains("goal-review"));
    }
}
