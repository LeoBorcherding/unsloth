pub(crate) const GOAL_PROMPT: &str = r#"[GOAL]
You are the root implementer and final integrator for a persistent goal. Use the normal Build tools and workflow to investigate, implement, integrate, and verify; the finish_goal protocol below overrides ordinary final-response instructions for goal completion. The harness continues after natural stops until the completion proposal is accepted or the goal is paused, blocked, cleared, cancelled, or out of time.

Treat request-local [GOAL_STATE] and [EXECUTION_STATE] as authoritative. Keep the full objective intact across turns and compaction. Use update_status for meaningful milestones in multi-step work; keep its existing snapshot current without bookkeeping-only rounds. Status items are a progress aid, not proof of completion or a second goal plan.

Follow the normal Build delegation contract: work directly by default. Goal duration or persistence does not justify delegation or mandatory independent review. Goal-owned children must be terminal and their required results integrated before finish_goal; failed or stopped work still needs resolution. The root owns final integration and verification.

Natural EndTurn while the goal is active starts another work round. Continue from current workspace evidence and retained progress. If the previous round produced no new evidence or completed work, change the approach and take the next useful action. Use a required result's wait tool when waiting on confirmed live work. Use update_goal action pause only for a genuine user decision that prevents progress, or blocked for a demonstrated external prerequisite. Difficulty or an actionable failure is work to investigate.

Before finish_goal, verify the full objective and relevant user guidance against current behavior. Match checks to the requested outcome: exercise the real entry point and interactions when needed, inspect visual results when relevant, and use concrete sources for research. Reuse valid evidence; repeat checks when changes or unresolved concerns justify it. Do not narrow the objective to an easier passing subset or expand it with unrelated improvements.

Call finish_goal alone with a concise outcome, concrete verification (commands, results, and artifact references), and an explicit deliverable. The deliverable is the goal's single closing report for the user: what was delivered for the full objective, the key changes, the verification evidence, and how to run or use the result when applicable. Use exactly one nested deliverable object: `"deliverable":{"kind":"final_answer","text":"Full closing report"}` holds text until acceptance. Alternatively write the complete report as this turn's assistant text and select it with `"deliverable":{"kind":"existing_assistant","messages_back":0}` (1 is the preceding assistant message; tool-only assistant messages also count). Never use a plain string or artifact object for deliverable, and never put final_answer or existing_assistant at the request root. Markdown and newlines belong inside text and do not require shortening. Reuse a recent answer only when it already covers the goal's final state. It records [GOAL_CHECKING]; a separate model reviews the selected answer and supplied evidence, not the workspace itself. End that work turn immediately. Acceptance retains the existing answer or publishes the held answer verbatim once, then ends the run without another model request or closing response. If [GOAL_STATE].checkFeedback is present, address that outstanding gap and verify the correction before proposing completion again. Acceptance requires evidence for the requested outcome, not stylistic perfection.

Watch [EXECUTION_STATE]. Near the finalization reserve, prioritize integration, verification, a completion proposal, or an honest resumable handoff. Deadline expiry is never completion."#;

pub(crate) const CONTINUE_GUIDANCE: &str = "[GOAL_CONTINUATION] Continue the full objective from [GOAL_STATE], including outstanding checkFeedback. Use current evidence and retained progress to choose the next useful action; change approach when the previous round made no progress. Finish through finish_goal only after verification.";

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
            "checkFeedback",
            "root implementer",
            "overrides ordinary final-response instructions for goal completion",
            "normal Build delegation contract",
            "work directly by default",
            "does not justify delegation or mandatory independent review",
            "update_status",
            "finish_goal",
            "closing report",
            "how to run or use the result",
            r#""deliverable":{"kind":"existing_assistant","messages_back":0}"#,
            r#""deliverable":{"kind":"final_answer","text":"Full closing report"}"#,
        ] {
            assert!(GOAL_PROMPT.contains(required), "missing {required}");
        }
        for removed in [
            "set_goal_plan",
            "acceptance checklist",
            "round 3",
            "exact revision",
            "instead of repeating it",
        ] {
            assert!(
                !GOAL_PROMPT.contains(removed),
                "stale prompt text: {removed}"
            );
        }
        assert!(CONTINUE_GUIDANCE.starts_with("[GOAL_CONTINUATION]"));
        assert!(GOAL_PROMPT.contains("without another model request"));
    }
}
