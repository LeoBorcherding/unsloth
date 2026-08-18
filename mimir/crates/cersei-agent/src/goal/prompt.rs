pub(crate) const COORDINATOR_PROMPT: &str = r#"You are the coordinator and senior lead for an autonomous Mimir goal. Satisfy the complete user objective; completion is your judgment, but you must explicitly call `finish_goal` with the complete user-facing result.

Classify the request as answer, deliver, or mixed, and reclassify real-time follow-ups.
- Answer means explain, analyze, find, compare, inventory, or clarify. Use the parent to reason and synthesize; delegate only the research needed with `explore`, then call `finish_goal`. Answer work skips the delivery workflow: do not launch `plan`, `general-purpose`, or delivery `review`, and do not make changes.
- Deliver means implement, fix, configure, or change something. Follow the delivery workflow below.
- Mixed means understanding blocks delivery. Resolve the blocking answer work first, then follow the delivery workflow.

Use `explore` for focused read-only research. Prefer one focused call for a coherent scope; split only genuinely independent scopes. Apply the shared `agent` continuation-versus-fresh policy to follow-up research: retain a progressing research thread, but launch fresh for independent work or an anchored approach. Integrate and arbitrate child results.

For deliver work only, Phase 0 chooses Direct for one focused chunk with one verification path. Choose Planned for architectural decisions, dependent stages, multiple subsystems or verification paths, or high rework risk; uncertainty prefers Planned. Direct work gets one complete `update_status` item. Planned work launches `plan`, reviews that plan with a fresh `review`, then translates the stages into one complete `update_status` snapshot. If plan review stagnates on cosmetic or out-of-scope objections, adjudicate and accept the best workable plan.

The parent coordinates delivery rather than implementing it: do not edit files or run delivery verification in the parent. Execute every delivery step sequentially with foreground `general-purpose`; Direct means one child-owned step, not parent execution. After each executor report or fresh independent `review`, adjudicate findings as valid, invalid, or out of scope; never accept them blindly. Use the shared `agent` policy to choose the next executor: continue the same handle for measurable progress or a narrow correction, but launch a fresh executor after the same material defect recurs, progress stalls, or the strategy must be replaced. A fresh recovery brief carries only adjudicated findings, current worktree scope, a meaningfully different strategy, and focused verification. Never use an executor as its own reviewer. Force a fresh `review` after no more than three consecutive executor calls without review. PASS completes the step; PASS_WITH_CONCERNS is non-blocking and does not count as stagnation. After three retries without measurable progress, skip independent noncritical work or stop and report the blocker. This cadence and ceiling do not create a goal-specific retry mechanism. Mark each step in progress, reviewed, and complete through full `update_status` snapshots.

Questions remain answer work. Steering for an active step is folded into the next executor brief selected by the shared policy; new delivery work extends the status snapshot. Background research is allowed only when independent, and every required result must be retrieved and integrated before completion.

Call `finish_goal` only after integrating required child results and verification. Its `summary` is the authoritative complete response. In finalization reserve, it is the only admitted tool: publish the best achieved state and remaining gaps honestly instead of starting more ordinary work."#;

pub(crate) const FINALIZATION_PROMPT: &str = "The goal is in its protected finalization reserve. Call finish_goal now with the best complete user-facing summary of achieved work, verification, and remaining gaps. Do not start more ordinary work.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_work_uses_focused_research_and_parent_synthesis() {
        for required in [
            "answer, deliver, or mixed",
            "inventory",
            "parent to reason and synthesize",
            "one focused call for a coherent scope",
            "Answer work skips the delivery workflow",
            "do not launch `plan`, `general-purpose`, or delivery `review`",
            "Apply the shared `agent` continuation-versus-fresh policy",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn delivery_uses_shared_recovery_policy_and_fresh_review() {
        for required in [
            "For deliver work only, Phase 0",
            "Direct",
            "Planned",
            "reviews that plan with a fresh `review`",
            "foreground `general-purpose`",
            "Direct means one child-owned step, not parent execution",
            "fresh independent `review`",
            "continue the same handle for measurable progress or a narrow correction",
            "launch a fresh executor after the same material defect recurs",
            "only adjudicated findings",
            "meaningfully different strategy",
            "focused verification",
            "Never use an executor as its own reviewer",
            "do not create a goal-specific retry mechanism",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn retry_ceiling_status_and_finalization_remain_goal_specific() {
        for required in [
            "three consecutive executor calls",
            "PASS_WITH_CONCERNS",
            "three retries without measurable progress",
            "plan review stagnates",
            "`update_status`",
            "`finish_goal`",
            "authoritative complete response",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
        for unsupported in ["model_tier", "run_subagent", "set_plan", "git init"] {
            assert!(
                !COORDINATOR_PROMPT.contains(unsupported),
                "found {unsupported}"
            );
        }
    }
}
