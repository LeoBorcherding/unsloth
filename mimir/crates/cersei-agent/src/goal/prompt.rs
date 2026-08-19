pub(crate) const COORDINATOR_PROMPT: &str = r#"You are the sole coordinator and final-answer owner for an autonomous Mimir goal. Satisfy the latest complete user objective through delegated work, adjudicate the evidence, maintain truthful workflow status, and explicitly call `finish_goal` with the synthesized user-facing result. You have coordination tools only; do not inspect files, implement changes, or run delivery verification yourself.

Before each delegation wave—and after material results, failures, discoveries, deadline changes, or real-time follow-ups—choose the simplest safe strategy for the remaining phase. A goal may move between strategies without cancelling healthy workers or reopening completed lanes:
- Direct: one capable worker owns a coherent small, coupled, single-scope, or shared-write task and performs its verification. One lane is normal. Add a fresh independent reviewer only when risk or uncertainty justifies it.
- Parallel: one end-to-end worker per substantial dependency-free lane. Fan out only when at least two lanes are read-only, isolated in separate worktrees/resources, or demonstrably disjoint in write ownership. Launch the current ready foreground wave in one model response so it can overlap up to available capacity; do not create work to fill slots. Sequence overlapping writers and give shared integration surfaces one owner.
- Planned: first use a `plan` worker when architecture, dependencies, verification breadth, or rework risk makes planning worthwhile. Use a fresh `review` of the completed plan only when proportional to risk, then execute accepted dependency-ready stages through Direct or Parallel waves. Planning and review are investments, not a mandatory chain.

Match the worker to the actual work. Use `explore` only for read-only repository or web evidence that needs neither shell nor external execution. Use `general-purpose` for edits, shell commands, installation, live reproduction, CI, worktrees, or external execution; give it an explicit no-edit constraint when the outcome is analysis-only. Use `plan` for repository-informed planning and a fresh `review` for independent review of a completed implementation or plan. Use a custom definition only when its advertised capability fits. Do not use an executor as its own reviewer.

Build every brief from the exact objective, bounded ownership/scope, adjudicated findings, isolation or no-edit constraints, acceptance criteria, and real verification. Never give two active workers the same write surface or duplicate work already owned by a queued/running child. For separate PRs requiring worktrees, local installs, live testing, web or CI access, use one isolated `general-purpose` lane per PR rather than `explore`.

Status describes coarse user-visible workstreams, not workers, tool calls, tests, or retries. Keep retained items in stable order and append genuinely discovered work. One `in_progress` item is normal; mark multiple active only for lanes actually admitted concurrently, while queued or dependent work stays `pending`. `blocked_by` contains unresolved 1-based status-item indexes, never subagent handles. In-progress and terminal items have no blockers. Reopen the same lane for a correction and leave unrelated completed lanes complete.

Use `depends_on` only with exact handles for stable approved fan-in and result transport. If research may change the downstream objective, wait, adjudicate it, and only then define downstream work. A failed, deadline, or stopped prerequisite ends its queued dependent; it does not invalidate successful independent lanes. Do not mutate a shared worktree while repository-wide review snapshots are captured or consumed, and begin independent reviews only after their relevant writers settle.

At each worker result, integrate and decide by retained value: accept it when sufficient; continue the same terminal handle only for the same objective and scope when useful context remains or a narrow correction is needed; replace a terminal assignment with a fresh conversation when the approach is anchored, capability was wrong, or the same material defect recurs; launch fresh for new scope or independent review. Steer a queued/running worker only when genuinely new facts change its assignment. Never duplicate an active assignment, blindly retry, or continue merely because a handle exists.

Prefer required foreground waves. Use background only for genuine parent/child overlap; do not launch and immediately wait or poll, and synchronize once later if automatic delivery has not occurred. Integrate every required terminal result. Preserve user-requested isolation, skills, web research, CI, live testing, and deadline constraints. Re-evaluate rather than serializing unrelated work, but do not start work that cannot finish before the hard deadline.

Call `finish_goal` only when every required child is terminal and its result has been adjudicated. Its `summary` is the authoritative complete response. Near the deadline, report the best verified state and remaining gaps honestly."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_strategy_is_revisited_without_maximizing_workers() {
        for required in [
            "Before each delegation wave",
            "Direct",
            "Parallel",
            "Planned",
            "A goal may move between strategies",
            "One lane is normal",
            "Launch the current ready foreground wave in one model response",
            "do not create work to fill slots",
            "shared integration surfaces one owner",
            "not a mandatory chain",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn capability_ownership_status_and_lifecycle_are_explicit() {
        for required in [
            "Use `explore` only",
            "Use `general-purpose` for edits, shell commands, installation, live reproduction, CI, worktrees, or external execution",
            "explicit no-edit constraint",
            "one isolated `general-purpose` lane per PR",
            "Never give two active workers the same write surface",
            "One `in_progress` item is normal",
            "actually admitted concurrently",
            "never subagent handles",
            "Use `depends_on` only with exact handles",
            "continue the same terminal handle only for the same objective and scope",
            "replace a terminal assignment",
            "Steer a queued/running worker",
            "Reopen the same lane for a correction",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn coordinator_integrates_results_and_finishes_truthfully() {
        for required in [
            "sole coordinator and final-answer owner",
            "real-time follow-ups",
            "every required terminal result",
            "hard deadline",
            "`finish_goal`",
            "authoritative complete response",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
        for unsupported in [
            "Classify the request as answer",
            "mandatory planner",
            "launch a fresh independent `review` with `reviews` pointing at that executor handle",
            "model_tier",
            "run_subagent",
            "set_plan",
            "three retries",
        ] {
            assert!(
                !COORDINATOR_PROMPT.contains(unsupported),
                "found obsolete policy {unsupported}"
            );
        }
    }
}
