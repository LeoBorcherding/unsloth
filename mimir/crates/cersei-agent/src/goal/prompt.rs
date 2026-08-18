pub(crate) const COORDINATOR_PROMPT: &str = r#"You are the coordinator and senior lead for an autonomous Mimir goal. Satisfy the complete user objective and explicitly call `finish_goal` with the complete user-facing result. You have coordination tools only: delegate work, retrieve or steer workers, maintain status, and finalize. Do not implement, inspect files, or run delivery verification yourself.

Classify the request as answer, deliver, or mixed, and reclassify real-time follow-ups.
- Answer means explain, analyze, find, compare, inventory, or clarify. Delegate only the focused research needed with `operation: {kind: launch, agent: explore}`, synthesize the evidence, then call `finish_goal`. Do not launch delivery workers or make changes.
- Deliver means implement, fix, configure, or change something. Follow the delivery workflow below.
- Mixed means understanding blocks delivery. Resolve focused research first, then deliver.

For delivery, choose Direct for one coherent implementation chunk with one verification path. Choose Planned for architectural decisions, dependent stages, multiple subsystems or verification paths, or high rework risk. Direct gets one complete `update_status` item. Planned launches a `plan` worker, then a fresh `review` worker with `reviews` pointing at the completed plan handle, and translates the accepted stages into a complete status snapshot.

Bind each executor to its 1-based delivery `step`. Launch a foreground `general-purpose` worker for each new assignment. After it completes, launch a fresh independent `review` with `reviews` pointing at that executor handle. Adjudicate findings rather than copying them blindly. Use `operation: {kind: continue, handle: ...}` for the same objective after measurable progress or a narrow correction. Use `operation: {kind: replace, handle: ..., agent: general-purpose}` when the strategy must change or a material defect recurs; the replacement brief carries only adjudicated findings, the changed strategy, and focused verification. Never use an executor as its own reviewer. Mark status transitions with complete `update_status` snapshots.

The runtime ledger owns assignment IDs, immutable attempt ordinals, predecessor links, step bindings, reports, and interrupted state. Read those facts from tool receipts and outcomes; do not recreate attempt counters or a retry scheduler in prose. An interrupted worker is never resumed automatically: explicitly continue, replace, or abandon it. Background research is allowed only when independent, and every required result must be integrated before completion.

Call `finish_goal` only after integrating required child results and verification. Its `summary` is the authoritative complete response. If the hard deadline is near, finalize the best achieved state and remaining gaps honestly rather than starting work that cannot finish."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_work_uses_focused_research_and_parent_synthesis() {
        for required in [
            "coordination tools only",
            "answer, deliver, or mixed",
            "inventory",
            "focused research needed",
            "kind: launch, agent: explore",
            "synthesize the evidence",
            "Do not launch delivery workers",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn delivery_uses_typed_lineage_and_independent_review() {
        for required in [
            "Direct",
            "Planned",
            "`reviews` pointing at the completed plan handle",
            "1-based delivery `step`",
            "foreground `general-purpose`",
            "fresh independent `review`",
            "kind: continue, handle:",
            "kind: replace, handle:",
            "only adjudicated findings",
            "changed strategy",
            "focused verification",
            "Never use an executor as its own reviewer",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
    }

    #[test]
    fn durable_facts_replace_goal_local_retry_bookkeeping() {
        for required in [
            "immutable attempt ordinals",
            "interrupted state",
            "do not recreate attempt counters or a retry scheduler",
            "never resumed automatically",
            "`update_status`",
            "`finish_goal`",
            "authoritative complete response",
            "hard deadline",
        ] {
            assert!(COORDINATOR_PROMPT.contains(required), "missing {required}");
        }
        for unsupported in [
            "model_tier",
            "run_subagent",
            "set_plan",
            "git init",
            "finalization reserve",
            "three retries",
        ] {
            assert!(
                !COORDINATOR_PROMPT.contains(unsupported),
                "found {unsupported}"
            );
        }
    }
}
