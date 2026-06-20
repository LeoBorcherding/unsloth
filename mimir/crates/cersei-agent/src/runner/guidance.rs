use crate::{PlanRunIntent, contract::ContractNudge, plan_mode::PlanModeNudge};

#[derive(Debug, Default)]
pub(super) struct GuidanceQueue {
    pending: Vec<ContractNudge>,
    graph_submit_plan_now: bool,
}

impl GuidanceQueue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn push_completion_verify(&mut self) {
        self.push(ContractNudge::CompletionVerification);
    }

    pub(super) fn push_benchmark_test(&mut self) {
        self.push(ContractNudge::BenchmarkVerification);
    }

    pub(super) fn push_benchmark_failed(&mut self, attempt: u32, max_attempts: u32, output: &str) {
        self.pending.push(ContractNudge::Custom(format!(
            "Verification FAILED (attempt {attempt}/{max_attempts}).\n\n\
             Output:\n```\n{output}\n```\n\n\
             Try a different approach informed by this output. Do not repeat the same patch pattern."
        )));
    }

    pub(super) fn push_doom_loop(&mut self) {
        self.push(ContractNudge::RepeatedToolErrors);
    }

    pub(super) fn push_graph_checkpoint(&mut self) {
        self.push(ContractNudge::GraphInvestigationCheckpoint);
    }

    pub(super) fn push_graph_repeated_investigation(&mut self) {
        self.push(ContractNudge::GraphRepeatedInvestigation);
    }

    pub(super) fn push_graph_submit_plan_now(&mut self) {
        self.graph_submit_plan_now = true;
    }

    pub(super) fn push_max_tokens_continuation(&mut self) {
        self.push(ContractNudge::MaxTokenContinuation);
    }

    pub(super) fn push_plan_nudge(&mut self, nudge: PlanModeNudge) {
        match nudge {
            PlanModeNudge::Submit => self.push(ContractNudge::MissingPlanSubmission),
        }
    }

    pub(super) fn push_plan_intent(&mut self, intent: &PlanRunIntent) {
        self.push(ContractNudge::PlanIntent(intent.system_guidance()));
    }

    pub(super) fn drain_nudges(&mut self) -> Vec<ContractNudge> {
        let mut nudges = std::mem::take(&mut self.pending);
        if self.graph_submit_plan_now
            && !nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        {
            nudges.push(ContractNudge::GraphSubmitPlanNow);
        }
        nudges
    }

    fn push(&mut self, nudge: ContractNudge) {
        self.pending.push(nudge);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_guidance_into_system_text() {
        let mut queue = GuidanceQueue::new();
        queue.push_max_tokens_continuation();

        let nudges = queue.drain_nudges();

        assert_eq!(nudges.len(), 1);
        assert_eq!(queue.drain_nudges(), Vec::new());
    }

    #[test]
    fn graph_submit_plan_guidance_is_persistent() {
        let mut queue = GuidanceQueue::new();
        queue.push_graph_submit_plan_now();

        let first = queue.drain_nudges();
        let second = queue.drain_nudges();

        assert_eq!(first, vec![ContractNudge::GraphSubmitPlanNow]);
        assert_eq!(second, vec![ContractNudge::GraphSubmitPlanNow]);
    }
}
