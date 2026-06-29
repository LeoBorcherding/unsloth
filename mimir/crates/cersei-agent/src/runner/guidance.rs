use crate::{RunInput, contract::ContractNudge, plan_worker::PlanModeNudge};

#[derive(Debug, Default)]
pub(super) struct GuidanceQueue {
    pending: Vec<ContractNudge>,
}

impl GuidanceQueue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn push_doom_loop(&mut self) {
        self.push(ContractNudge::RepeatedToolErrors);
    }

    pub(super) fn push_max_tokens_continuation(&mut self) {
        self.push(ContractNudge::MaxTokenContinuation);
    }

    pub(super) fn push_plan_nudge(&mut self, nudge: PlanModeNudge) {
        match nudge {
            PlanModeNudge::Submit => self.push(ContractNudge::MissingPlanSubmission),
            PlanModeNudge::PartialRefresh => self.push(ContractNudge::PlanPartialRefresh),
            PlanModeNudge::FullRefresh => self.push(ContractNudge::PlanFullRefresh),
        }
    }

    pub(super) fn push_plan_intent(&mut self, input: &RunInput) {
        if let Some(guidance) = input.plan_guidance() {
            self.push(ContractNudge::PlanIntent(guidance));
        }
    }

    pub(super) fn drain_nudges(&mut self) -> Vec<ContractNudge> {
        std::mem::take(&mut self.pending)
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
}
