use crate::{RunInput, contract::ContractNudge};

const MAX_TOOL_OUTCOME_NUDGES: usize = 3;
const MAX_TOOL_OUTCOME_CHARS: usize = 600;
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

    pub(super) fn push_tool_outcome(&mut self, guidance: impl Into<String>) {
        let guidance = trim_tool_outcome_guidance(guidance.into());
        let already_pending = self.pending.iter().any(
            |nudge| matches!(nudge, ContractNudge::ToolOutcome(existing) if existing == &guidance),
        );
        if guidance.is_empty() || already_pending {
            return;
        }
        let existing_outcomes = self
            .pending
            .iter()
            .filter(|nudge| matches!(nudge, ContractNudge::ToolOutcome(_)))
            .count();
        if existing_outcomes >= MAX_TOOL_OUTCOME_NUDGES {
            return;
        }
        self.push(ContractNudge::ToolOutcome(guidance));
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

fn trim_tool_outcome_guidance(mut guidance: String) -> String {
    guidance = guidance.split_whitespace().collect::<Vec<_>>().join(" ");
    if guidance.chars().count() <= MAX_TOOL_OUTCOME_CHARS {
        return guidance;
    }
    let mut trimmed = guidance
        .chars()
        .take(MAX_TOOL_OUTCOME_CHARS.saturating_sub(3))
        .collect::<String>();
    trimmed.push_str("...");
    trimmed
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
    fn tool_outcome_guidance_is_deduplicated_and_bounded() {
        let mut queue = GuidanceQueue::new();
        queue.push_tool_outcome("same guidance");
        queue.push_tool_outcome("same guidance");
        queue.push_tool_outcome("second guidance");
        queue.push_tool_outcome("third guidance");
        queue.push_tool_outcome("fourth guidance");

        let nudges = queue.drain_nudges();

        assert_eq!(nudges.len(), 3);
        assert_eq!(
            nudges
                .iter()
                .filter(|nudge| matches!(nudge, ContractNudge::ToolOutcome(_)))
                .count(),
            3
        );
    }
}
