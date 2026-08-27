use mimir_types::Message;

use crate::{RunInput, contract::RequestGuidance, turn_mode::acceptance::AcceptanceGuidance};

const MAX_TOOL_OUTCOME_GUIDANCE_ITEMS: usize = 3;
const MAX_TOOL_OUTCOME_CHARS: usize = 600;
#[derive(Debug, Default)]
pub(super) struct GuidanceQueue {
    pending: Vec<RequestGuidance>,
    acceptance: Option<RequestGuidance>,
}

impl GuidanceQueue {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn push_doom_loop(&mut self) {
        self.push(RequestGuidance::RepeatedToolErrors);
    }

    pub(super) fn push_max_tokens_continuation(&mut self) {
        self.push(RequestGuidance::MaxTokenContinuation);
    }

    pub(super) fn push_status_reminder(&mut self) {
        self.push(RequestGuidance::StatusReminder);
    }

    pub(super) fn push_goal_continuation(&mut self) {
        self.push(RequestGuidance::Custom(
            crate::goal::prompt::CONTINUE_GUIDANCE.to_string(),
        ));
    }

    pub(super) fn push_goal_retry(&mut self, reason: &str) {
        self.push(RequestGuidance::Custom(
            crate::goal::prompt::retry_guidance(reason),
        ));
    }

    pub(super) fn push_goal_closing(&mut self, outcome: &str, verification: &str) {
        self.push(RequestGuidance::Custom(
            crate::goal::prompt::closing_guidance(outcome, verification),
        ));
    }

    pub(super) fn push_tool_outcome(&mut self, guidance: impl Into<String>) {
        let guidance = trim_tool_outcome_guidance(guidance.into());
        let already_pending = self.pending.iter().any(
            |item| matches!(item, RequestGuidance::ToolOutcome(existing) if existing == &guidance),
        );
        if guidance.is_empty() || already_pending {
            return;
        }
        let existing_outcomes = self
            .pending
            .iter()
            .filter(|item| matches!(item, RequestGuidance::ToolOutcome(_)))
            .count();
        if existing_outcomes >= MAX_TOOL_OUTCOME_GUIDANCE_ITEMS {
            return;
        }
        self.push(RequestGuidance::ToolOutcome(guidance));
    }

    pub(super) fn push_acceptance_packs(&mut self, input: &RunInput, messages: &[Message]) {
        self.acceptance = AcceptanceGuidance::select(input, messages).map(|guidance| {
            RequestGuidance::AcceptancePacks {
                identifiers: guidance.identifiers(),
                text: guidance.render(),
            }
        });
    }

    pub(super) fn push_plan_intent(&mut self, input: &RunInput, cwd: &std::path::Path) {
        if let Some(guidance) = input.plan_guidance(cwd) {
            self.push(RequestGuidance::PlanIntent(guidance));
        }
    }

    pub(super) fn drain(&mut self) -> Vec<RequestGuidance> {
        let mut guidance = self.acceptance.iter().cloned().collect::<Vec<_>>();
        guidance.append(&mut self.pending);
        guidance
    }

    fn push(&mut self, guidance: RequestGuidance) {
        self.pending.push(guidance);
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
pub(super) fn guidance_trace_names(request_guidance: &[RequestGuidance]) -> Vec<String> {
    let mut names = request_guidance
        .iter()
        .map(RequestGuidance::trace_name)
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    for guidance in request_guidance {
        if let RequestGuidance::AcceptancePacks { identifiers, .. } = guidance {
            names.extend(
                identifiers
                    .iter()
                    .map(|identifier| format!("acceptance_pack:{identifier}")),
            );
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_guidance_into_system_text() {
        let mut queue = GuidanceQueue::new();
        queue.push_max_tokens_continuation();

        let guidance = queue.drain();

        assert_eq!(guidance.len(), 1);
        assert_eq!(queue.drain(), Vec::new());
    }

    #[test]
    fn tool_outcome_guidance_is_deduplicated_and_bounded() {
        let mut queue = GuidanceQueue::new();
        queue.push_tool_outcome("same guidance");
        queue.push_tool_outcome("same guidance");
        queue.push_tool_outcome("second guidance");
        queue.push_tool_outcome("third guidance");
        queue.push_tool_outcome("fourth guidance");

        let guidance = queue.drain();

        assert_eq!(guidance.len(), 3);
        assert_eq!(
            guidance
                .iter()
                .filter(|item| matches!(item, RequestGuidance::ToolOutcome(_)))
                .count(),
            3
        );
    }
    #[test]
    fn acceptance_guidance_persists_across_tool_turns() {
        let mut queue = GuidanceQueue::new();
        queue.push_acceptance_packs(&RunInput::new("Fix the React layout"), &[]);

        for _ in 0..2 {
            assert!(
                queue
                    .drain()
                    .iter()
                    .any(|guidance| matches!(guidance, RequestGuidance::AcceptancePacks { .. }))
            );
        }
    }

    #[test]
    fn status_reminder_is_request_local() {
        let mut queue = GuidanceQueue::new();
        queue.push_status_reminder();

        assert_eq!(queue.drain(), vec![RequestGuidance::StatusReminder]);
        assert!(queue.drain().is_empty());
    }
}
