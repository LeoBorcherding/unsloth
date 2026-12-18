use mimir_types::Message;

use crate::{RunInput, contract::RequestGuidance, turn_mode::acceptance::AcceptanceGuidance};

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

    pub(super) fn push_text_tool_call(&mut self) {
        self.push(RequestGuidance::TextToolCall);
    }

    pub(super) fn push_status_reminder(&mut self) {
        self.push(RequestGuidance::StatusReminder);
    }

    pub(super) fn push_goal_continuation(
        &mut self,
        record: &mimir_types::GoalRecord,
        stalled: bool,
    ) {
        self.push(RequestGuidance::Custom(crate::goal::prompt::continuation(
            record, stalled,
        )));
    }

    /// Steering an interceptor returned when the turn tried to stop.
    pub(super) fn push_steering(&mut self, steering: String) {
        if !steering.trim().is_empty() {
            self.push(RequestGuidance::Custom(steering));
        }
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
