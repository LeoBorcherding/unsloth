use std::path::PathBuf;

use cersei_agent::{SessionMode, events::SessionEvent};
use cersei_types::PlanProposal;

use crate::{
    events::{EventOutcome, EventRunState, EventRunStatsSummary, EventToolSummary, PlanEventState},
    plan::PlanDocument,
};

#[derive(Debug, Default)]
pub(in crate::headless) struct RunState {
    run: EventRunState,
    plan: PlanEventState,
}

impl RunState {
    pub(in crate::headless) fn new() -> Self {
        Self {
            run: EventRunState::new(),
            plan: PlanEventState::default(),
        }
    }

    pub(in crate::headless) fn observe_event(
        &mut self,
        event: &SessionEvent,
        mode: SessionMode,
        plan_document: Option<PlanDocument>,
    ) {
        self.run
            .record_outcome(EventOutcome::from_event(event), mode);
        if let Some(document) = plan_document {
            self.plan.update(document);
        }
    }

    pub(in crate::headless) fn pin_primary_result(&mut self) {
        self.run.pin_primary_result();
    }

    pub(in crate::headless) fn refresh_primary_result(&mut self) {
        self.run.refresh_primary_result();
    }

    pub(in crate::headless) const fn primary_result_is_pinned(&self) -> bool {
        self.run.primary_result_is_pinned()
    }

    pub(in crate::headless) fn final_text(&self) -> String {
        self.run.final_text()
    }

    pub(in crate::headless) fn streamed_text(&self) -> &str {
        self.run.streamed_text()
    }

    pub(in crate::headless) fn output(&self) -> Option<&cersei_agent::AgentOutput> {
        self.run.output()
    }
    pub(in crate::headless) fn execution(&self) -> Option<&cersei_agent::ExecutionSummary> {
        self.run.execution()
    }

    pub(in crate::headless) const fn total_turns(&self) -> u32 {
        self.run.total_turns()
    }

    pub(in crate::headless) fn usage(&self) -> Option<&cersei_types::Usage> {
        self.run.usage()
    }

    pub(in crate::headless) fn mode(&self) -> Option<SessionMode> {
        self.run.mode()
    }

    pub(in crate::headless) fn plan(&self) -> Option<&PlanProposal> {
        self.plan.plan()
    }

    pub(in crate::headless) fn plan_path(&self) -> Option<&PathBuf> {
        self.plan.plan_path()
    }

    pub(in crate::headless) fn error(&self) -> Option<&str> {
        self.run.error()
    }

    pub(in crate::headless) fn terminal_error(&self) -> Option<&str> {
        self.error().or_else(|| {
            let deadline = self
                .output()
                .is_some_and(|output| output.stop_reason == cersei_types::StopReason::Deadline)
                || self.execution().is_some_and(|execution| {
                    execution.terminal_cause == cersei_types::ExecutionTerminalCause::Deadline
                });
            deadline.then_some("execution deadline reached")
        })
    }

    pub(in crate::headless) fn is_complete(&self) -> bool {
        self.run.is_complete()
    }

    pub(in crate::headless) fn tools(&self) -> &[EventToolSummary] {
        self.run.tools()
    }

    pub(in crate::headless) fn stats_summary(&self, final_text: &str) -> EventRunStatsSummary {
        let mut summary = self.run.stats().finish(final_text);
        if self.run.primary_result_is_pinned() {
            summary.final_output_length = final_text.len();
        }
        summary
    }
}
