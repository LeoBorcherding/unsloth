use std::path::PathBuf;

use cersei_agent::{SessionMode, events::SessionEvent};
use cersei_types::PlanProposal;
use color_eyre::eyre::Result;

use crate::{
    events::{EventOutcome, EventRunState, EventRunStatsSummary, EventToolSummary, PlanEventState},
    plan::PlanStore,
    session::SessionConfig,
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

    pub(in crate::headless) fn record_event(
        &mut self,
        event: &SessionEvent,
        session: &SessionConfig,
        plan_store: &PlanStore,
        mode: SessionMode,
    ) -> Result<()> {
        let outcome = EventOutcome::from_event(event);
        self.run.record_outcome(outcome, mode);
        if let EventOutcome::PlanSubmitted(update) | EventOutcome::PlanUpdated(update) = outcome
            && self.run.mode() == Some(SessionMode::Plan)
            && update.session_id == session.id
        {
            let document = plan_store.save_submitted(&session.id, update.plan)?;
            self.plan.update(update.plan, document.path);
        }
        Ok(())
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

    pub(in crate::headless) fn is_complete(&self) -> bool {
        self.run.is_complete()
    }

    pub(in crate::headless) fn tools(&self) -> &[EventToolSummary] {
        self.run.tools()
    }

    pub(in crate::headless) fn stats_summary(&self, final_text: &str) -> EventRunStatsSummary {
        self.run.stats().finish(final_text)
    }
}
