use std::path::PathBuf;

use cersei_agent::{SessionMode, events::SessionEvent};
use cersei_memory::{
    JsonlSessionStore, PlanLifecycleStatus, SessionAppendItem, SessionAppendParent,
};
use cersei_types::PlanProposal;
use color_eyre::eyre::Result;

use crate::{
    events::{EventOutcome, EventRunState, EventRunStatsSummary, EventToolSummary, PlanEventState},
    plan::{PlanDocument, PlanStore},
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

    pub(in crate::headless) async fn record_event(
        &mut self,
        event: &SessionEvent,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
        mode: SessionMode,
    ) -> Result<()> {
        let outcome = EventOutcome::from_event(event);
        self.run.record_outcome(outcome, mode);
        if let EventOutcome::PlanSubmitted(update) | EventOutcome::PlanUpdated(update) = outcome
            && self.run.mode() == Some(SessionMode::Plan)
            && update.session_id == session.id
        {
            let current_document = self.resolve_plan_document(session, session_store).await?;
            let document = if let Some(current_document) = current_document.as_ref() {
                plan_store.save_submitted_document(current_document, update.plan)?
            } else {
                plan_store.save_submitted(&session.id, update.plan)?
            };
            session_store
                .append_entries(
                    &session.id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(document.lifecycle(
                        PlanLifecycleStatus::ReviewPending,
                        Some(update.id.to_string()),
                    ))],
                )
                .await?;
            self.plan.update(document);
        }
        Ok(())
    }

    async fn resolve_plan_document(
        &self,
        session: &SessionConfig,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        if let Some(document) = self
            .plan
            .document()
            .filter(|document| document.session_id == session.id && document.path.exists())
        {
            return Ok(Some(document.clone()));
        }

        let active_leaf = session_store.active_leaf_target(&session.id).await?;
        let projection = session_store
            .project_session(&session.id, active_leaf)
            .await?;
        let Some(lifecycle) = projection.plan_lifecycle.as_ref() else {
            return Ok(None);
        };
        let artifact =
            PlanStore::for_cwd(&session.cwd).artifact_snapshot(&session.id, &lifecycle.artifact);
        PlanStore::load_artifact(&artifact)
    }

    pub(in crate::headless) fn pin_primary_result(&mut self) {
        self.run.pin_primary_result();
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
