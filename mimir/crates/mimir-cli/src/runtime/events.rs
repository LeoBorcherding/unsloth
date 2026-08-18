use cersei_agent::{SessionMode, events::SessionEvent};
use cersei_memory::{
    JsonlSessionStore, PlanLifecycleStatus, SessionAppendItem, SessionAppendParent,
};
use color_eyre::eyre::Result;

use crate::{
    events::EventOutcome,
    plan::{PlanDocument, PlanStore},
    session::SessionConfig,
};

/// Durable frontend-neutral handling for runtime events that require product storage.
#[derive(Debug, Default)]
pub(crate) struct SessionEventPersistence {
    plan_document: Option<PlanDocument>,
}

impl SessionEventPersistence {
    pub(crate) async fn apply(
        &mut self,
        event: &SessionEvent,
        mode: SessionMode,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        let outcome = EventOutcome::from_event(event);
        let (update, notice_kind) = match outcome {
            EventOutcome::PlanSubmitted(update) => {
                (update, cersei_memory::PlanNoticeKind::Submitted)
            }
            EventOutcome::PlanUpdated(update) => (update, cersei_memory::PlanNoticeKind::Updated),
            _ => return Ok(None),
        };
        if mode != SessionMode::Plan || update.session_id != session.id {
            return Ok(None);
        }

        let current = self.resolve_plan_document(session, session_store).await?;
        let document = if let Some(current) = current.as_ref() {
            plan_store.save_submitted_document(current, update.plan)?
        } else {
            plan_store.save_submitted(&session.id, update.plan)?
        };
        session_store
            .append_entries(
                &session.id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(document.lifecycle(
                    PlanLifecycleStatus::ReviewPending,
                    notice_kind,
                    Some(update.id.to_string()),
                ))],
            )
            .await?;
        self.plan_document = Some(document.clone());
        Ok(Some(document))
    }

    async fn resolve_plan_document(
        &self,
        session: &SessionConfig,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        if let Some(document) = self
            .plan_document
            .as_ref()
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
}
