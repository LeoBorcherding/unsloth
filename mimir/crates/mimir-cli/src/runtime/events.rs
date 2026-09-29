use std::collections::{BTreeMap, VecDeque};

use color_eyre::eyre::Result;
use mimir_agent::{SessionMode, events::SessionEvent};
use mimir_memory::{
    JsonlSessionStore, PlanLifecycleStatus, SessionAppendItem, SessionAppendParent,
};

use crate::{
    events::EventOutcome,
    plan::{PlanDocument, PlanStore},
    session::SessionConfig,
};

const MAX_PENDING_PLAN_OUTCOMES: usize = 64;

/// Durable frontend-neutral handling for runtime events that require product storage.
#[derive(Debug, Default)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
pub(crate) struct SessionEventPersistence {
    plan_outcomes: BTreeMap<String, VecDeque<Option<PlanDocument>>>,

    plan_outcome_order: VecDeque<String>,
    plan_waiters: BTreeMap<String, VecDeque<tokio::sync::oneshot::Sender<Option<PlanDocument>>>>,
}

impl SessionEventPersistence {
    pub(crate) async fn apply_observation(
        &mut self,
        event: &SessionEvent,
        mode: SessionMode,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
    ) -> Result<()> {
        let Some(proposal_id) = proposal_id(event) else {
            return Ok(());
        };
        let outcome = Self::apply(event, mode, session, plan_store, session_store).await;
        let receipt = outcome.as_ref().ok().cloned().flatten();

        let completed = outcome.is_err() || receipt.is_some();
        let waiter = self
            .plan_waiters
            .get_mut(proposal_id)
            .and_then(VecDeque::pop_front);
        if self
            .plan_waiters
            .get(proposal_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_waiters.remove(proposal_id);
        }
        if let Some(waiter) = waiter {
            let _ = waiter.send(receipt);
        } else if completed {
            self.store_plan_outcome(proposal_id, receipt);
        }
        outcome.map(|_| ())
    }

    pub(crate) async fn apply(
        event: &SessionEvent,
        mode: SessionMode,
        session: &SessionConfig,
        plan_store: &PlanStore,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        let EventOutcome::PlanProposed(proposal) = EventOutcome::from_event(event) else {
            return Ok(None);
        };
        if mode != SessionMode::Plan || proposal.session_id != session.id {
            return Ok(None);
        }

        // A proposal revises the plan still under review; after a decision it
        // starts a new artifact.
        let document = match Self::plan_under_review(session, session_store).await? {
            Some(current) => plan_store.save_revision(&current, proposal.markdown)?,
            None => plan_store.save_proposed(&session.id, proposal.markdown)?,
        };
        session_store
            .append_entries(
                &session.id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(
                    document.lifecycle(PlanLifecycleStatus::ReviewPending),
                )],
            )
            .await?;
        Ok(Some(document))
    }

    pub(crate) fn plan_outcome_receipt(
        &mut self,
        proposal_id: &str,
    ) -> tokio::sync::oneshot::Receiver<Option<PlanDocument>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let outcome = self.take_plan_outcome(proposal_id);
        if self
            .plan_outcomes
            .get(proposal_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_outcomes.remove(proposal_id);
        }
        if let Some(outcome) = outcome {
            let _ = sender.send(outcome);
        } else {
            self.plan_waiters
                .entry(proposal_id.to_string())
                .or_default()
                .push_back(sender);
        }
        receiver
    }

    fn store_plan_outcome(&mut self, proposal_id: &str, outcome: Option<PlanDocument>) {
        self.plan_outcomes
            .entry(proposal_id.to_string())
            .or_default()
            .push_back(outcome);
        self.plan_outcome_order.push_back(proposal_id.to_string());

        if self.plan_outcome_order.len() > MAX_PENDING_PLAN_OUTCOMES
            && let Some(oldest_proposal_id) = self.plan_outcome_order.pop_front()
        {
            let remove_entry =
                self.plan_outcomes
                    .get_mut(&oldest_proposal_id)
                    .is_some_and(|outcomes| {
                        outcomes.pop_front();
                        outcomes.is_empty()
                    });
            if remove_entry {
                self.plan_outcomes.remove(&oldest_proposal_id);
            }
        }
    }

    #[expect(
        clippy::option_option,
        reason = "the outer option records whether an outcome arrived; the inner option records whether that outcome contains a plan"
    )]
    fn take_plan_outcome(&mut self, proposal_id: &str) -> Option<Option<PlanDocument>> {
        let outcome = self
            .plan_outcomes
            .get_mut(proposal_id)
            .and_then(VecDeque::pop_front);
        if outcome.is_some()
            && let Some(index) = self
                .plan_outcome_order
                .iter()
                .position(|pending| pending == proposal_id)
        {
            self.plan_outcome_order.remove(index);
        }
        outcome
    }

    async fn plan_under_review(
        session: &SessionConfig,
        session_store: &JsonlSessionStore,
    ) -> Result<Option<PlanDocument>> {
        let active_leaf = session_store.active_leaf_target(&session.id).await?;
        let projection = session_store
            .project_session(&session.id, active_leaf)
            .await?;
        let Some(lifecycle) = projection
            .plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
        else {
            return Ok(None);
        };
        let artifact =
            PlanStore::for_cwd(&session.cwd).artifact_snapshot(&session.id, &lifecycle.artifact);
        // An unreadable or hand-broken file under review is replaced, not fatal.
        Ok(PlanStore::load_artifact(&artifact).ok().flatten())
    }
}

fn proposal_id(event: &SessionEvent) -> Option<&str> {
    match event {
        SessionEvent::Plan(mimir_agent::events::PlanEvent::Proposed { id, .. }) => Some(id),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::PlanProposal;

    fn document(label: &str) -> PlanDocument {
        PlanDocument::from_proposal(
            "session".into(),
            mimir_types::PlanArtifactIdentity::new(label, label, label),
            std::path::PathBuf::from(format!("{label}.md")),
            None,
            String::new(),
            crate::plan::tests::proposal(label),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn proposals_revise_the_plan_under_review_and_start_fresh_after_a_decision() {
        async fn apply(
            session: &SessionConfig,
            store: &PlanStore,
            memory: &JsonlSessionStore,
            id: &str,
            name: &str,
        ) -> PlanDocument {
            let event = SessionEvent::Plan(crate::plan::tests::proposed(
                id,
                session.id.clone(),
                &crate::plan::tests::proposal(name),
            ));
            SessionEventPersistence::apply(&event, SessionMode::Plan, session, store, memory)
                .await
                .unwrap()
                .unwrap()
        }

        let temp = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(temp.path(), "plan-ownership");
        let memory = JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        memory.checkpoint(&session.id, &[], &[]).await.unwrap();
        let store = PlanStore::for_cwd(temp.path());
        let latest_slug = || async {
            memory
                .project_session(&session.id, mimir_memory::SessionLeafTarget::Default)
                .await
                .unwrap()
                .plan_lifecycle
                .as_ref()
                .unwrap()
                .artifact
                .slug
                .clone()
        };

        let mut current = apply(&session, &store, &memory, "first", "first-task").await;
        assert_eq!(latest_slug().await, current.slug);
        let revised = apply(&session, &store, &memory, "revise", "first-task-revised").await;
        assert_eq!(revised.path, current.path);
        assert_eq!(revised.display_name(), "first-task-revised");
        assert_eq!(latest_slug().await, current.slug);

        for status in [
            PlanLifecycleStatus::SavedStopped,
            PlanLifecycleStatus::Implementing,
            PlanLifecycleStatus::Completed,
            PlanLifecycleStatus::Abandoned,
        ] {
            memory
                .append_entries(
                    &session.id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(current.lifecycle(status))],
                )
                .await
                .unwrap();
            let original = std::fs::read(&current.path).unwrap();
            let next = apply(&session, &store, &memory, "next", "next-task").await;
            assert_ne!(next.path, current.path, "{status:?}");
            assert_eq!(std::fs::read(&current.path).unwrap(), original);
            assert!(next.slug.contains("next-task"));
            assert_eq!(latest_slug().await, next.slug);
            current = next;
        }

        // A plan file removed while under review is replaced, not an error.
        std::fs::remove_file(&current.path).unwrap();
        let replacement = apply(&session, &store, &memory, "replace", "replacement").await;
        assert_ne!(replacement.path, current.path);
        assert!(replacement.path.exists());
    }

    #[tokio::test]
    async fn repeated_proposal_ids_keep_plan_receipts_in_observation_order() {
        let mut persistence = SessionEventPersistence::default();
        persistence.store_plan_outcome("reused", Some(document("first")));
        persistence.store_plan_outcome("reused", Some(document("second")));

        let first = persistence
            .plan_outcome_receipt("reused")
            .await
            .unwrap()
            .unwrap();
        let second = persistence
            .plan_outcome_receipt("reused")
            .await
            .unwrap()
            .unwrap();

        assert_eq!(first.slug, "first");
        assert_eq!(second.slug, "second");
        assert!(!persistence.plan_outcomes.contains_key("reused"));
    }

    #[test]
    fn unconsumed_plan_receipts_are_bounded_and_evict_oldest_first() {
        let mut persistence = SessionEventPersistence::default();
        for index in 0..=MAX_PENDING_PLAN_OUTCOMES {
            persistence.store_plan_outcome(
                &format!("proposal-{index}"),
                Some(document(&format!("plan-{index}"))),
            );
        }

        assert_eq!(
            persistence.plan_outcome_order.len(),
            MAX_PENDING_PLAN_OUTCOMES
        );
        assert!(!persistence.plan_outcomes.contains_key("proposal-0"));
        assert_eq!(
            persistence
                .take_plan_outcome("proposal-1")
                .flatten()
                .unwrap()
                .slug,
            "plan-1"
        );
    }

    #[tokio::test]
    async fn ignored_plan_observation_without_waiter_is_not_retained() {
        let temp = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(temp.path(), "session");
        let memory = JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        let plan_store = PlanStore::for_cwd(temp.path());
        let event = SessionEvent::Plan(crate::plan::tests::proposed(
            "ignored".to_string(),
            "other-session".to_string(),
            &PlanProposal {
                name: "Ignored".to_string(),
                tabs: Vec::new(),
                delivery_steps: Vec::new(),
            },
        ));
        let mut persistence = SessionEventPersistence::default();

        persistence
            .apply_observation(&event, SessionMode::Plan, &session, &plan_store, &memory)
            .await
            .unwrap();

        assert!(persistence.plan_outcomes.is_empty());
        assert!(persistence.plan_outcome_order.is_empty());
        assert!(persistence.plan_waiters.is_empty());
    }

    #[tokio::test]
    async fn persistence_failure_remains_diagnostic_and_receipt_is_unavailable() {
        let temp = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(temp.path(), "session");
        let memory = JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        memory.checkpoint("session", &[], &[]).await.unwrap();
        std::fs::create_dir_all(temp.path().join(".mimir")).unwrap();

        std::fs::write(temp.path().join(".mimir/plans"), "not a directory").unwrap();
        let plan_store = PlanStore::for_cwd(temp.path());
        let event = SessionEvent::Plan(crate::plan::tests::proposed(
            "proposal".to_string(),
            "session".to_string(),
            &crate::plan::tests::proposal("Diagnostic only"),
        ));
        let mut persistence = SessionEventPersistence::default();
        let receipt = persistence.plan_outcome_receipt("proposal");

        let error = persistence
            .apply_observation(&event, SessionMode::Plan, &session, &plan_store, &memory)
            .await
            .expect_err("the observer should report its attributed persistence failure");

        assert!(
            error.downcast_ref::<std::io::Error>().is_some(),
            "must reach the filesystem failure: {error}"
        );
        assert_eq!(receipt.await.unwrap(), None);
        assert!(!persistence.plan_waiters.contains_key("proposal"));
    }

    #[tokio::test]
    async fn persistence_failure_before_receipt_registration_resolves_unavailable() {
        let temp = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(temp.path(), "session");
        let memory = JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        memory.checkpoint("session", &[], &[]).await.unwrap();
        std::fs::create_dir_all(temp.path().join(".mimir")).unwrap();
        std::fs::write(temp.path().join(".mimir/plans"), "not a directory").unwrap();
        let plan_store = PlanStore::for_cwd(temp.path());
        let event = SessionEvent::Plan(crate::plan::tests::proposed(
            "proposal".to_string(),
            "session".to_string(),
            &crate::plan::tests::proposal("Diagnostic only"),
        ));
        let mut persistence = SessionEventPersistence::default();

        let _ = persistence
            .apply_observation(&event, SessionMode::Plan, &session, &plan_store, &memory)
            .await
            .expect_err("the observer should report its attributed persistence failure");

        let receipt = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            persistence.plan_outcome_receipt("proposal"),
        )
        .await
        .expect("a completed persistence attempt must resolve a late receipt")
        .unwrap();
        assert_eq!(receipt, None);
        assert!(!persistence.plan_waiters.contains_key("proposal"));
    }
}
