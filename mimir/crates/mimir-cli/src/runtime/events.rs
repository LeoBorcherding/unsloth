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
        let Some(tool_id) = plan_tool_id(event) else {
            return Ok(());
        };
        let outcome = Self::apply(event, mode, session, plan_store, session_store).await;
        let receipt = outcome.as_ref().ok().cloned().flatten();

        let completed = outcome.is_err() || receipt.is_some();
        let waiter = self
            .plan_waiters
            .get_mut(tool_id)
            .and_then(VecDeque::pop_front);
        if self
            .plan_waiters
            .get(tool_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_waiters.remove(tool_id);
        }
        if let Some(waiter) = waiter {
            let _ = waiter.send(receipt);
        } else if completed {
            self.store_plan_outcome(tool_id, receipt);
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
        let outcome = EventOutcome::from_event(event);
        let (update, notice_kind) = match outcome {
            EventOutcome::PlanSubmitted(update) => {
                (update, mimir_memory::PlanNoticeKind::Submitted)
            }
            EventOutcome::PlanUpdated(update) => (update, mimir_memory::PlanNoticeKind::Updated),
            _ => return Ok(None),
        };
        if mode != SessionMode::Plan || update.session_id != session.id {
            return Ok(None);
        }

        let document = if let Some(path) = update.artifact_path {
            let current = Self::resolve_plan_document(session, session_store, path).await?;
            plan_store.save_submitted_document(&current, update.plan)?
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
        Ok(Some(document))
    }

    pub(crate) fn plan_outcome_receipt(
        &mut self,
        tool_id: &str,
    ) -> tokio::sync::oneshot::Receiver<Option<PlanDocument>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let outcome = self.take_plan_outcome(tool_id);
        if self
            .plan_outcomes
            .get(tool_id)
            .is_some_and(VecDeque::is_empty)
        {
            self.plan_outcomes.remove(tool_id);
        }
        if let Some(outcome) = outcome {
            let _ = sender.send(outcome);
        } else {
            self.plan_waiters
                .entry(tool_id.to_string())
                .or_default()
                .push_back(sender);
        }
        receiver
    }

    fn store_plan_outcome(&mut self, tool_id: &str, outcome: Option<PlanDocument>) {
        self.plan_outcomes
            .entry(tool_id.to_string())
            .or_default()
            .push_back(outcome);
        self.plan_outcome_order.push_back(tool_id.to_string());

        if self.plan_outcome_order.len() > MAX_PENDING_PLAN_OUTCOMES
            && let Some(oldest_tool_id) = self.plan_outcome_order.pop_front()
        {
            let remove_entry =
                self.plan_outcomes
                    .get_mut(&oldest_tool_id)
                    .is_some_and(|outcomes| {
                        outcomes.pop_front();
                        outcomes.is_empty()
                    });
            if remove_entry {
                self.plan_outcomes.remove(&oldest_tool_id);
            }
        }
    }

    #[expect(
        clippy::option_option,
        reason = "the outer option records whether an outcome arrived; the inner option records whether that outcome contains a plan"
    )]
    fn take_plan_outcome(&mut self, tool_id: &str) -> Option<Option<PlanDocument>> {
        let outcome = self
            .plan_outcomes
            .get_mut(tool_id)
            .and_then(VecDeque::pop_front);
        if outcome.is_some()
            && let Some(index) = self
                .plan_outcome_order
                .iter()
                .position(|pending| pending == tool_id)
        {
            self.plan_outcome_order.remove(index);
        }
        outcome
    }

    async fn resolve_plan_document(
        session: &SessionConfig,
        session_store: &JsonlSessionStore,
        path: &std::path::Path,
    ) -> Result<PlanDocument> {
        let active_leaf = session_store.active_leaf_target(&session.id).await?;
        let projection = session_store
            .project_session(&session.id, active_leaf)
            .await?;
        let lifecycle = projection
            .plan_lifecycle
            .as_ref()
            .ok_or_else(|| color_eyre::eyre::eyre!("Plan update has no active artifact"))?;
        let artifact =
            PlanStore::for_cwd(&session.cwd).artifact_snapshot(&session.id, &lifecycle.artifact);
        color_eyre::eyre::ensure!(
            artifact.path() == path,
            "Plan update target does not match the active branch artifact"
        );
        PlanStore::load_artifact(&artifact)?
            .ok_or_else(|| color_eyre::eyre::eyre!("Plan update artifact is missing"))
    }
}

fn plan_tool_id(event: &SessionEvent) -> Option<&str> {
    match event {
        SessionEvent::Plan(
            mimir_agent::events::PlanEvent::Submitted { id, .. }
            | mimir_agent::events::PlanEvent::Updated { id, .. },
        ) => Some(id),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_agent::events::PlanEvent;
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
    #[expect(
        clippy::too_many_lines,
        reason = "the regression keeps lifecycle transitions and artifact ownership assertions together"
    )]
    async fn plan_submission_owns_its_path_across_new_tasks_and_closed_lifecycles() {
        let temp = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(temp.path(), "plan-ownership");
        let memory = JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        memory.checkpoint(&session.id, &[], &[]).await.unwrap();
        let store = PlanStore::for_cwd(temp.path());
        let proposal = PlanProposal {
            name: "first-task".into(),
            tabs: vec![mimir_types::PlanTab {
                title: "Requirements".into(),
                body: "Original scope".into(),
            }],
            delivery_steps: crate::plan::tests::proposal("first-task").delivery_steps,
        };
        let event = |id: &str, name: &str| {
            SessionEvent::Plan(PlanEvent::Submitted {
                id: id.into(),
                session_id: session.id.clone(),
                plan: PlanProposal {
                    name: name.into(),
                    ..proposal.clone()
                },
            })
        };
        let mut current = SessionEventPersistence::apply(
            &event("first", "first-task"),
            SessionMode::Plan,
            &session,
            &store,
            &memory,
        )
        .await
        .unwrap()
        .unwrap();
        for status in [
            PlanLifecycleStatus::ReviewPending,
            PlanLifecycleStatus::SavedStopped,
            PlanLifecycleStatus::Implementing,
            PlanLifecycleStatus::Completed,
            PlanLifecycleStatus::Abandoned,
        ] {
            memory
                .append_entries(
                    &session.id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(current.lifecycle(
                        status,
                        mimir_memory::PlanNoticeKind::Submitted,
                        None,
                    ))],
                )
                .await
                .unwrap();
            let original = std::fs::read(&current.path).unwrap();
            let next = SessionEventPersistence::apply(
                &event("next", "next-task"),
                SessionMode::Plan,
                &session,
                &store,
                &memory,
            )
            .await
            .unwrap()
            .unwrap();
            assert_ne!(next.path, current.path, "{status:?}");
            assert_eq!(std::fs::read(&current.path).unwrap(), original);
            assert!(next.slug.contains("next-task"));
            let stale = SessionEvent::Plan(PlanEvent::Updated {
                artifact_path: current.path.clone(),
                id: "stale".into(),
                session_id: session.id.clone(),
                plan: proposal.clone(),
            });
            assert!(
                SessionEventPersistence::apply(
                    &stale,
                    SessionMode::Plan,
                    &session,
                    &store,
                    &memory
                )
                .await
                .is_err()
            );
            assert_eq!(std::fs::read(&current.path).unwrap(), original);
            current = next;
        }
        // Updates resolve only the selected artifact, never a directory scan or a cached file.
        let updated = SessionEvent::Plan(PlanEvent::Updated {
            artifact_path: current.path.clone(),
            id: "refine".into(),
            session_id: session.id.clone(),
            plan: proposal,
        });
        let refined =
            SessionEventPersistence::apply(&updated, SessionMode::Plan, &session, &store, &memory)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(refined.path, current.path);
        std::fs::remove_file(&current.path).unwrap();
        assert!(
            SessionEventPersistence::apply(&updated, SessionMode::Plan, &session, &store, &memory)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn repeated_tool_ids_keep_plan_receipts_in_observation_order() {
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
                &format!("tool-{index}"),
                Some(document(&format!("plan-{index}"))),
            );
        }

        assert_eq!(
            persistence.plan_outcome_order.len(),
            MAX_PENDING_PLAN_OUTCOMES
        );
        assert!(!persistence.plan_outcomes.contains_key("tool-0"));
        assert_eq!(
            persistence
                .take_plan_outcome("tool-1")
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
        let event = SessionEvent::Plan(PlanEvent::Submitted {
            id: "ignored".to_string(),
            session_id: "other-session".to_string(),
            plan: PlanProposal {
                name: "Ignored".to_string(),
                tabs: Vec::new(),
                delivery_steps: Vec::new(),
            },
        });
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
        let event = SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-call".to_string(),
            session_id: "session".to_string(),
            plan: crate::plan::tests::proposal("Diagnostic only"),
        });
        let mut persistence = SessionEventPersistence::default();
        let receipt = persistence.plan_outcome_receipt("plan-call");

        let error = persistence
            .apply_observation(&event, SessionMode::Plan, &session, &plan_store, &memory)
            .await
            .expect_err("the observer should report its attributed persistence failure");

        assert!(
            error.downcast_ref::<std::io::Error>().is_some(),
            "must reach the filesystem failure: {error}"
        );
        assert_eq!(receipt.await.unwrap(), None);
        assert!(!persistence.plan_waiters.contains_key("plan-call"));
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
        let event = SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-call".to_string(),
            session_id: "session".to_string(),
            plan: crate::plan::tests::proposal("Diagnostic only"),
        });
        let mut persistence = SessionEventPersistence::default();

        let _ = persistence
            .apply_observation(&event, SessionMode::Plan, &session, &plan_store, &memory)
            .await
            .expect_err("the observer should report its attributed persistence failure");

        let receipt = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            persistence.plan_outcome_receipt("plan-call"),
        )
        .await
        .expect("a completed persistence attempt must resolve a late receipt")
        .unwrap();
        assert_eq!(receipt, None);
        assert!(!persistence.plan_waiters.contains_key("plan-call"));
    }
}
