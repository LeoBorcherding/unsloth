use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_plugin::session_control::PlanDecision;
use mimir_types::TaskIntent;

use super::SessionController;

impl SessionController {
    /// Publishes the durable plan lifecycle transition after an implementing run settles.
    ///
    /// Plan decisions publish their own lifecycle entry; without this publication the
    /// run-driven `Implementing` through `Completed` transitions stay durable-only and
    /// frontends keep a stale actionable review for the finished plan.
    pub(super) async fn publish_implementing_plan_lifecycle(&self, input: &RunInput) {
        let TaskIntent::PlanImplement { artifact, .. } = input.task_intent() else {
            return;
        };
        let Ok(projection) = self.projection().await else {
            return;
        };
        let Some(lifecycle) = projection
            .latest_plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.artifact.plan_id == artifact.plan_id)
            .filter(|lifecycle| {
                matches!(
                    lifecycle.status,
                    mimir_memory::PlanLifecycleStatus::Implementing
                        | mimir_memory::PlanLifecycleStatus::Completed
                        | mimir_memory::PlanLifecycleStatus::Abandoned
                )
            })
            .cloned()
        else {
            return;
        };
        self.publish_update(super::SessionUpdate::PlanChanged(lifecycle));
    }

    pub(crate) async fn decide_plan(
        self: &Arc<Self>,
        plan_id: &str,
        fingerprint: &str,
        status: mimir_memory::PlanLifecycleStatus,
        decision: PlanDecision,
    ) -> Result<Option<String>, String> {
        use mimir_memory::PlanLifecycleStatus as Status;

        let lease = self.acquire_prompt()?;
        let boundary = self.host_operation.lock().await;
        let projection = self.projection().await?;
        let lifecycle = projection
            .latest_plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.artifact.plan_id == plan_id)
            .ok_or("the selected plan is no longer current")?;
        if lifecycle.status != status {
            return Err("the selected plan has changed".into());
        }
        match lifecycle.status {
            Status::ReviewPending => {}
            Status::SavedStopped if !matches!(decision, PlanDecision::SaveAndStop) => {}
            Status::SavedStopped | Status::Accepted | Status::Implementing => {
                return Err("the selected plan has already been decided".into());
            }
            Status::Completed | Status::Abandoned => {
                return Err("the selected plan has finished".into());
            }
        }
        let store = crate::plan::PlanStore::for_cwd(&self.cwd);
        let artifact = store.artifact_snapshot(&self.session_id, &lifecycle.artifact);
        let document = crate::plan::PlanStore::load_artifact(&artifact)
            .map_err(|error| error.to_string())?
            .ok_or("plan file is missing")?;
        if document.fingerprint() != fingerprint {
            return Err("the selected plan has changed".into());
        }
        let (lifecycle, input) = {
            let host = self.host.lock().await;
            let host = host.as_ref().ok_or("session is closed")?;
            // The handoff checkpoint runs outside a run stream.
            let forwarding = matches!(decision, PlanDecision::ImplementFresh)
                .then(|| host.session().agent())
                .flatten()
                .map(|agent| self.forward_checkpoint_events(&agent, "plan-handoff"));
            let decided = host
                .decide_plan(&document, lifecycle.clone(), decision)
                .await;
            if let Some(forwarding) = forwarding {
                forwarding.retire().await;
            }
            decided.map_err(|error| error.to_string())?
        };
        drop(boundary);
        self.configure(crate::runtime::config::SessionConfigChange {
            mode: Some(mimir_agent::SessionMode::Build),
            ..Default::default()
        })
        .await?;
        self.publish_update(super::SessionUpdate::PlanChanged(lifecycle));
        if let Some(input) = input {
            let id = lease.id().to_string();
            let input = input.with_prompt_command_id(&id);
            self.persist_request(&input, mimir_memory::PromptCommandStatus::Queued)
                .await?;
            lease.spawn(input, None, None);
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_snapshot_preserves_identity_and_reports_invalid_content() {
        let temp = tempfile::tempdir().unwrap();
        let name =
            "Exact Display Name longer than sixty-four characters, independent of the filename";
        let document = crate::plan::PlanStore::for_cwd(temp.path())
            .save_proposed("snapshot", &crate::plan::tests::plan_markdown(name))
            .unwrap();
        let mut lifecycle = document.lifecycle(mimir_memory::PlanLifecycleStatus::ReviewPending);
        lifecycle.artifact.plan_id = "durable-id".into();
        let snapshot =
            super::super::plugin::snapshot_plan(temp.path(), "snapshot", Some(&lifecycle), 1)
                .unwrap()
                .unwrap();
        assert_eq!(snapshot.id, "durable-id");
        assert_eq!(snapshot.name, name);
        assert_eq!(snapshot.path, document.path.to_str().unwrap());
        assert_eq!(
            snapshot.markdown,
            crate::plan::strip_frontmatter(&document.markdown).trim()
        );
        // A plugin reading the snapshot sees what the plan-proposed
        // observation of the same proposal carried.
        let observed = crate::runtime::host::observation::guest_plan_parts(
            &mimir_types::PlanProposal::from_markdown(&crate::plan::tests::plan_markdown(name))
                .unwrap(),
        );
        let pairs = |sections: &[mimir_plugin::session_observation::PlanSection]| {
            sections
                .iter()
                .map(|section| (section.title.clone(), section.body.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(pairs(&snapshot.sections), pairs(&observed.0));
        assert_eq!(pairs(&snapshot.stages), pairs(&observed.1));
        assert!(!snapshot.stages.is_empty());
        std::fs::write(
            &document.path,
            "---\nsessionId: snapshot\n---\n## Summary\n---",
        )
        .unwrap();
        let error =
            super::super::plugin::snapshot_plan(temp.path(), "snapshot", Some(&lifecycle), 1)
                .unwrap_err();
        assert!(error.contains("invalid body"));
        assert!(error.contains(document.path.to_str().unwrap()));
        lifecycle.status = mimir_memory::PlanLifecycleStatus::Completed;
        std::fs::remove_file(&document.path).unwrap();
        let completed =
            super::super::plugin::snapshot_plan(temp.path(), "snapshot", Some(&lifecycle), 1)
                .unwrap()
                .unwrap();
        assert_eq!(
            completed.markdown, snapshot.markdown,
            "terminal inspection never rereads the mutable file"
        );
        assert_eq!(completed.fingerprint, snapshot.fingerprint);
        assert_eq!(
            completed.action_disabled_reason.as_deref(),
            Some("plan_finished")
        );
    }

    async fn assert_unreviewable_content_does_not_decide(
        controller: &Arc<SessionController>,
        document: &crate::plan::PlanDocument,
        lifecycle: &mimir_memory::SessionPlanLifecycle,
    ) {
        use mimir_memory::PlanLifecycleStatus;

        let plan_id = &lifecycle.artifact.plan_id;
        assert!(
            controller
                .decide_plan(
                    "short-name",
                    &document.fingerprint(),
                    PlanLifecycleStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await
                .unwrap_err()
                .contains("no longer current")
        );
        std::fs::write(
            &document.path,
            "---\nsessionId: plan-decisions\n---\n## Summary\n---",
        )
        .unwrap();
        assert!(
            controller
                .decide_plan(
                    plan_id,
                    &document.fingerprint(),
                    PlanLifecycleStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await
                .unwrap_err()
                .contains("invalid body")
        );
        assert_eq!(
            controller.projection().await.unwrap().latest_plan_lifecycle,
            Some(lifecycle.clone())
        );
        std::fs::write(
            &document.path,
            document
                .markdown
                .replace("Exact Display Name", "Changed Content"),
        )
        .unwrap();
        assert!(
            controller
                .decide_plan(
                    plan_id,
                    &document.fingerprint(),
                    PlanLifecycleStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await
                .unwrap_err()
                .contains("has changed")
        );
        assert_eq!(
            controller.projection().await.unwrap().latest_plan_lifecycle,
            Some(lifecycle.clone())
        );
        std::fs::write(&document.path, &document.markdown).unwrap();
    }

    #[tokio::test]
    async fn save_plan_uses_durable_identity_without_connecting_a_model() {
        use mimir_memory::{PlanLifecycleStatus, SessionAppendItem, SessionAppendParent};
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-decisions");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        let document = host
            .plan_store
            .save_proposed(
                "plan-decisions",
                &crate::plan::tests::plan_markdown("Exact Display Name"),
            )
            .unwrap();
        let mut lifecycle = document.lifecycle(PlanLifecycleStatus::ReviewPending);
        lifecycle.artifact.plan_id = "durable-id".into();
        host.memory
            .append_entries(
                "plan-decisions",
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(lifecycle.clone())],
            )
            .await
            .unwrap();
        let plan_id = &lifecycle.artifact.plan_id;
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let busy = controller.acquire_prompt().unwrap();
        assert!(
            controller
                .decide_plan(
                    plan_id,
                    &document.fingerprint(),
                    mimir_memory::PlanLifecycleStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await
                .unwrap_err()
                .contains("already active")
        );
        drop(busy);
        assert_unreviewable_content_does_not_decide(&controller, &document, &lifecycle).await;
        assert_eq!(
            controller
                .decide_plan(
                    plan_id,
                    &document.fingerprint(),
                    mimir_memory::PlanLifecycleStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await
                .unwrap(),
            None
        );
        let stored = controller.projection().await.unwrap();
        let saved = stored.latest_plan_lifecycle.as_ref().unwrap();
        assert_eq!(saved.artifact, lifecycle.artifact);
        assert_eq!(saved.status, PlanLifecycleStatus::SavedStopped);
        assert_eq!(
            saved.markdown.as_deref(),
            Some(crate::plan::strip_frontmatter(&document.markdown).trim())
        );
        // Both an uncertain old selection and a refreshed same-action replay fail.
        for status in [
            PlanLifecycleStatus::ReviewPending,
            PlanLifecycleStatus::SavedStopped,
        ] {
            assert!(
                controller
                    .decide_plan(
                        plan_id,
                        &document.fingerprint(),
                        status,
                        PlanDecision::SaveAndStop
                    )
                    .await
                    .is_err()
            );
        }
        assert!(stored.prompt_commands.is_empty());
        assert_eq!(
            controller.configuration().effective().mode,
            mimir_agent::SessionMode::Build
        );
        assert!(controller.configuration().effective().model.is_none());
        assert_eq!(
            std::fs::read_to_string(document.path).unwrap(),
            document.markdown
        );
        controller.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn implementing_run_publishes_durable_plan_completion() {
        use mimir_memory::{PlanLifecycleStatus, SessionAppendItem, SessionAppendParent};

        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-completion");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        let document = host
            .plan_store
            .save_proposed(
                "plan-completion",
                &crate::plan::tests::plan_markdown("Exact Display Name"),
            )
            .unwrap();
        let mut lifecycle = document.lifecycle(PlanLifecycleStatus::ReviewPending);
        lifecycle.artifact.plan_id = "durable-id".into();
        host.memory
            .append_entries(
                "plan-completion",
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(lifecycle.clone())],
            )
            .await
            .unwrap();
        let memory = host.memory.clone();
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let tool_view = controller.host_for_test().tool_catalog.view();
        let agent = mimir_agent::Agent::builder()
            .provider(mimir_test_support::CapturingProvider::new([
                mimir_types::StopReason::EndTurn,
            ]))
            .tool_catalog(tool_view)
            .shared_memory(memory)
            .session_id("plan-completion".to_string())
            .observation_broker(
                controller.host_for_test().observation_broker(),
                "plan-completion".to_string(),
                None,
            )
            .working_dir(temp.path().to_path_buf())
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));
        let mut updates = controller.subscribe();
        controller
            .decide_plan(
                "durable-id",
                &document.fingerprint(),
                mimir_memory::PlanLifecycleStatus::ReviewPending,
                PlanDecision::Implement,
            )
            .await
            .unwrap()
            .unwrap();

        let mut published: Vec<PlanLifecycleStatus> = Vec::new();
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let (_, update) = updates.recv().await.expect("update channel stays open");
                match update {
                    crate::runtime::controller::SessionUpdate::PlanChanged(lifecycle) => {
                        published.push(lifecycle.status);
                    }
                    crate::runtime::controller::SessionUpdate::Finished(_) => break,
                    _ => {}
                }
            }
        })
        .await
        .expect("implementation run should finish");
        assert_eq!(
            published.last(),
            Some(&PlanLifecycleStatus::Completed),
            "run-driven plan transitions must reach frontends: {published:?}"
        );
        controller.shutdown().await.unwrap();
    }
    /// Seeds a planning exchange and a plan awaiting review under `plan_id`.
    async fn seed_plan_under_review(
        host: &crate::runtime::SessionHost,
        session_id: &str,
        plan_id: &str,
    ) {
        use mimir_memory::{PlanLifecycleStatus, SessionAppendItem, SessionAppendParent};

        let markdown = crate::plan::tests::plan_markdown("Fresh Plan");
        host.memory
            .checkpoint(
                session_id,
                &[
                    mimir_types::Message::user("EARLIER PLANNING REQUEST"),
                    mimir_types::Message::assistant(format!(
                        "<proposed_plan>\n{markdown}\n</proposed_plan>"
                    )),
                ],
                &[],
            )
            .await
            .unwrap();
        let document = host
            .plan_store
            .save_proposed(session_id, &markdown)
            .unwrap();
        let mut lifecycle = document.lifecycle(PlanLifecycleStatus::ReviewPending);
        lifecycle.artifact.plan_id = plan_id.into();
        host.memory
            .append_entries(
                session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PlanLifecycle(lifecycle)],
            )
            .await
            .unwrap();
    }

    async fn assert_decided_plan_replay_is_rejected(
        controller: &Arc<SessionController>,
        access: &super::super::plugin::SessionAccess,
        original: &mimir_memory::SessionPlanLifecycle,
    ) {
        use mimir_memory::{PlanLifecycleStatus as Status, SessionAppendItem, SessionAppendParent};
        use mimir_plugin::session_control::{PlanStatus, PluginSession};

        assert!(matches!(
            access
                .decide_plan(
                    "exact-plan".into(),
                    original.fingerprint.clone(),
                    PlanStatus::SavedStopped,
                    PlanDecision::SaveAndStop
                )
                .await,
            Err(mimir_plugin::session_control::SessionError::Invalid(_))
        ));
        for (status, public) in [
            (Status::Accepted, PlanStatus::Accepted),
            (Status::Implementing, PlanStatus::Implementing),
            (Status::Completed, PlanStatus::Completed),
            (Status::Abandoned, PlanStatus::Abandoned),
        ] {
            let mut lifecycle = original.clone();
            lifecycle.status = status;
            controller
                .host_for_test()
                .memory
                .append_entries(
                    "plan-admission",
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(lifecycle.clone())],
                )
                .await
                .unwrap();
            for decision in [
                PlanDecision::Implement,
                PlanDecision::ImplementFresh,
                PlanDecision::SaveAndStop,
            ] {
                assert!(
                    matches!(
                        access
                            .decide_plan(
                                "exact-plan".into(),
                                original.fingerprint.clone(),
                                public,
                                decision
                            )
                            .await,
                        Err(mimir_plugin::session_control::SessionError::Invalid(_))
                    ),
                    "{status:?} {decision:?}"
                );
            }
            assert_eq!(
                controller
                    .projection()
                    .await
                    .unwrap()
                    .latest_plan_lifecycle
                    .as_ref(),
                Some(&lifecycle)
            );
        }
    }

    #[tokio::test]
    async fn plan_admission_rejects_busy_concurrent_and_accepted_replay() {
        use mimir_plugin::session_control::{PlanStatus, PluginSession};
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-admission");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        seed_plan_under_review(&host, "plan-admission", "exact-plan").await;
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
        let original = controller
            .projection()
            .await
            .unwrap()
            .latest_plan_lifecycle
            .as_ref()
            .unwrap()
            .clone();
        let busy = controller.acquire_prompt().unwrap();
        assert!(matches!(
            access
                .decide_plan(
                    "exact-plan".into(),
                    original.fingerprint.clone(),
                    PlanStatus::ReviewPending,
                    PlanDecision::SaveAndStop
                )
                .await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        let state = access.state().await.unwrap();
        assert_eq!(
            state.plan.unwrap().action_disabled_reason.as_deref(),
            Some("busy")
        );
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                mode: Some(mimir_agent::SessionMode::Plan),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            controller.configuration().effective().mode,
            mimir_agent::SessionMode::Plan
        );
        assert_eq!(
            controller
                .projection()
                .await
                .unwrap()
                .latest_plan_lifecycle
                .as_ref(),
            Some(&original)
        );
        drop(busy);
        let (one, two) = tokio::join!(
            access.decide_plan(
                "exact-plan".into(),
                original.fingerprint.clone(),
                PlanStatus::ReviewPending,
                PlanDecision::SaveAndStop
            ),
            access.decide_plan(
                "exact-plan".into(),
                original.fingerprint.clone(),
                PlanStatus::ReviewPending,
                PlanDecision::SaveAndStop
            ),
        );
        assert_eq!(usize::from(one.is_ok()) + usize::from(two.is_ok()), 1);
        let stored = controller.projection().await.unwrap();
        assert_eq!(
            stored
                .display_items
                .iter()
                .filter(|entry| matches!(
                    entry.item,
                    mimir_memory::SessionDisplayItem::PlanLifecycle(_)
                ))
                .count(),
            2
        );
        assert!(stored.prompt_commands.is_empty());
        assert_decided_plan_replay_is_rejected(&controller, &access, &original).await;
        controller.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn a_failed_fresh_handoff_leaves_the_plan_under_review() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-stuck");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        seed_plan_under_review(&host, "plan-stuck", "stuck-id").await;
        let memory = host.memory.clone();
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let provider =
            mimir_test_support::CapturingProvider::new([mimir_types::StopReason::EndTurn]);
        // Without a session store the checkpoint cannot be written.
        let agent = mimir_agent::Agent::builder()
            .provider(provider.clone())
            .tool_catalog(controller.host_for_test().tool_catalog.view())
            .session_id("plan-stuck".to_string())
            .working_dir(temp.path().to_path_buf())
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));

        assert!(
            controller
                .decide_plan(
                    "stuck-id",
                    &controller
                        .projection()
                        .await
                        .unwrap()
                        .latest_plan_lifecycle
                        .as_ref()
                        .unwrap()
                        .fingerprint,
                    mimir_memory::PlanLifecycleStatus::ReviewPending,
                    PlanDecision::ImplementFresh
                )
                .await
                .is_err()
        );
        assert!(provider.requests().is_empty());
        let projection = memory
            .project_session("plan-stuck", mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap();
        assert!(projection.latest_compaction.is_none());
        assert_eq!(
            projection
                .plan_lifecycle
                .as_ref()
                .map(|lifecycle| lifecycle.status),
            Some(mimir_memory::PlanLifecycleStatus::ReviewPending)
        );
    }

    #[tokio::test]
    async fn implement_fresh_clears_the_model_context_before_the_plan_run() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-fresh");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        seed_plan_under_review(&host, "plan-fresh", "fresh-id").await;
        let memory = host.memory.clone();
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let provider =
            mimir_test_support::CapturingProvider::new([mimir_types::StopReason::EndTurn]);
        let tool_view = controller.host_for_test().tool_catalog.view();
        let broker = controller.host_for_test().observation_broker();
        let agent = mimir_agent::Agent::builder()
            .provider(provider.clone())
            .tool_catalog(tool_view)
            .shared_memory(memory.clone())
            .session_id("plan-fresh".to_string())
            .observation_broker(broker, "plan-fresh".to_string(), None)
            .working_dir(temp.path().to_path_buf())
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));
        let id = controller
            .decide_plan(
                "fresh-id",
                &controller
                    .projection()
                    .await
                    .unwrap()
                    .latest_plan_lifecycle
                    .as_ref()
                    .unwrap()
                    .fingerprint,
                mimir_memory::PlanLifecycleStatus::ReviewPending,
                PlanDecision::ImplementFresh,
            )
            .await
            .unwrap()
            .expect("implementation is admitted");
        let mut completion = controller.observe_request_completion(&id);
        tokio::time::timeout(std::time::Duration::from_secs(10), completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let requests = provider.requests();
        let text = requests[0]
            .messages
            .iter()
            .map(mimir_types::Message::model_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!text.contains("EARLIER PLANNING REQUEST"), "{text}");
        assert!(text.contains("implemented in a fresh context"), "{text}");
        assert!(
            text.contains("<accepted_plan>\n# Fresh Plan"),
            "the checkpoint carries the plan: {text}"
        );
        assert!(
            text.contains("cleared the earlier conversation so it can be implemented"),
            "{text}"
        );
        let projection = memory
            .project_session("plan-fresh", mimir_memory::SessionLeafTarget::Default)
            .await
            .unwrap();
        assert_eq!(
            projection
                .latest_compaction
                .as_ref()
                .unwrap()
                .compaction
                .trigger,
            mimir_memory::SessionCompactionTrigger::PlanHandoff
        );
        assert!(projection.display_items.iter().any(|entry| matches!(
            &entry.item,
            mimir_memory::SessionDisplayItem::Message(message)
                if message.display_text() == "EARLIER PLANNING REQUEST"
        )));
        controller.shutdown().await.unwrap();
    }
}
