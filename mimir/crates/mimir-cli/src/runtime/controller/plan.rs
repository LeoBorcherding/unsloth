use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_plugin::session_control::{Event, PlanDecision};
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
        decision: PlanDecision,
    ) -> Result<Option<String>, String> {
        let lease = self.acquire_prompt()?;
        let boundary = self.host_operation.lock().await;
        let projection = self.projection().await?;
        let lifecycle = projection
            .latest_plan_lifecycle
            .as_ref()
            .filter(|lifecycle| lifecycle.artifact.plan_id == plan_id)
            .ok_or("the selected plan is no longer current")?;
        if matches!(
            lifecycle.status,
            mimir_memory::PlanLifecycleStatus::Completed
                | mimir_memory::PlanLifecycleStatus::Abandoned
        ) {
            return Err("the selected plan has finished".into());
        }
        let store = crate::plan::PlanStore::for_cwd(&self.cwd);
        let artifact = store.artifact_snapshot(&self.session_id, &lifecycle.artifact);
        let document = crate::plan::PlanStore::load_artifact(&artifact)
            .map_err(|error| error.to_string())?
            .ok_or("plan file is missing")?;
        let (lifecycle, input) = self
            .host
            .lock()
            .await
            .as_ref()
            .ok_or("session is closed")?
            .decide_plan(&document, lifecycle.clone(), decision)
            .await
            .map_err(|error| error.to_string())?;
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
            let _ = self.api_updates.send(Event::Resync);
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
            .save_submitted("snapshot", &crate::plan::tests::proposal(name))
            .unwrap();
        let mut lifecycle = document.lifecycle(
            mimir_memory::PlanLifecycleStatus::ReviewPending,
            mimir_memory::PlanNoticeKind::Submitted,
            None,
        );
        lifecycle.artifact.plan_id = "durable-id".into();
        let snapshot =
            super::super::plugin::snapshot_plan(temp.path(), "snapshot", Some(&lifecycle))
                .unwrap()
                .unwrap();
        assert_eq!(snapshot.id, "durable-id");
        assert_eq!(snapshot.name, name);
        assert_eq!(snapshot.path, document.path.to_str().unwrap());
        assert_eq!(
            snapshot.markdown,
            crate::plan::strip_frontmatter(&document.markdown).trim()
        );
        std::fs::write(
            &document.path,
            "---\nsessionId: snapshot\n---\ninvalid body",
        )
        .unwrap();
        let error = super::super::plugin::snapshot_plan(temp.path(), "snapshot", Some(&lifecycle))
            .unwrap_err();
        assert!(error.contains("invalid body"));
        assert!(error.contains(document.path.to_str().unwrap()));
    }

    #[tokio::test]
    async fn save_plan_uses_durable_identity_without_connecting_a_model() {
        use mimir_memory::{
            PlanLifecycleStatus, PlanNoticeKind, SessionAppendItem, SessionAppendParent,
        };
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-decisions");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        let document = host
            .plan_store
            .save_submitted(
                "plan-decisions",
                &crate::plan::tests::proposal("Exact Display Name"),
            )
            .unwrap();
        let mut lifecycle = document.lifecycle(
            PlanLifecycleStatus::ReviewPending,
            PlanNoticeKind::Submitted,
            None,
        );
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
        assert!(
            controller
                .decide_plan("short-name", PlanDecision::SaveAndStop)
                .await
                .unwrap_err()
                .contains("no longer current")
        );
        let busy = controller.acquire_prompt().unwrap();
        assert!(
            controller
                .decide_plan(plan_id, PlanDecision::SaveAndStop)
                .await
                .unwrap_err()
                .contains("already active")
        );
        drop(busy);
        std::fs::write(
            &document.path,
            "---\nsessionId: plan-decisions\n---\ninvalid body",
        )
        .unwrap();
        assert!(
            controller
                .decide_plan(plan_id, PlanDecision::SaveAndStop)
                .await
                .unwrap_err()
                .contains("invalid body")
        );
        assert_eq!(
            controller.projection().await.unwrap().latest_plan_lifecycle,
            Some(lifecycle.clone())
        );
        std::fs::write(&document.path, &document.markdown).unwrap();
        assert_eq!(
            controller
                .decide_plan(plan_id, PlanDecision::SaveAndStop)
                .await
                .unwrap(),
            None
        );
        let stored = controller.projection().await.unwrap();
        let saved = stored.latest_plan_lifecycle.as_ref().unwrap();
        assert_eq!(saved.artifact, lifecycle.artifact);
        assert_eq!(saved.status, PlanLifecycleStatus::SavedStopped);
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
        use mimir_memory::{
            PlanLifecycleStatus, PlanNoticeKind, SessionAppendItem, SessionAppendParent,
        };

        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "plan-completion");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let host = crate::runtime::SessionHost::for_test(config);
        let document = host
            .plan_store
            .save_submitted(
                "plan-completion",
                &crate::plan::tests::proposal("Exact Display Name"),
            )
            .unwrap();
        let mut lifecycle = document.lifecycle(
            PlanLifecycleStatus::ReviewPending,
            PlanNoticeKind::Submitted,
            None,
        );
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
            .decide_plan("durable-id", PlanDecision::Implement)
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
}
