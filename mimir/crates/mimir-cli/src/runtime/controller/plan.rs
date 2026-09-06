use std::sync::Arc;

use mimir_plugin::session_control::{Event, PlanDecision};

use super::SessionController;

impl SessionController {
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
            .save(
                "plan-decisions",
                "short-name",
                "# Plan\nPreserve this file.",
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
        let snapshot =
            super::super::plugin::snapshot_plan(temp.path(), "plan-decisions", Some(&lifecycle))
                .unwrap()
                .unwrap();
        assert_eq!(snapshot.id, "durable-id");
        assert_eq!(snapshot.markdown, "# Plan\nPreserve this file.");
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
                .decide_plan(&snapshot.id, PlanDecision::SaveAndStop)
                .await
                .unwrap_err()
                .contains("already active")
        );
        drop(busy);
        assert_eq!(
            controller
                .decide_plan(&snapshot.id, PlanDecision::SaveAndStop)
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
}
