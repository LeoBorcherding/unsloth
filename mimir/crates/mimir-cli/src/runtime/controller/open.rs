use std::sync::{Arc, Mutex};

use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::runtime::{RuntimeHost, SessionHost, SessionHostOpen, config::SessionConfiguration};

impl RuntimeHost {
    pub(crate) async fn open_controller(
        &self,
        request: SessionHostOpen,
        restore: bool,
    ) -> Result<
        (
            Arc<crate::runtime::session_registry::SessionAttachment>,
            Vec<String>,
        ),
        String,
    > {
        if restore && let Some(attachment) = self.sessions.get(&request.session_config.id) {
            return Ok((attachment, Vec::new()));
        }
        let opening = self.sessions.reserve(&request.session_config.id)?;
        let runtime = self.clone();
        // The reservation tracks this owned task through process shutdown. A
        // cancelled caller cannot drop a partially composed plugin Context.
        tokio::spawn(async move {
            let (mut host, warnings) = runtime
                .open_session(request)
                .await
                .map_err(|error| format!("failed to open Mimir session: {error}"))?;
            let id = host.config().id.clone();
            let projection = if restore {
                host.restore(mimir_memory::SessionLeafTarget::Default)
                    .await
                    .map(Some)
                    .map_err(|error| format!("failed to restore session: {error}"))
            } else {
                let entries = SessionConfiguration::from_host(&host, host.mode)
                    .effective()
                    .persistence_entries();
                let persisted = async {
                    host.memory().checkpoint(&id, &[], &[]).await?;
                    host.memory()
                        .append_entries(&id, mimir_memory::SessionAppendParent::Active, &entries)
                        .await?;
                    Ok::<_, mimir_types::MimirError>(())
                }
                .await;
                if persisted.is_err()
                    && let Err(error) = host.memory().delete_session(&id).await
                {
                    tracing::warn!(%error, "failed to remove partial session creation");
                }
                persisted
                    .map(|()| None)
                    .map_err(|error| format!("failed to persist new session: {error}"))
            };
            let projection = match projection {
                Ok(projection) => projection,
                Err(error) => {
                    runtime.close_failed_controller(&mut host).await;
                    return Err(error);
                }
            };
            let controller = Arc::new(SessionController::new(
                runtime.clone(),
                host,
                Arc::new(Mutex::new(CancellationToken::new())),
            ));
            let initialized = async {
                if let Some(projection) = projection.as_ref() {
                    controller.restore_branch(projection).await?;
                }
                controller.persist_goal_changes().await
            }
            .await;
            if let Err(error) = initialized {
                controller.retire();
                if let Err(cleanup) = controller.shutdown().await {
                    return Err(format!("{error}; session cleanup also failed: {cleanup}"));
                }
                return Err(error);
            }
            Ok((opening.attach(controller), warnings))
        })
        .await
        .map_err(|error| format!("session opening task failed: {error}"))?
    }

    async fn close_failed_controller(&self, host: &mut SessionHost) {
        if !self.close_session(host).await.completed() {
            tracing::warn!(session_id = %host.config().id, "failed session opening cleanup did not settle");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancelled_open_is_owned_until_process_shutdown_finishes() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "cancelled-opening");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let request = SessionHostOpen {
            session_config: config,
            mode: mimir_agent::SessionMode::Build,
            frontend: crate::runtime::SessionFrontend::Headless,
            interactive: false,
            connection: None,
            resolve_default: false,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        };
        let mut opening = Box::pin(runtime.open_controller(request, false));
        assert!(futures::poll!(&mut opening).is_pending());
        assert!(runtime.sessions.reserve("cancelled-opening").is_err());
        drop(opening);
        tokio::time::timeout(std::time::Duration::from_secs(5), runtime.shutdown())
            .await
            .unwrap()
            .unwrap();
        assert!(runtime.sessions.get("cancelled-opening").is_none());
    }
}
