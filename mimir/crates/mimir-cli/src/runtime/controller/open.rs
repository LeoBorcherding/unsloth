use std::sync::{Arc, Mutex};

use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::runtime::config::ConfigurationError;
use crate::runtime::{RuntimeHost, SessionHost, SessionHostOpen, config::SessionConfiguration};
use color_eyre::eyre::{Report, eyre};

impl RuntimeHost {
    pub(crate) async fn open_controller(
        &self,
        mut request: SessionHostOpen,
        restore: bool,
    ) -> Result<
        (
            Arc<crate::runtime::session_registry::SessionAttachment>,
            Vec<String>,
        ),
        ConfigurationError,
    > {
        if restore && let Some(attachment) = self.sessions.get(&request.session_config.id) {
            return Ok((attachment, Vec::new()));
        }
        let opening = self
            .sessions
            .reserve(&request.session_config.id)
            .map_err(ConfigurationError::InvalidState)?;
        let runtime = self.clone();
        // The reservation tracks this owned task through process shutdown. A
        // cancelled caller cannot drop a partially composed plugin Context.
        tokio::spawn(async move {
            let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
                &request.session_config.dir,
                &request.session_config.cwd,
            ));
            let projection = if restore {
                let projection = memory
                    .resume_session(&request.session_config.id)
                    .await
                    .map_err(|error| ConfigurationError::from(Report::new(error)))?;
                request
                    .restore_selection(&projection)
                    .map_err(ConfigurationError::InvalidSelection)?;
                Some(projection)
            } else {
                None
            };
            // Headless sessions, including ones plugins open, reload explicitly.
            let watch_plugins = request.frontend != crate::runtime::SessionFrontend::Headless;
            let (mut host, warnings) = runtime
                .open_session(request, Some(memory))
                .await
                .map_err(ConfigurationError::from)?;
            let id = host.config().id.clone();
            let initialized = if let Some(projection) = &projection {
                // Plugin commands share this runtime even without a connected agent.
                host.tool_runtime
                    .line_anchors()
                    .restore_high_water(projection.line_anchor_high_water);
                if let Some(agent) = host.session().agent() {
                    agent.restore_session_projection(projection);
                }
                host.session_mut()
                    .restore_goal_projection(projection.goal.clone());
                Ok(())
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
                persisted.map_err(|error| ConfigurationError::from(Report::new(error)))
            };
            // The restored model/goal state is installed. Frontend attachment
            // reads its own exact delivery cut; do not retain another history copy.
            drop(projection);
            if let Err(error) = initialized {
                runtime.close_failed_controller(&mut host).await;
                return Err(error);
            }
            let controller = Arc::new(SessionController::new(
                runtime.clone(),
                host,
                Arc::new(Mutex::new(CancellationToken::new())),
            ));
            if watch_plugins {
                controller.watch_plugin_catalog();
            }
            let initialized = async {
                controller.persist_goal_changes().await?;
                // Fix the initial target before any attachment/request is exposed.
                let _commit = controller.observation_broker.projection_commit().await;
                let target = controller
                    .memory
                    .active_leaf_target(&controller.session_id)
                    .await
                    .map_err(|error| format!("failed to read active branch: {error}"))?;
                controller.updates.checkpoint(target);
                Ok::<_, String>(())
            }
            .await;
            if let Err(error) = initialized {
                controller.retire();
                if let Err(cleanup) = controller.shutdown().await {
                    return Err(ConfigurationError::from(eyre!(
                        "{error}; session cleanup also failed: {cleanup}"
                    )));
                }
                return Err(ConfigurationError::from(eyre!(error)));
            }
            Ok((opening.attach(controller), warnings))
        })
        .await
        .map_err(|error| ConfigurationError::from(Report::new(error)))?
    }

    async fn close_failed_controller(&self, host: &mut SessionHost) {
        if !self.close_session(host).await.completed() {
            tracing::warn!(session_id = %host.config().id, "failed session opening cleanup did not settle");
        }
    }
}

impl SessionHostOpen {
    fn restore_selection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> Result<(), String> {
        let mut selected = SessionConfiguration {
            providers: crate::runtime::config::provider_choices(&self.session_config),
            settings: self.session_config.clone(),
            selected: crate::runtime::config::EffectiveConfig {
                mode: self.mode,
                provider: self
                    .connection
                    .as_ref()
                    .map(|connection| connection.provider_id().to_string()),
                model: self
                    .connection
                    .as_ref()
                    .map(|connection| connection.model().to_string()),
                reasoning: self.session_config.thinking_effort,
            },
        };
        selected.restore_projection(projection)?;
        self.mode = selected.selected.mode;
        self.session_config.thinking_effort = selected.selected.reasoning;
        if let (Some(provider), Some(model)) =
            (&selected.selected.provider, &selected.selected.model)
        {
            self.session_config.default_provider = Some(provider.clone());
            self.session_config.default_model = Some(model.clone());
            if self.connection.as_ref().is_none_or(|connection| {
                connection.provider_id() != provider || connection.model() != model
            }) {
                self.connection = None;
                self.resolve_default = true;
            }
        }
        Ok(())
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
