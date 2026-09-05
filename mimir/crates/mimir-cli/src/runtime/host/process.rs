use super::{
    Arc, ConfigStore, ModelRuntimeAttachment, PluginRuntime, Result, RuntimeHost, SessionHost,
    SessionHostOpen, SessionHostShutdownOutcome, eyre, model_runtime_service,
};

impl RuntimeHost {
    pub(crate) fn from_env() -> Self {
        Self::new(ConfigStore::from_env())
    }

    pub(crate) fn new(config_store: ConfigStore) -> Self {
        Self {
            config_store: Arc::new(config_store),

            plugin_runtime: PluginRuntime::new().map(Arc::new).map_err(Arc::<str>::from),
            retired_sessions: Arc::new(tokio::sync::Mutex::new(Vec::new())),

            lifecycle: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub(crate) fn config_store(&self) -> &ConfigStore {
        &self.config_store
    }

    pub(crate) fn install_plugin(&self, source: &std::path::Path) -> Result<mimir_plugin::Package> {
        let engine = self
            .plugin_runtime
            .as_ref()
            .map_err(|error| eyre!("{error}"))?;
        engine
            .install_or_update(source, &self.config_store.agent_dir().join("plugins"))
            .map_err(|error| eyre!("{error}"))
    }

    fn swap_catalog_bound_resources(left: &mut SessionHost, right: &mut SessionHost) {
        std::mem::swap(&mut left.subagents, &mut right.subagents);
        std::mem::swap(&mut left.mcp, &mut right.mcp);
        std::mem::swap(&mut left.completion_rx, &mut right.completion_rx);
    }

    pub(crate) async fn open_session(
        &self,
        request: SessionHostOpen,
    ) -> Result<(SessionHost, Vec<String>)> {
        // Session composition carries provider and plugin initialization state across awaits.
        // Keep that state on the heap at the shared frontend boundary.
        Box::pin(SessionHost::open(self, request)).await
    }

    /// Installs a composed host as the next logical session and retains the
    /// previous host until its bounded cleanup settles.
    #[expect(
        clippy::too_many_lines,
        reason = "session replacement keeps ownership transfer, rollback, and retired-host retention ordered"
    )]
    pub(crate) async fn replace_session(
        &self,
        current: &mut SessionHost,
        mut next: SessionHost,
        preserve_context: bool,
    ) -> Result<SessionHostShutdownOutcome> {
        let _lifecycle = self.lifecycle.lock().await;
        let previously_retired_settled = self.retry_retired_sessions().await;
        if preserve_context {
            let replacement_context = std::mem::take(&mut next.context);
            let replacement_prompt_context = next.prompt_context.clone();
            let replacement_native_prompt_context = next.native_prompt_context.clone();

            let mut replacement_agent_interception = Some(std::mem::replace(
                &mut next.agent_interception,
                current.agent_interception.clone(),
            ));
            next.stage_prompt_context_from(current);

            next.commands = current.commands.clone();
            next.tool_catalog = current.tool_catalog.clone();
            next.web_search_tool = current.web_search_tool.clone();

            Self::swap_catalog_bound_resources(&mut next, current);
            let replacement_agent = match (next.connected_provider.clone(), next.session.agent()) {
                (Some(connection), Some(retired_agent)) => {
                    let (credentials, credential_warnings) = self.config_store.load_auth();
                    for warning in credential_warnings {
                        tracing::warn!(%warning, "context-preserving agent rebuild credential warning");
                    }
                    let mode = next.mode;
                    let interactive = next.interactive;
                    match next.build_agent_generation(
                        self,
                        &connection,
                        &credentials,
                        mode,
                        interactive,
                    ) {
                        Ok((agent, warnings)) => Some((agent, retired_agent, warnings)),
                        Err(error) => {
                            Self::swap_catalog_bound_resources(&mut next, current);

                            next.agent_interception = replacement_agent_interception
                                .take()
                                .expect("staged interception service should be retained");

                            next.prompt_context = replacement_prompt_context;
                            next.native_prompt_context = replacement_native_prompt_context;
                            next.context = replacement_context;
                            let _ = Self::close_host(&mut next).await;
                            return Err(error);
                        }
                    }
                }
                (None, None) => None,
                _ => {
                    Self::swap_catalog_bound_resources(&mut next, current);

                    next.agent_interception = replacement_agent_interception
                        .take()
                        .expect("staged interception service should be retained");

                    next.prompt_context = replacement_prompt_context;
                    next.native_prompt_context = replacement_native_prompt_context;
                    next.context = replacement_context;
                    let _ = Self::close_host(&mut next).await;
                    return Err(eyre!(
                        "context-preserving replacement requires agent and connection ownership to agree"
                    ));
                }
            };

            if current.connected_provider != next.connected_provider {
                let replacement_model_runtime = model_runtime_service(
                    next.connected_provider.as_ref(),
                    next.trace_recorder.clone(),
                );
                let previous_model_runtime = current.model_runtime_service.clone();
                let previous_model_mount = current
                    .model_runtime_mount
                    .take()
                    .expect("an open session owns its Model Runtime provider mount");
                previous_model_mount.retire().await;
                if previous_model_mount.stuck_retiring().await.is_some() {
                    current.model_runtime_mount = Some(previous_model_mount);
                    Self::swap_catalog_bound_resources(&mut next, current);
                    next.agent_interception = replacement_agent_interception
                        .take()
                        .expect("staged interception service should be retained");
                    next.prompt_context = replacement_prompt_context;
                    next.native_prompt_context = replacement_native_prompt_context;
                    next.context = replacement_context;
                    let _ = Self::close_host(&mut next).await;
                    return Err(eyre!("Model Runtime provider retirement did not settle"));
                }
                let replacement_model_mount = match current
                    .context
                    .mount(Arc::new(ModelRuntimeAttachment(
                        replacement_model_runtime.clone(),
                    )))
                    .await
                {
                    Ok(mount) => mount,
                    Err(error) => {
                        let rollback = current
                            .context
                            .mount(Arc::new(ModelRuntimeAttachment(previous_model_runtime)))
                            .await;
                        let error = match rollback {
                            Ok(mount) => {
                                current.model_runtime_mount = Some(mount);
                                eyre!("Model Runtime replacement failed: {error}")
                            }
                            Err(rollback) => eyre!(
                                "Model Runtime replacement failed ({error}); rollback failed ({rollback})"
                            ),
                        };
                        Self::swap_catalog_bound_resources(&mut next, current);
                        next.agent_interception = replacement_agent_interception
                            .take()
                            .expect("staged interception service should be retained");
                        next.prompt_context = replacement_prompt_context;
                        next.native_prompt_context = replacement_native_prompt_context;
                        next.context = replacement_context;
                        let _ = Self::close_host(&mut next).await;
                        return Err(error);
                    }
                };
                current.model_runtime_service = replacement_model_runtime;
                current.model_runtime_mount = Some(replacement_model_mount);
            }

            next.subagents
                .set_max_concurrent(next.session_config.subagents.max_concurrent.max(1))
                .expect("normalized session subagent concurrency is positive");

            let committed_session = next.session_config.clone();
            let committed_connection = next.connected_provider.clone();
            let committed_subagents = next.subagents.clone();
            for warning in next.commit_agent_generation_context(
                self,
                &committed_session,
                committed_connection.as_ref(),
                next.interactive,
                &committed_subagents,
            ) {
                tracing::warn!(%warning, "context-preserving catalog refresh warning");
            }
            if let Some((agent, retired_agent, warnings)) = replacement_agent {
                for warning in warnings {
                    tracing::warn!(%warning, "context-preserving agent rebuild warning");
                }
                next.session.attach_agent(Arc::new(agent));
                if !next.retire_agent_generation(retired_agent).await {
                    tracing::warn!("staged replacement agent generation is still retiring");
                }
            }
            next.preserve_mounted_context_from(current);
            replacement_context.shutdown().await;
        }
        let mut previous = std::mem::replace(current, next);
        let mut outcome = Self::close_host(&mut previous).await;
        let previous_settled = outcome.completed();
        if !previous_settled {
            self.retired_sessions.lock().await.push(previous);
        }
        outcome.retired_settled &= previously_retired_settled && previous_settled;
        Ok(outcome)
    }

    /// Closes a session and retries every predecessor retained by this invocation.
    pub(crate) async fn close_session(&self, host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let _lifecycle = self.lifecycle.lock().await;
        let mut outcome = Self::close_host(host).await;
        outcome.retired_settled &= self.retry_retired_sessions().await;
        outcome
    }

    async fn close_host(host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let mut outcome = host.shutdown().await;
        if !outcome.completed() {
            outcome = host.shutdown().await;
        }
        outcome
    }

    async fn retry_retired_sessions(&self) -> bool {
        let mut sessions = self.retired_sessions.lock().await;
        let mut retired = std::mem::take(&mut *sessions);
        for mut host in retired.drain(..) {
            if !Self::close_host(&mut host).await.completed() {
                sessions.push(host);
            }
        }
        sessions.is_empty()
    }

    #[cfg(test)]
    pub(super) async fn retired_session_count(&self) -> usize {
        self.retired_sessions.lock().await.len()
    }
}
