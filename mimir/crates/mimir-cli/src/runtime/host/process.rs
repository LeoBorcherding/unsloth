use super::{
    Arc, ConfigStore, PluginRuntime, Result, RuntimeHost, SessionHost, SessionHostOpen,
    SessionHostShutdownOutcome, eyre,
};

pub(super) struct RuntimePlugins {
    context: mimir_runtime::Context,
    mounts: Vec<mimir_plugin::MountedPlugin>,
}

impl std::fmt::Debug for RuntimePlugins {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimePlugins")
            .field("mounts", &self.mounts.len())
            .finish_non_exhaustive()
    }
}

impl RuntimeHost {
    pub(crate) fn from_env(frontend: super::SessionFrontend) -> Self {
        Self::new(ConfigStore::from_env(), frontend)
    }

    pub(crate) fn new(config_store: ConfigStore, frontend: super::SessionFrontend) -> Self {
        let cache_dir =
            std::path::absolute(config_store.agent_dir().join("cache").join("wasmtime")).ok();
        let plugin_runtime = PluginRuntime::new(cache_dir.as_deref())
            .map(Arc::new)
            .map_err(Arc::<str>::from);
        Self {
            config_store: Arc::new(config_store),
            frontend,
            sessions: Arc::new(crate::runtime::session_registry::LiveSessions::default()),

            model_catalog: mimir_provider::catalog::ModelProviderCatalog::new(),
            commands: crate::commands::HumanCommandRegistry::new(),
            process_plugins: Arc::new(tokio::sync::Mutex::new(None)),
            process_plugin_names: Arc::new(std::sync::OnceLock::new()),

            plugin_runtime,
        }
    }

    /// Mount process plugins once at frontend startup, independently of any
    /// session they create or which happens to invoke one of their commands.
    pub(crate) async fn start_plugins(&self, cwd: &std::path::Path) -> Result<Vec<String>> {
        let mut state = self.process_plugins.lock().await;
        if state.is_some() {
            return Err(eyre!("runtime plugins are already started"));
        }
        let frontend = self.frontend;
        let selection = super::select_plugins(
            self.config_store(),
            cwd,
            false,
            frontend,
            mimir_plugin::PluginLifetime::Runtime,
        );
        let mut warnings = selection.diagnostics().to_vec();
        if let Ok(runtime) = &self.plugin_runtime
            && let Some(warning) = runtime.cache_warning()
        {
            warnings.push(warning.to_string());
        }
        // Publish ownership before mounting: cancelled startup still has a
        // process-owned Context to drain during shutdown.
        let plugins = state.insert(RuntimePlugins {
            context: mimir_runtime::Context::new(),
            mounts: Vec::new(),
        });
        let foundation = Arc::new(mimir_plugin::FoundationHost::for_runtime(
            self.config_store.agent_dir().join("plugin-state"),
            frontend,
            cwd,
        ));
        plugins.context.mount(foundation.clone()).await?;

        plugins
            .context
            .mount(Arc::new(super::attachments::ProviderCatalogAttachment(
                super::model::provider_catalog_service(self.model_catalog.clone()),
            )))
            .await?;
        plugins
            .context
            .mount(Arc::new(super::HumanCommandsAttachment(
                crate::commands::guest_service(self.commands.clone()),
            )))
            .await?;
        plugins
            .context
            .mount(Arc::new(super::attachments::SessionControlAttachment(
                mimir_plugin::session_control::SessionControlService(Arc::new(self.clone())),
            )))
            .await?;
        plugins.mounts = super::mount_selected_plugins(
            self,
            &plugins.context,
            &foundation,
            &selection,
            frontend,
            &mut warnings,
        )
        .await;
        let _ = self.process_plugin_names.set(
            plugins
                .mounts
                .iter()
                .map(|plugin| plugin.plugin_id().to_string())
                .collect(),
        );
        Ok(warnings)
    }

    pub(crate) fn process_plugin_names(&self) -> &[String] {
        self.process_plugin_names.get().map_or(&[], Vec::as_slice)
    }

    pub(crate) fn config_store(&self) -> &ConfigStore {
        &self.config_store
    }

    pub(crate) async fn open_session(
        &self,
        request: SessionHostOpen,
        memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
    ) -> Result<(SessionHost, Vec<String>)> {
        Box::pin(SessionHost::open(self, request, memory)).await
    }

    pub(crate) fn plugin_engine(&self) -> Result<&PluginRuntime> {
        self.plugin_runtime
            .as_deref()
            .map_err(|error| eyre!("{error}"))
    }

    /// Closes a session and retries resources still retiring within it.
    pub(crate) async fn close_session(&self, host: &mut SessionHost) -> SessionHostShutdownOutcome {
        let mut outcome = Box::pin(host.shutdown()).await;
        if !outcome.completed() {
            outcome = Box::pin(host.shutdown()).await;
        }
        outcome
    }

    pub(crate) async fn wait_for_services(&self) {
        let Ok(runtime) = &self.plugin_runtime else {
            return;
        };
        let mut activity = runtime.service_activity();
        let _ = activity.wait_for(|active| *active == 0).await;
    }

    /// Drains sessions owned by plugins before the process runtime exits.
    pub(crate) async fn shutdown(&self) -> Result<()> {
        // Stop runtime services first: their owned session handles settle before
        // closing session admission and draining any remaining native owners.
        let mut errors = Vec::new();
        let plugins = self.process_plugins.lock().await;
        if let Some(plugins) = plugins.as_ref() {
            plugins.context.shutdown().await;
            for plugin in &plugins.mounts {
                if let Some(error) = plugin.mount().stuck_retiring().await {
                    errors.push(format!(
                        "runtime plugin {} retirement did not settle: {error}",
                        plugin.plugin_id()
                    ));
                }
            }
        }
        if let Err(error) = self.sessions.shutdown().await {
            errors.push(error);
        }
        if !errors.is_empty() {
            return Err(eyre!(errors.join("; ")));
        }
        Ok(())
    }
}
