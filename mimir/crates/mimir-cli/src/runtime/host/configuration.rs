//! Configuration changes retain the session's ownership and persisted branch.

use super::{RuntimeHost, SessionHost};
use crate::runtime::config::EffectiveConfig;
use color_eyre::eyre::{Result, WrapErr, eyre};
use std::sync::Arc;

impl SessionHost {
    /// Applies request-only settings while preserving the connected agent generation.
    pub(crate) async fn update_request_configuration(
        &mut self,
        effective: &EffectiveConfig,
        settings: &crate::session::SessionConfig,
        persist: bool,
    ) -> Result<bool> {
        let Some(connection) = self.connected_provider.as_ref() else {
            return Ok(false);
        };
        let Some(agent) = self.session.agent() else {
            return Ok(false);
        };
        let mut comparable = settings.clone();
        comparable.thinking_effort = self.session_config.thinking_effort;
        if comparable != self.session_config
            || effective.provider.as_deref() != Some(connection.provider_id())
            || effective.model.as_deref() != Some(connection.model())
        {
            return Ok(false);
        }
        if self.mode == effective.mode && self.session_config.thinking_effort == effective.reasoning
        {
            return Ok(true);
        }
        let options = crate::agent::reasoning_options_for_connection(
            connection,
            connection.capabilities(),
            Some(effective.reasoning),
        );
        if persist {
            self.memory()
                .append_entries(
                    &self.session_config.id,
                    mimir_memory::SessionAppendParent::Active,
                    &effective.persistence_entries(),
                )
                .await?;
        }
        agent.set_reasoning(options.reasoning_effort, options.thinking_budget);
        self.session.set_mode(effective.mode);
        self.mode = effective.mode;
        self.session_config.thinking_effort = effective.reasoning;
        self.subagents()
            .set_inherited_reasoning(effective.reasoning);
        self.refresh_persistence_context();
        Ok(true)
    }

    pub(crate) async fn apply_configuration(
        &mut self,
        runtime: &RuntimeHost,
        effective: &EffectiveConfig,
        settings: &crate::session::SessionConfig,
        persist: bool,
        cancel: Option<&tokio_util::sync::CancellationToken>,
    ) -> Result<Vec<String>> {
        let session_id = self.config().id.clone();
        let mut next_config = settings.clone();
        let (Some(provider), Some(model)) = (&effective.provider, &effective.model) else {
            if persist {
                self.memory()
                    .append_entries(
                        &session_id,
                        mimir_memory::SessionAppendParent::Active,
                        &effective.persistence_entries(),
                    )
                    .await?;
            }
            self.set_web_search_provider(settings.web_search_provider)?;
            self.subagents()
                .set_max_concurrent(next_config.subagents.max_concurrent.max(1))
                .map_err(|error| eyre!(error))?;
            self.session_config = next_config;
            self.mode = effective.mode;
            self.session.set_mode(effective.mode);
            self.session_config.thinking_effort = effective.reasoning;
            self.refresh_persistence_context();
            return Ok(Vec::new());
        };
        next_config.default_provider = Some(provider.clone());
        next_config.default_model = Some(model.clone());
        next_config.thinking_effort = effective.reasoning;

        let (credentials, _) = runtime.config_store().load_auth();
        let mut next_model_provider_registrations =
            crate::llm::connection::prepare_session_catalog(
                &mut next_config,
                runtime.model_catalog.clone(),
                &credentials,
            )
            .await?;
        let selected = crate::llm::connection::connection_for_saved_model(
            provider,
            model,
            &next_config,
            &credentials,
        )?;
        if let Some(registration) = selected
            .register_native_if_missing(
                &next_config.model_catalog.0,
                format!("native-session:{}", next_config.id),
            )
            .await?
        {
            next_model_provider_registrations.push(registration);
        }
        let (next_config, connection, agent, staged_subagents, mut warnings) = self
            .prepare_agent_generation(runtime, next_config, effective.mode)
            .await
            .wrap_err("selected config is unavailable")?;
        if connection.provider_id() != provider || connection.model() != model {
            return Err(eyre!("selected provider/model did not resolve exactly"));
        }

        self.restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
            .await
            .map_err(|error| eyre!("failed to restore rebuilt agent generation: {error}"))?;
        if cancel.is_some_and(tokio_util::sync::CancellationToken::is_cancelled) {
            return Err(eyre!("session configuration was cancelled before applying"));
        }

        if persist {
            let entries = effective.persistence_entries();
            self.memory()
                .append_entries(
                    &session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &entries,
                )
                .await
                .map_err(|error| eyre!("failed to persist config: {error}"))?;
        }
        self.set_web_search_provider(settings.web_search_provider)?;
        warnings.extend(self.commit_agent_generation_context(
            runtime,
            &next_config,
            Some(&connection),
            self.interactive,
            &staged_subagents,
        ));

        let retired_agent = self.session.agent();

        self.subagents().install_runtime_from(&staged_subagents);
        self.subagents()
            .set_max_concurrent(next_config.subagents.max_concurrent.max(1))
            .map_err(|error| eyre!(error))?;

        self.session_config = next_config;

        *self
            .model_catalog_source
            .write()
            .expect("model catalog source poisoned") = self.session_config.model_catalog.0.clone();

        self.model_provider_registrations = next_model_provider_registrations;
        self.mode = effective.mode;
        self.connected_model_supports_thinking = connection.model_supports_thinking();
        self.connected_provider = Some(connection);
        self.session.attach_agent(Arc::new(agent));
        self.session.set_mode(effective.mode);

        self.refresh_persistence_context();

        if let Some(retired_agent) = retired_agent
            && !self.retire_agent_generation(retired_agent).await
        {
            warnings.push("prior agent generation is still retiring".into());
        }
        Ok(warnings)
    }
}
