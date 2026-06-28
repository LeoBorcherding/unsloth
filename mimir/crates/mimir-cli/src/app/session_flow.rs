use std::sync::Arc;

use cersei_agent::TreeNavigationRequest;
use cersei_memory::{JsonlMemory, SessionLeafTarget};

use crate::llm::connection::Connection;
use crate::session::{ModelSettings, SessionListItem, load_transcript};
use crate::state::{
    Overlay, SessionsOverlay, SettingsOverlay, TreeForkSelection, TreeNavigationSelection,
    TreeOverlay,
};

use super::{App, QUIT_CONFIRM_STATUS, events::AppEvent};

impl App {
    pub(super) fn open_sessions(&mut self, sessions: color_eyre::Result<Vec<SessionListItem>>) {
        self.state.view.overlay = match sessions {
            Ok(sessions) => Overlay::Sessions(Box::new(SessionsOverlay::new(sessions))),
            Err(error) => {
                Overlay::Sessions(Box::new(SessionsOverlay::with_error(error.to_string())))
            }
        };
        self.state.set_status("Sessions");
    }

    pub(super) fn close_overlay(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.set_status("Ready");
    }

    pub(super) fn show_help(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.push_system("Shortcuts: / command menu · /init project guidelines · /plan plan mode · /quit quit · Shift-Tab toggle Chat/Plan · ! bash mode · Ctrl-P plan view · Ctrl-T full transcript · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
        self.state.set_status("Help");
    }

    pub(super) fn open_settings(&mut self) {
        self.state.view.overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            self.session_config.model.clone(),
        )));
        self.state.set_status("Settings");
    }

    pub(super) async fn set_model_settings(
        &mut self,
        model: ModelSettings,
    ) -> color_eyre::Result<()> {
        self.session_config.model = model;
        let save_result = self
            .config_store
            .save_global_model_settings(&self.session_config.model);
        if let Some(provider) = self.connected_provider.clone() {
            let agent = self.build_agent_for_connection(&provider).await?;
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
        }
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Settings · save error: {error}"));
        } else {
            let model = &self.session_config.model;
            self.state.set_status(format!(
                "Settings · effort {} · context {}",
                model.thinking_effort.as_str(),
                model.context_window_label()
            ));
        }
        Ok(())
    }

    pub(super) async fn start_new_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session.clear_plan_artifact();
        self.session_config.id = cersei_memory::new_session_id();
        self.state = crate::state::AppState::for_session(&self.session_config.id);
        self.session_active_leaf = SessionLeafTarget::Default;
        self.pending_tree_restore_prompt = None;
        self.trace_recorder = None;

        let status = if let Some(provider) = self.connected_provider.clone() {
            self.session_config
                .model
                .apply_configured_context_window(provider.configured_context_window_tokens());
            let agent = self.build_agent_for_connection(&provider).await?;
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
            "New session"
        } else {
            self.session.detach_agent();
            "New session · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        self.state.set_status(status);
        Ok(())
    }

    pub(super) fn arm_quit(&mut self) {
        if self.quit_armed {
            self.events.send(AppEvent::Quit);
            return;
        }

        self.quit_armed = true;
        self.state.set_status(QUIT_CONFIRM_STATUS);
    }

    pub(super) fn interrupt_or_quit(&mut self) {
        if self.state.view.is_streaming || self.state.transcript.active_user_request().is_some() {
            self.events.send(AppEvent::Cancel);
        } else {
            self.arm_quit();
        }
    }

    pub(super) fn disarm_quit(&mut self) {
        if self.quit_armed {
            self.quit_armed = false;
            if self.state.view.status == QUIT_CONFIRM_STATUS {
                self.state.set_status("Ready");
            }
        }
    }

    pub(super) async fn submit_login(&mut self) {
        self.fetch_login_models().await;
    }

    pub(super) async fn connect_model(&mut self, model: &str) -> color_eyre::Result<()> {
        let connection = match &self.state.view.overlay {
            Overlay::Login(login) => login
                .connection_for_model(model)
                .map_err(|error| color_eyre::eyre::eyre!(error))?,
            _ => return Ok(()),
        };

        let custom_provider_id = match self.save_custom_provider_from_login(model) {
            Ok(provider_id) => provider_id,
            Err(error) => {
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.error = Some(error.to_string());
                }
                self.state.set_status("Provider save error");
                return Ok(());
            }
        };

        self.attach_connection(connection.clone()).await?;
        self.state.view.overlay = Overlay::None;
        self.set_default_connection(&connection, custom_provider_id.as_deref());
        Ok(())
    }

    pub(super) async fn attach_connection(
        &mut self,
        connection: Connection,
    ) -> color_eyre::Result<()> {
        self.session_config
            .model
            .apply_configured_context_window(connection.configured_context_window_tokens());
        let supports_thinking = connection.model_supports_thinking();
        let agent = self.build_agent_for_connection(&connection).await?;
        self.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        self.sync_runtime_plan_artifact();
        self.connected_provider = Some(connection);
        self.connected_model_supports_thinking = supports_thinking;
        Ok(())
    }

    pub(super) fn set_default_connection(
        &mut self,
        connection: &Connection,
        custom_provider_id: Option<&str>,
    ) {
        let provider_id = custom_provider_id.unwrap_or_else(|| connection.provider_id());
        self.session_config.default_provider = Some(provider_id.to_string());
        self.session_config.default_model = Some(connection.model().to_string());
        let save_result = self
            .config_store
            .save_global_default_model(provider_id, connection.model());

        if let Err(error) = save_result {
            self.state
                .set_status(format!("Connected · save error: {error}"));
        } else if self.trusted_project_overrides_default_model(provider_id, connection.model()) {
            self.state
                .set_status("Connected · project settings override saved default");
        } else {
            self.state
                .set_status(format!("Connected · {}", connection.display_label()));
        }
    }

    pub(super) fn reload_saved_connection_settings(&mut self) {
        let (settings, _) = self.config_store.load_settings_with_project(
            &self.session_config.cwd,
            self.session_config.project_trusted,
        );
        self.session_config.apply_settings(settings);
    }

    pub(super) async fn resume_session(
        &mut self,
        session: SessionListItem,
    ) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session.clear_plan_artifact();
        self.session_config.id = session.id;
        self.state.plan.start_session(&self.session_config.id);
        let transcript = load_transcript(&self.session_config).await?;
        let messages = self.state.replace_history_transcript(&transcript)?;
        self.session_active_leaf = concrete_loaded_target(SessionLeafTarget::Default, &transcript);
        self.pending_tree_restore_prompt = None;
        self.restore_plan_for_session_with_messages(&messages)?;

        let status = if let Some(provider) = &self.connected_provider {
            let provider = provider.clone();
            self.session_config
                .model
                .apply_configured_context_window(provider.configured_context_window_tokens());
            let agent = self.build_agent_for_connection(&provider).await?;
            agent.restore_status_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
            "Session resumed"
        } else {
            "Session selected · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        self.state.set_status(status);
        Ok(())
    }

    pub(super) async fn open_tree(&mut self) -> color_eyre::Result<()> {
        let transcript = load_transcript(&self.session_config).await?;
        self.state.view.overlay = Overlay::Tree(Box::new(TreeOverlay::new(
            &transcript,
            &self.session_active_leaf,
        )));
        self.state.set_status("Session tree");
        Ok(())
    }

    pub(super) fn start_tree_navigation(&mut self, selection: TreeNavigationSelection) {
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }

        let request = TreeNavigationRequest {
            target: selection.target,
            from: Some(self.session_active_leaf.clone()),
            summary: selection.summary,
        };
        if let Err(error) = self.session.navigate_tree(request) {
            self.state.fail_stream(error.to_string());
            return;
        }

        self.pending_tree_restore_prompt = selection.restore_prompt;
        self.state.view.overlay = Overlay::None;
        self.state.begin_tree_navigation();
    }

    pub(super) async fn fork_tree_session(
        &mut self,
        selection: TreeForkSelection,
    ) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session.clear_plan_artifact();

        let source_session_id = self.session_config.id.clone();
        let target_session_id = cersei_memory::new_session_id();
        let memory =
            JsonlMemory::with_cwd(self.session_config.dir.clone(), &self.session_config.cwd);
        memory
            .create_branched_session(
                &source_session_id,
                &target_session_id,
                selection.target.clone(),
            )
            .await?;

        self.session_config.id = target_session_id;
        self.state.plan.start_session(&self.session_config.id);
        let transcript = load_transcript(&self.session_config).await?;
        let target = concrete_loaded_target(selection.target, &transcript);
        let messages = self
            .state
            .replace_history_transcript_target(&transcript, &target)?;
        self.session_active_leaf = target;
        self.restore_plan_for_session_with_messages(&messages)?;

        let status = if let Some(provider) = self.connected_provider.clone() {
            self.session_config
                .model
                .apply_configured_context_window(provider.configured_context_window_tokens());
            let agent = self.build_agent_for_connection(&provider).await?;
            agent.restore_status_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
            "Forked session"
        } else {
            self.session.detach_agent();
            "Forked session · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        if let Some(prompt) = selection.restore_prompt {
            self.state.restore_prompt_text(&prompt);
        }
        self.state.set_status(status);
        Ok(())
    }

    pub(super) async fn reload_history_after_context_compaction(
        &mut self,
    ) -> color_eyre::Result<()> {
        let transcript = load_transcript(&self.session_config).await?;
        let target = self.active_session_target_or_current().await;
        let messages = self
            .state
            .replace_history_transcript_target(&transcript, &target)?;
        self.session_active_leaf = concrete_loaded_target(target, &transcript);
        if let Some(agent) = self.session.agent() {
            agent.restore_session_messages(&messages);
        }
        self.state.set_status("Context compacted");
        Ok(())
    }

    pub(super) async fn reload_history_after_tree_navigation(&mut self) -> color_eyre::Result<()> {
        let transcript = load_transcript(&self.session_config).await?;
        let target = self.active_session_target_or_current().await;
        let messages = self
            .state
            .replace_history_transcript_target(&transcript, &target)?;
        self.session_active_leaf = concrete_loaded_target(target, &transcript);
        self.restore_plan_for_session_with_messages(&messages)?;
        if let Some(agent) = self.session.agent() {
            agent.restore_session_messages(&messages);
        }
        if let Some(prompt) = self.pending_tree_restore_prompt.take() {
            self.state.restore_prompt_text(&prompt);
        }
        self.state.set_status("Tree branch selected");
        Ok(())
    }

    pub(super) fn refresh_status_from_session(&mut self) {
        self.state.set_status_items(self.session.status_items());
    }

    async fn active_session_target_or_current(&self) -> SessionLeafTarget {
        self.session
            .active_leaf_target()
            .await
            .unwrap_or_else(|_| self.session_active_leaf.clone())
    }
}

fn concrete_loaded_target(
    target: SessionLeafTarget,
    transcript: &cersei_memory::SessionTranscript,
) -> SessionLeafTarget {
    match target {
        SessionLeafTarget::Default => {
            SessionLeafTarget::from_entry_id(transcript.default_leaf_id())
        }
        other => other,
    }
}
