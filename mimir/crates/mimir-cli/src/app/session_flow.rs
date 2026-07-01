use std::sync::Arc;

use cersei_agent::TreeNavigationRequest;
use cersei_memory::{JsonlMemory, SessionLeafTarget};
use cersei_tools::web_search::WebSearchProvider;

use crate::llm::connection::{self, Connection};
use crate::session::{
    ModelSettings, QueuedFollowUp, SessionListItem, load_sessions, load_transcript,
};
use crate::state::{
    Overlay, SessionsOverlay, SettingsOverlay, TreeForkSelection, TreeNavigationSelection,
    TreeOverlay,
};

use super::{
    AgentRebuildState, App, PendingSessionResume, QUIT_CONFIRM_STATUS,
    events::{AppEvent, RebuiltAgent},
};

const SETTINGS_REBUILD_DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(250);

impl App {
    pub(super) fn open_sessions(&mut self) {
        let request_id = self.next_background_request_id();
        self.pending_sessions_request = Some(request_id);
        self.state.view.overlay = Overlay::Sessions(Box::new(SessionsOverlay::loading(request_id)));
        self.state.set_status("Sessions");
        let dir = self.session_config.dir.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = load_sessions(&dir).await.map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(AppEvent::SessionsLoaded {
                request_id,
                result,
            }));
        });
    }

    pub(super) fn handle_sessions_loaded(
        &mut self,
        request_id: u64,
        result: Result<Vec<SessionListItem>, String>,
    ) {
        if self.pending_sessions_request != Some(request_id) {
            return;
        }
        self.pending_sessions_request = None;
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        let updated = match result {
            Ok(items) => sessions.finish_loading(request_id, items),
            Err(error) => sessions.fail_loading(request_id, error),
        };
        if updated {
            self.state.request_redraw();
        }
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
            self.session_config.web_search_provider,
        )));
        self.state.set_status("Settings");
    }

    pub(super) fn set_model_settings(&mut self, model: ModelSettings) {
        self.session_config.model = model;
        let save_result = self
            .config_store
            .save_global_model_settings(&self.session_config.model);
        self.spawn_agent_rebuild_after_settings_change();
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
    }

    pub(super) fn set_web_search_provider(&mut self, provider: WebSearchProvider) {
        self.session_config.web_search_provider = provider;
        let save_result = self.config_store.save_global_web_search_provider(provider);
        self.spawn_agent_rebuild_after_settings_change();
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Settings · save error: {error}"));
        } else {
            self.state
                .set_status(format!("Settings · web search {provider}"));
        }
    }

    fn spawn_agent_rebuild_after_settings_change(&mut self) {
        if self.session.is_streaming() {
            self.state.set_status("Settings · apply after current run");
            return;
        }
        if self.connected_provider.is_none() {
            return;
        }

        let request_id = self.next_background_request_id();
        self.pending_agent_rebuild = Some(AgentRebuildState::Scheduled(request_id));
        let sender = self.events.sender();
        tokio::spawn(async move {
            tokio::time::sleep(SETTINGS_REBUILD_DEBOUNCE).await;
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::AgentRebuildRequested { request_id },
            ));
        });
    }

    pub(super) fn handle_agent_rebuild_requested(
        &mut self,
        request_id: u64,
    ) -> color_eyre::Result<()> {
        if !matches!(
            self.pending_agent_rebuild,
            Some(AgentRebuildState::Scheduled(id)) if id == request_id
        ) {
            return Ok(());
        }
        if self.session.is_streaming() {
            self.state.set_status("Settings · apply after current run");
            return Ok(());
        }
        self.spawn_agent_rebuild_task(request_id)
    }

    fn spawn_agent_rebuild_task(&mut self, request_id: u64) -> color_eyre::Result<()> {
        let Some(connection) = self.connected_provider.clone() else {
            return Ok(());
        };
        self.pending_agent_rebuild = Some(AgentRebuildState::Running(request_id));
        let session_config = self.session_config.clone();
        let classifier_connection = match connection::classifier_connection(
            &connection,
            &self.session_config,
            &self.provider_credentials,
        ) {
            Ok(connection) => connection,
            Err(error) => {
                self.state
                    .set_status(format!("Config warning: classifier disabled: {error}"));
                None
            }
        };
        let mode = self.session_mode();
        let active_leaf = self.session_active_leaf.clone();
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let sender = self.events.sender();
        tokio::spawn(async move {
            let supports_thinking = connection.model_supports_thinking();
            let result = crate::agent::build_agent(
                &connection,
                classifier_connection.as_ref(),
                &session_config,
                mode,
                trace_recorder,
                true,
                active_leaf,
            )
            .await
            .map(|agent| RebuiltAgent {
                agent: Arc::new(agent),
                connection,
                supports_thinking,
            })
            .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(AppEvent::AgentRebuilt {
                request_id,
                result: Box::new(result),
            }));
        });
        Ok(())
    }

    pub(super) fn handle_agent_rebuilt(
        &mut self,
        request_id: u64,
        result: Result<RebuiltAgent, String>,
    ) {
        if !matches!(
            self.pending_agent_rebuild,
            Some(AgentRebuildState::Running(id)) if id == request_id
        ) {
            return;
        }
        if self.session.is_streaming() {
            self.pending_agent_rebuild = Some(AgentRebuildState::Ready(Box::new(result)));
            self.state.set_status("Settings · apply after current run");
            return;
        }
        self.apply_agent_rebuild_result(result);
    }

    pub(super) fn flush_pending_agent_rebuild_if_idle(&mut self) -> color_eyre::Result<()> {
        if self.session.is_streaming() {
            return Ok(());
        }
        match self.pending_agent_rebuild.take() {
            Some(AgentRebuildState::Scheduled(request_id)) => {
                self.spawn_agent_rebuild_task(request_id)?;
            }
            Some(AgentRebuildState::Ready(result)) => {
                self.apply_agent_rebuild_result(*result);
            }
            Some(AgentRebuildState::Running(request_id)) => {
                self.pending_agent_rebuild = Some(AgentRebuildState::Running(request_id));
            }
            None => {}
        }
        Ok(())
    }

    fn apply_agent_rebuild_result(&mut self, result: Result<RebuiltAgent, String>) {
        self.pending_agent_rebuild = None;
        match result {
            Ok(rebuilt) => {
                self.session.attach_agent(rebuilt.agent);
                self.sync_agent_mode();
                self.sync_runtime_plan_artifact();
                self.connected_provider = Some(rebuilt.connection);
                self.connected_model_supports_thinking = rebuilt.supports_thinking;
                self.state.set_status("Settings applied");
            }
            Err(error) => {
                self.state
                    .set_status(format!("Settings · rebuild error: {error}"));
            }
        }
    }

    fn cancel_pending_agent_rebuild(&mut self) {
        self.pending_agent_rebuild = None;
    }

    pub(super) async fn start_new_session(&mut self) -> color_eyre::Result<()> {
        self.cancel_pending_follow_ups().await;
        self.cancel_pending_agent_rebuild();
        self.session.hard_cancel();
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

    pub(super) fn submit_login(&mut self) {
        self.fetch_login_models();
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

        let connection = self.refreshed_connection_for_attach(connection).await?;
        self.attach_connection(connection.clone()).await?;
        self.state.view.overlay = Overlay::None;
        self.set_default_connection(&connection, custom_provider_id.as_deref());
        self.start_next_follow_up_if_idle();
        Ok(())
    }

    pub(super) async fn attach_connection(
        &mut self,
        connection: Connection,
    ) -> color_eyre::Result<()> {
        self.cancel_pending_agent_rebuild();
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
        self.cancel_pending_follow_ups().await;
        self.cancel_pending_agent_rebuild();
        self.session.hard_cancel();
        self.session.clear_plan_artifact();

        let request_id = self.next_background_request_id();
        self.pending_session_resume = Some(PendingSessionResume {
            request_id,
            target_session_id: session.id.clone(),
        });
        let mut session_config = self.session_config.clone();
        session_config.id.clone_from(&session.id);
        self.state.view.overlay = Overlay::None;
        self.state.set_status("Resuming session...");

        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = load_transcript(&session_config)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(AppEvent::SessionResumed {
                request_id,
                session,
                result: Box::new(result),
            }));
        });
        Ok(())
    }

    pub(super) async fn handle_session_resumed(
        &mut self,
        request_id: u64,
        session: SessionListItem,
        result: Result<cersei_memory::SessionTranscript, String>,
    ) -> color_eyre::Result<()> {
        if !matches!(
            self.pending_session_resume.as_ref(),
            Some(pending)
                if pending.request_id == request_id && pending.target_session_id == session.id
        ) {
            return Ok(());
        }

        let transcript = match result {
            Ok(transcript) => transcript,
            Err(error) => {
                self.pending_session_resume = None;
                self.state
                    .push_system(format!("Error resuming session: {error}"));
                self.state.set_status("Session resume failed");
                return Ok(());
            }
        };

        self.pending_session_resume = None;
        self.session_config.id.clone_from(&session.id);
        self.state.plan.start_session(&self.session_config.id);
        let messages = self.state.replace_history_transcript(&transcript)?;
        self.session_active_leaf = concrete_loaded_target(SessionLeafTarget::Default, &transcript);
        self.pending_tree_restore_prompt = None;
        self.restore_plan_for_session(&transcript, &self.session_active_leaf.clone())?;
        self.restore_pending_follow_ups(&transcript, &self.session_active_leaf.clone())?;

        let status = if let Some(provider) = self.connected_provider.clone() {
            self.session_config
                .model
                .apply_configured_context_window(provider.configured_context_window_tokens());
            let agent = self.build_agent_for_connection(&provider).await?;
            agent.restore_status_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
            self.start_next_follow_up_if_idle();
            "Session resumed"
        } else {
            "Session selected · connect a model"
        };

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
        self.cancel_pending_follow_ups().await;
        self.cancel_pending_agent_rebuild();
        self.session.hard_cancel();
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
        self.restore_plan_for_session(&transcript, &self.session_active_leaf.clone())?;
        self.restore_pending_follow_ups(&transcript, &self.session_active_leaf.clone())?;

        let status = if let Some(provider) = self.connected_provider.clone() {
            self.session_config
                .model
                .apply_configured_context_window(provider.configured_context_window_tokens());
            let agent = self.build_agent_for_connection(&provider).await?;
            agent.restore_status_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            self.sync_runtime_plan_artifact();
            self.start_next_follow_up_if_idle();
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
        self.restore_plan_for_session(&transcript, &self.session_active_leaf.clone())?;
        self.restore_pending_follow_ups(&transcript, &self.session_active_leaf.clone())?;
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
        self.restore_plan_for_session(&transcript, &self.session_active_leaf.clone())?;
        self.restore_pending_follow_ups(&transcript, &self.session_active_leaf.clone())?;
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

    pub(super) fn restore_pending_follow_ups(
        &mut self,
        transcript: &cersei_memory::SessionTranscript,
        target: &SessionLeafTarget,
    ) -> color_eyre::Result<()> {
        let follow_ups: Vec<_> = transcript
            .pending_prompt_commands(target)?
            .into_iter()
            .map(|command| {
                QueuedFollowUp::restored(
                    self.session_config.id.clone(),
                    self.hydrate_restored_follow_up(cersei_agent::RunInput::from_prompt_command(
                        command,
                    )),
                )
            })
            .collect();
        self.session.set_pending_follow_ups(follow_ups);
        Ok(())
    }

    fn hydrate_restored_follow_up(&self, input: cersei_agent::RunInput) -> cersei_agent::RunInput {
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        let matches_plan = match input.task_intent() {
            cersei_agent::TaskIntent::PlanRefine { artifact }
            | cersei_agent::TaskIntent::PlanImplement { artifact, .. } => {
                artifact.slug == plan.slug && artifact.path == plan.path
            }
            _ => false,
        };
        if matches_plan {
            input.with_plan_markdown(plan.markdown.clone())
        } else {
            input
        }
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
