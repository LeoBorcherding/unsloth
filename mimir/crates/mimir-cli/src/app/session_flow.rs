use std::sync::Arc;

use mimir_agent::{TreeNavigationRequest, TreeNavigationTarget};
use mimir_memory::{SessionLeafTarget, SessionProjectionSnapshot};
use mimir_tools::web_search::WebSearchProvider;

use crate::llm::connection::Connection;
use crate::session::{
    QueuedFollowUp, SessionConfig, SessionListItem, SessionListResult, ThinkingEffort,
    load_sessions,
};
use crate::ui::theme;

use crate::state::{
    Overlay, SessionsOverlay, SettingsOverlay, SubagentSetting, TreeActionTarget,
    TreeNavigationSelection, TreeOverlay,
};

use super::{
    AgentRebuildState, App, PendingSessionResume, QUIT_CONFIRM_STATUS,
    events::{AppEvent, RebuiltAgent, TreeForkResult},
};

const SETTINGS_REBUILD_DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(250);

#[derive(Debug, Clone)]
enum AgentBuildDestination {
    SettingsRebuild,
}

impl App {
    pub(super) fn open_sessions(&mut self) {
        let request_id = self.next_background_request_id();
        self.pending_sessions_request = Some(request_id);
        self.state.view.overlay = Overlay::Sessions(Box::new(SessionsOverlay::loading(request_id)));
        self.state.set_status("Sessions");
        let dir = self.host.session_config.dir.clone();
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
        result: Result<SessionListResult, String>,
    ) {
        if self.pending_sessions_request != Some(request_id) {
            return;
        }
        self.pending_sessions_request = None;
        let Overlay::Sessions(sessions) = &mut self.state.view.overlay else {
            return;
        };
        let (updated, diagnostics) = match result {
            Ok(listing) => {
                let diagnostics = listing.diagnostics;
                (
                    sessions.finish_loading(request_id, listing.sessions),
                    diagnostics,
                )
            }
            Err(error) => (sessions.fail_loading(request_id, error), Vec::new()),
        };
        if updated {
            if !diagnostics.is_empty() {
                let count = diagnostics.len();
                let details = diagnostics
                    .iter()
                    .map(|diagnostic| {
                        let name = diagnostic
                            .path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("<session>");
                        format!("{name}: {}", diagnostic.message)
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                self.state.push_system(format!(
                    "Skipped {count} malformed session file(s): {details}"
                ));
                self.state
                    .set_status(format!("Sessions · {count} malformed skipped"));
            }
            self.state.request_redraw();
        }
    }

    pub(super) fn close_overlay(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.view.command_palette_return = None;
        self.state.set_status("Ready");
    }

    pub(super) fn show_help(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.push_system("Shortcuts: / command menu · Ctrl-K command palette · /init project guidelines · /plan plan mode · /quit quit · Shift-Tab toggle Chat/Plan · ! shell mode · Ctrl-P plan view · Ctrl-T full transcript · Enter submit · Alt+Enter/Ctrl+J newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
        self.state.set_status("Help");
    }

    pub(super) fn open_settings(&mut self) {
        self.state.view.overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            self.host.session_config.web_search_provider,
            self.host.session_config.theme_name.clone(),
            theme::available_theme_names(),
        )));
        self.state.set_status("Settings");
    }

    pub(super) fn open_agents(&mut self) {
        self.state.view.overlay = Overlay::Agents(Box::new(crate::state::AgentsOverlay::new(
            self.host.subagents.snapshots(),
            self.host.subagents.types(),
            self.host.subagents.catalog_warnings(),
            self.host.session_config.subagents.clone(),
        )));
        self.state.set_status("Agents");
    }

    pub(super) fn set_subagent_settings(
        &mut self,
        settings: crate::config::SubagentSettings,
        changed: SubagentSetting,
    ) {
        self.host.session_config.subagents = settings;
        let save_result = self
            .config_store
            .config_store()
            .save_global_subagent_settings(&self.host.session_config.subagents);
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Agents · save error: {error}"));
            return;
        }

        match changed {
            SubagentSetting::Widget => self.state.set_status(format!(
                "Agents · widget {}",
                self.host.session_config.subagents.widget_mode.as_str()
            )),
            SubagentSetting::MaxConcurrent => {
                let limit = self.host.session_config.subagents.max_concurrent;
                match self.host.subagents.set_max_concurrent(limit) {
                    Ok(()) => self
                        .state
                        .set_status(format!("Agents · concurrency {limit}")),
                    Err(error) => self.state.set_status(format!("Agents · {error}")),
                }
            }
        }
    }

    pub(super) fn stop_subagent(&mut self, run_id: &str) {
        match self.host.subagents.stop(run_id) {
            Ok(()) => self.state.set_status(format!("Agents · stopped {run_id}")),
            Err(error) => self.state.set_status(format!("Agents · {error}")),
        }
        self.refresh_agents_overlay();
    }

    pub(super) fn steer_subagent(&mut self, run_id: &str, message: String) {
        match self.host.subagents.steer(run_id, message) {
            Ok(()) => self
                .state
                .set_status(format!("Agents · message sent to {run_id}")),
            Err(error) => self.state.set_status(format!("Agents · {error}")),
        }
        self.refresh_agents_overlay();
    }

    pub(super) fn refresh_subagents(&mut self) {
        let Some(warnings) = self.reconfigure_subagents() else {
            self.state.set_status("Agents · connect a model to refresh");
            return;
        };
        if let Some(warning) = warnings.first() {
            self.state
                .set_status(format!("Agents · config warning: {warning}"));
        } else {
            self.state.set_status("Agents · refreshed");
        }
    }

    pub(super) fn refresh_agents_overlay(&mut self) {
        if !matches!(&self.state.view.overlay, Overlay::Agents(_)) {
            return;
        }
        let runs = self.host.subagents.snapshots();
        let definitions = self.host.subagents.types();
        let warnings = self.host.subagents.catalog_warnings();
        if let Overlay::Agents(overlay) = &mut self.state.view.overlay
            && overlay.refresh(runs, definitions, warnings)
        {
            self.state.request_redraw();
        }
    }

    pub(super) fn reconfigure_subagents(&mut self) -> Option<Vec<String>> {
        let connection = self.host.connected_provider.as_ref()?;
        let warnings = crate::subagents::runtime::refresh_catalog(
            &self.host.subagents,
            connection,
            &self.host.session_config,
            &self.provider_credentials,
            self.host.mcp.clone(),
            &self.host.tool_catalog,
            &self.host.prompt_context_snapshot(),
            true,
        );
        self.refresh_agents_overlay();
        Some(warnings)
    }

    pub(super) fn set_theme(&mut self, theme_name: &str) {
        match theme::set_active_theme(theme_name) {
            Ok(()) => {
                self.host.session_config.theme_name = theme::active_theme_name();
                let save_result = self
                    .config_store
                    .config_store()
                    .save_global_theme(&self.host.session_config.theme_name);
                if let Err(error) = save_result {
                    self.state
                        .set_status(format!("Settings · save error: {error}"));
                } else {
                    self.state.set_status(format!(
                        "Settings · theme {}",
                        self.host.session_config.theme_name
                    ));
                }
            }
            Err(error) => self.state.set_status(format!("Settings · {error}")),
        }
    }

    pub(super) fn set_web_search_provider(&mut self, provider: WebSearchProvider) {
        if let Err(error) = self.host.set_web_search_provider(provider) {
            self.state
                .set_status(format!("Settings · web search error: {error}"));
            return;
        }
        let save_result = self
            .config_store
            .config_store()
            .save_global_web_search_provider(provider);
        self.spawn_agent_rebuild_after_settings_change();
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Settings · save error: {error}"));
        } else {
            self.state
                .set_status(format!("Settings · web search {provider}"));
        }
    }

    pub(super) fn set_thinking_effort(&mut self, effort: ThinkingEffort) {
        self.host.session_config.thinking_effort = effort;
        let save_result = self
            .config_store
            .config_store()
            .save_global_thinking_effort(effort);
        self.spawn_agent_rebuild_after_settings_change();
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Settings · save error: {error}"));
        } else {
            self.state
                .set_status(format!("Thinking effort switched to {}", effort.as_str()));
        }
    }

    fn spawn_agent_rebuild_after_settings_change(&mut self) {
        if self.host.session.is_streaming() {
            self.state.set_status("Settings · apply after current run");
            return;
        }
        if self.host.connected_provider.is_none() {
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

    pub(super) fn handle_agent_rebuild_requested(&mut self, request_id: u64) {
        if !matches!(
            self.pending_agent_rebuild,
            Some(AgentRebuildState::Scheduled(id)) if id == request_id
        ) {
            return;
        }
        if self.host.session.is_streaming() {
            self.state.set_status("Settings · apply after current run");
            return;
        }
        self.spawn_agent_rebuild_task(request_id);
    }

    fn spawn_agent_rebuild_task(&mut self, request_id: u64) {
        let Some(connection) = self.host.connected_provider.clone() else {
            return;
        };
        self.pending_agent_rebuild = Some(AgentRebuildState::Running(request_id));
        self.spawn_agent_build_task(
            request_id,
            connection,
            AgentBuildDestination::SettingsRebuild,
        );
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
    )]
    fn spawn_agent_build_task(
        &mut self,
        request_id: u64,
        connection: Connection,
        destination: AgentBuildDestination,
    ) {
        let mode = self.session_mode();
        let supports_thinking = connection.model_supports_thinking();
        let result = self
            .host
            .build_agent_generation(
                &self.config_store,
                &connection,
                &self.provider_credentials,
                mode,
                true,
            )
            .map(|(agent, warnings)| RebuiltAgent {
                agent: Arc::new(agent),
                connection,
                supports_thinking,
                subagent_warnings: warnings,
            })
            .map_err(|error| error.to_string());
        let app_event = match destination {
            AgentBuildDestination::SettingsRebuild => AppEvent::AgentRebuilt {
                request_id,
                result: Box::new(result),
            },
        };
        self.events.send(app_event);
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
        if self.host.session.is_streaming() {
            self.pending_agent_rebuild = Some(AgentRebuildState::Ready(Box::new(result)));
            self.state.set_status("Settings · apply after current run");
            return;
        }
        self.apply_agent_rebuild_result(result);
    }

    pub(super) fn flush_pending_agent_rebuild_if_idle(&mut self) {
        if self.host.session.is_streaming() || self.stream_control_blocks_idle_work() {
            return;
        }
        match self.pending_agent_rebuild.take() {
            Some(AgentRebuildState::Scheduled(request_id)) => {
                self.spawn_agent_rebuild_task(request_id);
            }
            Some(AgentRebuildState::Ready(result)) => {
                self.apply_agent_rebuild_result(*result);
            }
            Some(AgentRebuildState::Running(request_id)) => {
                self.pending_agent_rebuild = Some(AgentRebuildState::Running(request_id));
            }
            None => {}
        }
    }

    fn attach_rebuilt_agent(&mut self, mut rebuilt: RebuiltAgent) {
        let session_config = self.host.session_config.clone();
        let subagents = self.host.subagents.clone();
        rebuilt
            .subagent_warnings
            .extend(self.host.commit_agent_generation_context(
                &self.config_store,
                &session_config,
                Some(&rebuilt.connection),
                true,
                &subagents,
            ));
        if let Some(warning) = rebuilt.subagent_warnings.first() {
            self.state
                .push_system(format!("Subagent configuration warning: {warning}"));
        }
        self.host.session.attach_agent(rebuilt.agent);
        self.sync_agent_mode();
        self.sync_runtime_plan_artifact();
        self.set_connected_provider(rebuilt.connection, rebuilt.supports_thinking);
    }

    async fn persist_restored_goal(&self) -> color_eyre::Result<()> {
        if let Some(context) = self.host.session.goal_context() {
            crate::goal::persist_changes(&self.host.memory, &self.host.session_config.id, &context)
                .await?;
        }
        Ok(())
    }

    fn apply_agent_rebuild_result(&mut self, result: Result<RebuiltAgent, String>) {
        self.pending_agent_rebuild = None;
        match result {
            Ok(rebuilt) => {
                self.attach_rebuilt_agent(rebuilt);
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
        self.cancel_pending_follow_ups_for_transition();
        self.cancel_pending_agent_rebuild();
        self.cancel_pending_tree_fork_for_transition();
        self.clear_stream_control();
        self.pending_session_resume = None;
        self.pending_mcp_command = None;
        self.pending_clipboard_paste = None;
        self.cancel_pending_compression();

        let mut next_config = self.host.session_config.clone();
        next_config.id = mimir_memory::new_session_id();
        let connected = self.host.connected_provider.clone();
        let warnings = self
            .replace_tui_session(next_config, connected, None)
            .await?;

        self.pending_subagent_completions.clear();
        self.subagent_wait_eligible = false;
        self.state = crate::state::AppState::for_session(&self.host.session_config.id);
        self.state.view.overlay = Overlay::None;
        self.state
            .set_status(if self.host.connected_provider.is_some() {
                "New session"
            } else {
                "New session · connect a model"
            });

        self.show_startup_warnings(warnings);
        Ok(())
    }

    async fn replace_tui_session(
        &mut self,
        session_config: SessionConfig,
        connection: Option<Connection>,
        projection: Option<&SessionProjectionSnapshot>,
    ) -> color_eyre::Result<Vec<String>> {
        // Retain initialization and rollback state on the heap across suspension.
        Box::pin(async move {
        let event_sender = self.events.sender();
        let mode = self.session_mode();
        let (next, warnings) = self
            .config_store
            .open_session(crate::runtime::SessionHostOpen {
                session_config,
                mode,
                frontend: crate::runtime::SessionFrontend::Tui,
                interactive: true,
                connection,
                resolve_default: false,
                completion_callback: Some(Arc::new(move |completion| {
                    let _ = event_sender.send(crate::app::events::Event::App(
                        AppEvent::SubagentCompleted {
                            session_id: completion.session_id,
                            run_id: completion.run_id,
                        },
                    ));
                })),
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await?;
        if let Some(projection) = projection
            && let Some(agent) = next.session.agent()
        {
            agent.restore_session_projection(projection);
        }
        let shutdown = self
            .config_store
            .replace_session(&mut self.host, next, false)
            .await?;
        if !shutdown.completed() {
            return Err(color_eyre::eyre::eyre!(
                "replaced TUI session did not settle: parent={:?}, subagents_settled={}, mcp_settled={}",
                shutdown.parent,
                shutdown.subagents_settled,
                shutdown.mcp_settled
            ));
        }
        Ok(warnings)
            }).await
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

        let connection = if let Some(provider_id) = custom_provider_id.as_deref() {
            crate::llm::connection::connection_for_saved_model(
                provider_id,
                model,
                &self.host.session_config,
                &self.provider_credentials,
            )
            .map_err(|error| color_eyre::eyre::eyre!(error))?
        } else {
            match &self.state.view.overlay {
                Overlay::Login(login) => login
                    .connection_for_model(model)
                    .map_err(|error| color_eyre::eyre::eyre!(error))?,
                _ => return Ok(()),
            }
        };

        let connection = self.refreshed_connection_for_attach(connection).await?;
        self.attach_connection(connection.clone())?;
        self.state.view.overlay = Overlay::None;
        self.set_default_connection(&connection, custom_provider_id.as_deref());
        self.start_next_follow_up_if_idle();
        Ok(())
    }

    pub(super) fn attach_connection(&mut self, connection: Connection) -> color_eyre::Result<()> {
        self.cancel_pending_agent_rebuild();
        let supports_thinking = connection.model_supports_thinking();
        let mode = self.session_mode();
        let (agent, mut warnings) = self.host.build_agent_generation(
            &self.config_store,
            &connection,
            &self.provider_credentials,
            mode,
            true,
        )?;
        let session_config = self.host.session_config.clone();
        let subagents = self.host.subagents.clone();
        warnings.extend(self.host.commit_agent_generation_context(
            &self.config_store,
            &session_config,
            Some(&connection),
            true,
            &subagents,
        ));
        if let Some(warning) = warnings.first() {
            self.state.set_status(format!("Config warning: {warning}"));
        }
        self.host.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        self.sync_runtime_plan_artifact();
        self.set_connected_provider(connection, supports_thinking);
        Ok(())
    }

    pub(super) fn set_connected_provider(
        &mut self,
        connection: Connection,
        supports_thinking: bool,
    ) {
        self.state.stats.context_window = connection.context_window();
        self.host.connected_provider = Some(connection);
        self.host.connected_model_supports_thinking = supports_thinking;
    }

    pub(super) fn set_default_connection(
        &mut self,
        connection: &Connection,
        custom_provider_id: Option<&str>,
    ) {
        let provider_id = custom_provider_id.unwrap_or_else(|| connection.provider_id());
        self.host.session_config.default_provider = Some(provider_id.to_string());
        self.host.session_config.default_model = Some(connection.model().to_string());
        let save_result = self
            .config_store
            .config_store()
            .save_global_default_model(provider_id, connection.model());

        if let Err(error) = save_result {
            self.state
                .set_status(format!("Model saved with error: {error}"));
        } else if self.trusted_project_overrides_default_model(provider_id, connection.model()) {
            self.state
                .set_status("Project settings override saved default model");
        } else {
            self.state.set_status("Ready");
        }
    }

    pub(super) fn reload_saved_connection_settings(&mut self) {
        let (settings, _) = self.config_store.config_store().load_settings_with_project(
            &self.host.session_config.cwd,
            self.host.session_config.project_trusted,
        );
        self.host.session_config.apply_settings(settings);
    }

    pub(super) async fn resume_session(
        &mut self,
        session: SessionListItem,
    ) -> color_eyre::Result<()> {
        self.cancel_pending_follow_ups().await;
        self.cancel_pending_agent_rebuild();
        self.cancel_pending_tree_fork_for_transition();

        self.clear_stream_control();
        self.host.session.hard_cancel();

        self.state.end_parent_agent_execution();
        self.pending_mcp_command = None;
        self.pending_clipboard_paste = None;

        self.cancel_pending_compression();
        self.host.session.clear_plan_artifact();

        let request_id = self.next_background_request_id();
        self.pending_session_resume = Some(PendingSessionResume {
            request_id,
            target_session_id: session.id.clone(),
        });
        let mut session_config = self.host.session_config.clone();
        session_config.id.clone_from(&session.id);
        self.state.view.overlay = Overlay::None;
        self.state.set_status("Resuming session...");

        let memory = self.host.memory.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = async {
                let active_leaf = memory.active_leaf_target(&session_config.id).await?;
                memory
                    .project_session(&session_config.id, active_leaf)
                    .await
            }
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
        session: &SessionListItem,
        result: Result<Arc<SessionProjectionSnapshot>, String>,
    ) -> color_eyre::Result<()> {
        if !matches!(
            self.pending_session_resume.as_ref(),
            Some(pending)
                if pending.request_id == request_id && pending.target_session_id == session.id
        ) {
            return Ok(());
        }

        let projection = match result {
            Ok(projection) => projection,
            Err(error) => {
                self.pending_session_resume = None;
                self.state
                    .push_system(format!("Error resuming session: {error}"));
                self.state.set_status("Session resume failed");
                self.start_next_follow_up_if_idle();
                return Ok(());
            }
        };

        self.pending_session_resume = None;

        self.cancel_pending_compression();
        let mut next_config = self.host.session_config.clone();
        next_config.id.clone_from(&session.id);
        let connection = self.host.connected_provider.clone();
        let warnings = self
            .replace_tui_session(next_config, connection, Some(&projection))
            .await?;

        self.pending_subagent_completions.clear();
        self.subagent_wait_eligible = false;
        let session_id = self.host.session_config.id.clone();
        self.state.plan.start_session(&session_id);
        self.apply_session_projection(&projection);
        self.persist_restored_goal().await?;

        self.state
            .set_status(if self.host.connected_provider.is_some() {
                "Session resumed"
            } else {
                "Session selected · connect a model"
            });

        self.show_startup_warnings(warnings);
        Ok(())
    }

    pub(super) fn open_tree(&mut self) {
        let request_id = self.next_background_request_id();
        let session_id = self.host.session_config.id.clone();
        self.state.view.overlay = Overlay::Tree(Box::new(TreeOverlay::loading(
            request_id,
            session_id.clone(),
        )));
        self.state.set_status("Session tree");
        let memory = self.host.memory.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = memory
                .tree_snapshot(&session_id)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::TreeSnapshotLoaded {
                    request_id,
                    session_id,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_tree_snapshot_loaded(
        &mut self,
        request_id: u64,
        session_id: &str,
        result: Result<Arc<mimir_memory::SessionTreeSnapshot>, String>,
    ) {
        if session_id != self.host.session_config.id {
            return;
        }
        let Overlay::Tree(tree) = &mut self.state.view.overlay else {
            return;
        };
        let updated = match result {
            Ok(snapshot) => tree.finish_loading(request_id, session_id, &snapshot),
            Err(error) => tree.fail_loading(request_id, session_id, error),
        };
        if updated {
            self.state.request_redraw();
        }
    }

    pub(super) fn start_tree_navigation(&mut self, selection: TreeNavigationSelection) {
        if !self.host.session.has_agent() {
            if !self
                .restore_tree_overlay_after_operation("Connect a model before navigating the tree")
            {
                self.state
                    .push_system("No agent is connected yet. Type / and choose /model.");
            }
            self.state.set_status("No agent attached");
            return;
        }

        self.clear_stream_control();
        let request = TreeNavigationRequest {
            target: TreeNavigationTarget::Selection(selection.selected_entry_id),
            from: None,
            summary: selection.summary,
        };
        if let Err(error) = self.host.session.navigate_tree(request) {
            if !self.restore_tree_overlay_after_operation(error.to_string()) {
                self.state.fail_stream(error.to_string());
            }
            return;
        }

        self.state.begin_tree_navigation();
    }

    pub(super) fn restore_tree_overlay_after_operation(
        &mut self,
        message: impl Into<String>,
    ) -> bool {
        let Overlay::Tree(tree) = &mut self.state.view.overlay else {
            return false;
        };
        tree.fail_operation(message);
        self.state.request_redraw();
        true
    }

    pub(super) fn fail_tree_navigation(&mut self, message: &str) {
        self.state.view.finish_stream("Error");
        if self.restore_tree_overlay_after_operation(message) {
            self.state.set_status("Tree navigation failed");
        } else {
            self.state.fail_stream(message);
        }
    }

    pub(super) async fn start_tree_fork(&mut self, selection: TreeActionTarget) {
        if let Some(pending) = self.pending_tree_fork.take() {
            pending.cancellation.cancel();
        }
        self.cancel_pending_follow_ups().await;
        self.cancel_pending_agent_rebuild();
        self.clear_stream_control();
        self.state.end_parent_agent_execution();
        self.pending_mcp_command = None;
        self.cancel_pending_compression();

        let request_id = self.next_background_request_id();
        let source_session_id = self.host.session_config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_tree_fork = Some(super::PendingTreeFork {
            request_id,
            source_session_id: source_session_id.clone(),
            cancellation: cancellation.clone(),
        });
        let memory = self.host.memory.clone();
        let plan_store = self.host.plan_store.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = create_tree_fork(
                &memory,
                &plan_store,
                &source_session_id,
                &selection,
                &cancellation,
            )
            .await
            .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(AppEvent::TreeForkFinished {
                request_id,
                source_session_id,
                result: Box::new(result),
            }));
        });
    }

    pub(super) fn cancel_pending_tree_fork_for_transition(&mut self) {
        if let Some(pending) = self.pending_tree_fork.take() {
            pending.cancellation.cancel();
        }
    }

    pub(super) fn cancel_tree_fork(&mut self) -> bool {
        let Some(pending) = self.pending_tree_fork.as_ref() else {
            return false;
        };
        pending.cancellation.cancel();
        self.restore_tree_overlay_after_operation("Tree fork cancelled");
        self.state.set_status("Operation aborted");
        true
    }

    pub(super) async fn handle_tree_fork_finished(
        &mut self,
        request_id: u64,
        source_session_id: &str,
        result: Result<TreeForkResult, String>,
    ) -> color_eyre::Result<()> {
        let Some(pending) = self.pending_tree_fork.as_ref() else {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.host.memory, &result).await;
            }
            return Ok(());
        };
        if pending.request_id != request_id
            || pending.source_session_id != source_session_id
            || self.host.session_config.id != source_session_id
        {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.host.memory, &result).await;
            }
            return Ok(());
        }
        let pending = self
            .pending_tree_fork
            .take()
            .expect("matched tree fork must remain pending");
        if pending.cancellation.is_cancelled() {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.host.memory, &result).await;
            }
            return Ok(());
        }
        match result {
            Ok(result) => self.apply_tree_fork_result(result).await,
            Err(error) => {
                self.restore_tree_overlay_after_operation(&error);
                self.state.set_status("Tree fork failed");
                Ok(())
            }
        }
    }

    #[cfg(test)]
    pub(super) async fn fork_tree_session(
        &mut self,
        selection: TreeActionTarget,
    ) -> color_eyre::Result<()> {
        let cancellation = tokio_util::sync::CancellationToken::new();
        let result = create_tree_fork(
            &self.host.memory,
            &self.host.plan_store,
            &self.host.session_config.id,
            &selection,
            &cancellation,
        )
        .await?;
        self.apply_tree_fork_result(result).await
    }

    async fn apply_tree_fork_result(&mut self, result: TreeForkResult) -> color_eyre::Result<()> {
        let mut next_config = self.host.session_config.clone();
        next_config.id.clone_from(&result.target_session_id);
        let connection = self.host.connected_provider.clone();
        let warnings = self
            .replace_tui_session(next_config, connection, Some(&result.projection))
            .await?;

        self.pending_subagent_completions.clear();
        self.subagent_wait_eligible = false;
        let session_id = self.host.session_config.id.clone();
        self.state.plan.start_session(&session_id);
        self.apply_session_projection(&result.projection);
        self.persist_restored_goal().await?;

        let status = if self.host.connected_provider.is_some() {
            "Forked session"
        } else {
            "Forked session · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        if self.state.input_is_empty()
            && let Some(prompt) = result.editor_text
        {
            self.state.restore_prompt_text(&prompt);
        }
        self.state.set_status(status);

        self.show_startup_warnings(warnings);
        Ok(())
    }

    pub(super) fn apply_session_projection(&mut self, projection: &SessionProjectionSnapshot) {
        if projection.session_id != self.host.session_config.id {
            return;
        }
        let Ok(artifact_root) = self.host.session_config.tool_output_artifact_dir() else {
            return;
        };
        self.state.replace_history_projection_with_artifact_root(
            projection,
            &artifact_root,
            &self.host.session_config.cwd.join(".mimir").join("plans"),
        );
        self.apply_projection_runtime_state(projection, true, true);
    }

    pub(super) fn apply_live_session_projection(
        &mut self,
        projection: &SessionProjectionSnapshot,
        usage: &mimir_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    ) {
        if projection.session_id != self.host.session_config.id {
            return;
        }
        self.state.apply_live_history_projection(projection);
        self.state.stats.context_usage = *usage;
        if context_window > 0 {
            self.state.stats.context_window = context_window;
        }
        self.apply_projection_runtime_state(projection, false, false);
        self.refresh_status_from_session();
    }

    fn apply_projection_runtime_state(
        &mut self,
        projection: &SessionProjectionSnapshot,
        restore_input_mode: bool,
        restore_agent_messages: bool,
    ) {
        self.restore_plan_for_session(projection.plan_lifecycle.clone());

        if restore_agent_messages {
            self.host
                .session
                .restore_goal_projection(projection.goal.clone());
        }
        self.restore_pending_follow_ups(&projection.pending_prompt_commands);
        if restore_input_mode {
            let session_mode = projection
                .selected_mode
                .map_or(mimir_agent::SessionMode::Build, |selected| {
                    selected.session_mode()
                });
            self.sync_input_mode_to_session_mode(session_mode);
        }
        if restore_agent_messages && let Some(agent) = self.host.session.agent() {
            agent.restore_session_projection(projection);
        }
        self.sync_runtime_plan_artifact();
    }

    pub(super) fn refresh_status_from_session(&mut self) {
        if self.host.session.has_active_goal() {
            self.state.set_status_items(Vec::new());
        } else {
            self.state
                .set_status_items(self.host.session.status_items());
        }
    }

    pub(super) fn restore_pending_follow_ups(
        &mut self,
        commands: &[mimir_memory::SessionPromptCommand],
    ) {
        let follow_ups: Vec<_> = commands
            .iter()
            .cloned()
            .map(|command| {
                QueuedFollowUp::restored(
                    self.host.session_config.id.clone(),
                    self.hydrate_restored_follow_up(mimir_agent::RunInput::from_prompt_command(
                        command,
                    )),
                )
            })
            .collect();
        self.host.session.set_pending_follow_ups(follow_ups);
    }

    fn hydrate_restored_follow_up(&self, input: mimir_agent::RunInput) -> mimir_agent::RunInput {
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        let matches_plan = match input.task_intent() {
            mimir_agent::TaskIntent::PlanRefine { artifact }
            | mimir_agent::TaskIntent::PlanImplement { artifact, .. } => artifact.slug == plan.slug,
            _ => false,
        };
        if matches_plan {
            input.with_plan_markdown(plan.markdown.clone())
        } else {
            input
        }
    }
}

async fn create_tree_fork(
    memory: &mimir_memory::JsonlSessionStore,
    plan_store: &crate::plan::PlanStore,
    source_session_id: &str,
    selection: &TreeActionTarget,
    cancellation: &tokio_util::sync::CancellationToken,
) -> color_eyre::Result<TreeForkResult> {
    color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");
    let target_session_id = mimir_memory::new_session_id();
    let resolved = memory
        .resolve_session_selection(source_session_id, &selection.selected_entry_id)
        .await?;
    let target_leaf = resolved.target_leaf.clone();
    let source_projection = memory
        .project_session(source_session_id, target_leaf.clone())
        .await?;
    let source_plan = if let Some(lifecycle) = source_projection.plan_lifecycle.as_ref() {
        let snapshot = plan_store.artifact_snapshot(source_session_id, &lifecycle.artifact);
        let document = crate::plan::PlanStore::load_artifact(&snapshot)?.ok_or_else(|| {
            color_eyre::eyre::eyre!(
                "active plan artifact '{}' is missing",
                snapshot.path().display()
            )
        })?;
        Some((lifecycle.clone(), document))
    } else {
        None
    };
    color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");

    memory
        .fork(
            source_session_id,
            &selection.selected_entry_id,
            &target_session_id,
            target_leaf,
        )
        .await?;
    let mut copied_plan_path = None;
    let operation = async {
        if let Some((mut lifecycle, source_document)) = source_plan {
            let forked_document = plan_store.copy_for_session(
                &target_session_id,
                &source_document,
                &lifecycle.artifact.display_name,
            )?;
            copied_plan_path = Some(forked_document.path.clone());
            lifecycle.artifact = mimir_types::PlanArtifactIdentity::new(
                forked_document.slug.clone(),
                forked_document.slug.clone(),
                lifecycle.artifact.display_name,
            );
            memory
                .append_entries(
                    &target_session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PlanLifecycle(lifecycle)],
                )
                .await?;
        }
        color_eyre::eyre::ensure!(!cancellation.is_cancelled(), "Tree fork cancelled");
        let projection = memory
            .project_session(&target_session_id, SessionLeafTarget::Default)
            .await?;
        Ok::<_, color_eyre::Report>(TreeForkResult {
            target_session_id: target_session_id.clone(),
            projection,
            editor_text: resolved.editor_text,
            copied_plan_path: copied_plan_path.clone(),
        })
    }
    .await;
    if operation.is_err() {
        if let Some(path) = copied_plan_path {
            let _ = std::fs::remove_file(path);
        }
        let _ = memory.delete_session(&target_session_id).await;
    }
    operation
}

async fn cleanup_tree_fork_result(
    memory: &mimir_memory::JsonlSessionStore,
    result: &TreeForkResult,
) {
    if let Some(path) = result.copied_plan_path.as_ref() {
        let _ = std::fs::remove_file(path);
    }
    let _ = memory.delete_session(&result.target_session_id).await;
}
