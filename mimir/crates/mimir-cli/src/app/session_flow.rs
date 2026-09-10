use std::sync::Arc;

use mimir_agent::{TreeNavigationRequest, TreeNavigationTarget};
use mimir_memory::SessionProjectionSnapshot;
use mimir_tools::web_search::WebSearchProvider;

#[cfg(test)]
use crate::llm::connection::Connection;
use crate::runtime::config::SessionConfigChange;
use crate::session::{SessionListItem, SessionListResult, ThinkingEffort, load_sessions};
use crate::ui::theme;

use crate::state::{
    Overlay, SessionsOverlay, SettingsOverlay, SubagentSetting, TreeActionTarget,
    TreeNavigationSelection, TreeOverlay,
};

use super::{
    App, QUIT_CONFIRM_STATUS,
    events::{AppEvent, TreeForkResult},
};

impl App {
    pub(super) fn open_sessions(&mut self) {
        let request_id = self.next_background_request_id();
        self.pending_sessions_request = Some(request_id);
        self.state.view.overlay = Overlay::Sessions(Box::new(SessionsOverlay::loading(request_id)));
        self.state.set_status("Sessions");
        let dir = self.session.config.dir.clone();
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
            self.session.config.web_search_provider,
            self.session.config.theme_name.clone(),
            theme::available_theme_names(),
        )));
        self.state.set_status("Settings");
    }

    pub(super) fn open_agents(&mut self) {
        self.state.view.overlay = Overlay::Agents(Box::new(crate::state::AgentsOverlay::new(
            self.subagents.snapshots(),
            self.subagents.types(),
            self.subagents.catalog_warnings(),
            self.session.config.subagents.clone(),
        )));
        self.state.set_status("Agents");
    }

    pub(super) fn set_subagent_settings(
        &mut self,
        settings: crate::config::SubagentSettings,
        _changed: SubagentSetting,
    ) {
        if self.transition_pending() {
            return;
        }
        if let Err(error) = self
            .config_store
            .config_store()
            .save_global_subagent_settings(&settings)
        {
            self.state
                .set_status(format!("Agents · save error: {error}"));
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.subagents = settings;
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            "Agents · settings updated".into(),
            false,
        );
    }

    pub(super) fn stop_subagent(&mut self, run_id: &str) {
        match self.subagents.stop(run_id) {
            Ok(()) => self.state.set_status(format!("Agents · stopped {run_id}")),
            Err(error) => self.state.set_status(format!("Agents · {error}")),
        }
        self.refresh_agents_overlay();
    }

    pub(super) fn steer_subagent(&mut self, run_id: &str, attempt: u32, message: String) {
        match self.subagents.steer(run_id, attempt, message) {
            Ok(delivery) => self.state.set_status(match delivery.not_delivered {
                None => format!("Agents · guidance queued for {run_id} attempt {attempt}"),
                Some(reason) => format!(
                    "Agents · guidance not delivered ({reason:?}); attempt {} is {}. Reassess before sending again.",
                    delivery.snapshot.attempt,
                    delivery.snapshot.status.label(),
                ),
            }),
            Err(error) => self.state.set_status(format!("Agents · {error}")),
        }
        self.refresh_agents_overlay();
    }

    pub(super) fn refresh_subagents(&mut self) {
        if self.session.connection.is_none() {
            self.state.set_status("Agents · connect a model to refresh");
            return;
        }
        self.configure_in_background(
            SessionConfigChange::default(),
            "Agents · refreshed".into(),
            false,
        );
    }

    pub(super) fn refresh_agents_overlay(&mut self) {
        if !matches!(&self.state.view.overlay, Overlay::Agents(_)) {
            return;
        }
        let runs = self.subagents.snapshots();
        let definitions = self.subagents.types();
        let warnings = self.subagents.catalog_warnings();
        if let Overlay::Agents(overlay) = &mut self.state.view.overlay
            && overlay.refresh(runs, definitions, warnings)
        {
            self.state.request_redraw();
        }
    }

    pub(super) fn set_theme(&mut self, theme_name: &str) {
        if self.transition_pending() {
            return;
        }
        if let Err(error) = theme::set_active_theme(theme_name) {
            self.state.set_status(format!("Settings · {error}"));
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.theme_name = theme::active_theme_name();
        let message = match self
            .config_store
            .config_store()
            .save_global_theme(&config.theme_name)
        {
            Ok(()) => format!("Settings · theme {}", config.theme_name),
            Err(error) => format!("Settings · save error: {error}"),
        };
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            message,
            false,
        );
    }

    pub(super) fn set_web_search_provider(&mut self, provider: WebSearchProvider) {
        if self.transition_pending() {
            return;
        }
        let mut config = self.controller().configuration().settings;
        config.web_search_provider = provider;
        let message = match self
            .config_store
            .config_store()
            .save_global_web_search_provider(provider)
        {
            Ok(()) => format!("Settings · web search {provider}"),
            Err(error) => format!("Settings · save error: {error}"),
        };
        self.configure_in_background(
            SessionConfigChange {
                settings: Some(config),
                ..Default::default()
            },
            message,
            false,
        );
    }

    pub(super) fn set_thinking_effort(&mut self, effort: ThinkingEffort, feedback: Option<String>) {
        if self.transition_pending() {
            return;
        }
        let report = feedback.is_some();
        let message = match self
            .config_store
            .config_store()
            .save_global_thinking_effort(effort)
        {
            Ok(()) => feedback
                .unwrap_or_else(|| format!("Thinking effort switched to {}", effort.as_str())),
            Err(error) => format!("Settings · save error: {error}"),
        };
        self.configure_in_background(
            SessionConfigChange {
                reasoning: Some(effort),
                ..Default::default()
            },
            message,
            report,
        );
    }

    pub(super) fn start_new_session(&mut self) {
        if self.transition_pending() {
            return;
        }
        self.cancel_pending_tree_fork_for_transition();
        self.cancel_pending_compression();
        let mut config = self.session.config.clone();
        config.id = mimir_memory::new_session_id();
        self.open_session_in_background(config, false, "New session", None);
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

    pub(super) fn connect_model(&mut self, model: &str) -> color_eyre::Result<()> {
        if self.transition_pending() {
            return Ok(());
        }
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
                &self.session.config,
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

        self.connect_in_background(Some(connection), true);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn set_connected_provider(
        &mut self,
        connection: Connection,
        supports_thinking: bool,
    ) {
        self.state.stats.context_window = connection.context_window();
        self.session.connection = Some(connection);
        self.session.supports_thinking = supports_thinking;
    }

    pub(super) fn reload_saved_connection_settings(&mut self) {
        let (settings, _) = self.config_store.config_store().load_settings_with_project(
            &self.session.config.cwd,
            self.session.config.project_trusted,
        );
        self.session.config.apply_settings(settings);
    }

    pub(super) fn resume_session(&mut self, session: SessionListItem) {
        if self.transition_pending() || session.id == self.session.config.id {
            return;
        }
        self.cancel_pending_tree_fork_for_transition();
        self.cancel_pending_compression();
        let mut config = self.session.config.clone();
        config.id = session.id;
        self.open_session_in_background(config, true, "Session resumed", None);
    }

    pub(super) fn open_tree(&mut self) {
        let request_id = self.next_background_request_id();
        let session_id = self.session.config.id.clone();
        self.state.view.overlay = Overlay::Tree(Box::new(TreeOverlay::loading(
            request_id,
            session_id.clone(),
        )));
        self.state.set_status("Session tree");
        let memory = self.memory.clone();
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
        if session_id != self.session.config.id {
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
        if self.session.runtime_state.is_none() {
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
        if let Err(error) = self.controller().navigate_tree(request) {
            if !self.restore_tree_overlay_after_operation(error.clone()) {
                self.state.fail_stream(error.clone());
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
        self.clear_stream_control();
        self.state.end_parent_agent_execution();
        self.pending_mcp_command = None;
        self.cancel_pending_compression();

        let request_id = self.next_background_request_id();
        let source_session_id = self.session.config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_tree_fork = Some(super::PendingTreeFork {
            request_id,
            source_session_id: source_session_id.clone(),
            cancellation: cancellation.clone(),
        });
        let memory = self.memory.clone();
        let plan_store = self.plan_store.clone();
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
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        };
        if pending.request_id != request_id
            || pending.source_session_id != source_session_id
            || self.session.config.id != source_session_id
        {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        }
        let pending = self
            .pending_tree_fork
            .take()
            .expect("matched tree fork must remain pending");
        if pending.cancellation.is_cancelled() {
            if let Ok(result) = result {
                cleanup_tree_fork_result(&self.memory, &result).await;
            }
            return Ok(());
        }
        match result {
            Ok(result) => {
                self.apply_tree_fork_result(result);
                Ok(())
            }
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
            &self.memory,
            &self.plan_store,
            &self.session.config.id,
            &selection,
            &cancellation,
        )
        .await?;
        self.apply_tree_fork_result(result);
        Ok(())
    }

    fn apply_tree_fork_result(&mut self, result: TreeForkResult) {
        if self.transition_pending() {
            return;
        }
        let mut config = self.session.config.clone();
        config.id = result.target_session_id;
        self.open_session_in_background(config, true, "Forked session", result.editor_text);
    }

    pub(super) fn apply_session_projection(&mut self, projection: &SessionProjectionSnapshot) {
        if projection.session_id != self.session.config.id {
            return;
        }
        let Ok(artifact_root) = self.session.config.tool_output_artifact_dir() else {
            return;
        };
        self.state.replace_history_projection_with_artifact_root(
            projection,
            &artifact_root,
            &self.session.config.cwd.join(".mimir").join("plans"),
        );
        self.finish_session_projection(projection);
    }

    pub(super) fn finish_session_projection(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_runtime_state(projection, true);
        self.reconcile_live_session();
    }

    pub(super) fn apply_live_session_projection(
        &mut self,
        projection: &SessionProjectionSnapshot,
        usage: &mimir_agent::context_analyzer::PromptTokenUsage,
        context_window: u64,
    ) {
        if projection.session_id != self.session.config.id {
            return;
        }
        self.state.apply_live_history_projection(projection);
        self.state.stats.context_usage = *usage;
        if context_window > 0 {
            self.state.stats.context_window = context_window;
        }
        self.apply_projection_runtime_state(projection, false);
        self.refresh_status_from_session();
    }

    fn apply_projection_runtime_state(
        &mut self,
        projection: &SessionProjectionSnapshot,
        restore_input_mode: bool,
    ) {
        self.restore_plan_for_session(projection.plan_lifecycle.clone());

        if restore_input_mode {
            let session_mode = projection
                .selected_mode
                .map_or(mimir_agent::SessionMode::Build, |selected| {
                    selected.session_mode()
                });
            self.sync_input_mode_to_session_mode(session_mode);
        }
        self.sync_runtime_plan_artifact();
    }

    pub(super) fn refresh_status_from_session(&mut self) {
        self.state.set_status_items(
            self.session
                .runtime_state
                .as_ref()
                .and_then(mimir_tools::ToolRuntimeState::get_status_update)
                .map(|snapshot| snapshot.items)
                .unwrap_or_default(),
        );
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
        Ok::<_, color_eyre::Report>(TreeForkResult {
            target_session_id: target_session_id.clone(),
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
