//! Frontend-owned loading tasks. Runtime operations retain their existing ownership.
use std::{future::Future, sync::Arc};

use super::{
    App,
    events::{AppEvent, Event},
};
use crate::{
    llm::connection::{self, Connection},
    runtime::{config::SessionConfigChange, session_registry::SessionAttachment},
    state::Overlay,
};

pub(super) struct PendingTransition {
    pub id: u64,
    pub task: tokio::task::JoinHandle<()>,
    pub ready_result: Option<Result<TransitionResult, String>>,
}

pub(crate) enum TransitionResult {
    Configured {
        message: String,
        /// Diagnostics for the warnings store, kept out of `message`.
        warnings: Vec<String>,
        model: bool,
        feedback: bool,
    },
    PlanDecision {
        document: crate::plan::PlanDocument,
        result: Result<(), String>,
    },

    Session {
        attachment: Arc<SessionAttachment>,
        broker: mimir_plugin::TuiBrokerService,
        updates: crate::runtime::controller::delivery::DeliveryReceiver,
        projection: Arc<mimir_memory::SessionProjectionSnapshot>,
        prepared: Box<crate::state::AppState>,
        render_cache: Option<Box<crate::ui::TranscriptRenderCache>>,
        warnings: Vec<String>,
        editor_text: Option<String>,
    },
}

impl std::fmt::Debug for TransitionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Configured { message, .. } => f.debug_tuple("Configured").field(message).finish(),
            Self::PlanDecision { document, .. } => {
                f.debug_tuple("PlanDecision").field(&document.slug).finish()
            }
            Self::Session { attachment, .. } => f.debug_tuple("Session").field(attachment).finish(),
        }
    }
}

pub(crate) async fn resolve_and_configure_connection(
    controller: Arc<crate::runtime::controller::SessionController>,
    store: crate::config::ConfigStore,
    mut config: crate::session::SessionConfig,
    connection: Option<Connection>,
) -> Result<Option<Connection>, String> {
    let (mut credentials, _) = store.load_auth();
    let connection = if let Some(connection) = connection {
        Some(connection)
    } else {
        let (saved, _) = connection::saved_default_connection_with_discovery(
            &store,
            &mut config,
            &credentials,
            &tokio_util::sync::CancellationToken::new(),
        )
        .await
        .map_err(|error| error.to_string())?;
        saved.or_else(|| connection::first_available_connection(&config, &credentials))
    };
    let Some(connection) = connection else {
        return Ok(None);
    };
    super::model_flow::refresh_connection_credentials(
        &store,
        connection.provider_id(),
        &mut credentials,
    )
    .await?;
    let connection = connection::connection_for_saved_model(
        connection.provider_id(),
        connection.model(),
        &config,
        &credentials,
    )
    .map_err(|error| error.to_string())?;
    controller
        .configure(SessionConfigChange {
            provider: Some(connection.provider_id().into()),
            model: Some(connection.model().into()),
            settings: Some(config),
            ..Default::default()
        })
        .await?;
    Ok(Some(connection))
}

impl App {
    pub(super) const fn transition_pending(&self) -> bool {
        self.pending_transition.is_some()
    }

    /// Starts the single pending transition and returns its identity.
    pub(super) fn start_transition(
        &mut self,
        operation: impl Future<Output = Result<TransitionResult, String>> + Send + 'static,
    ) -> Option<u64> {
        if self.transition_pending() {
            return None;
        }
        let id = self.next_background_request_id();
        let sender = self.events.sender();
        // The loading task owns accepted management work until it settles;
        // rendering stays responsive and old-session teardown cannot race it.
        let extension_tasks = std::mem::take(&mut self.extension_tasks);
        let stream_cancellations = std::mem::take(&mut self.stream_cancellation_tasks);
        let task = tokio::spawn(async move {
            for (_, task) in extension_tasks {
                let _ = task.await;
            }
            for (_, cancellation) in stream_cancellations {
                let _ = cancellation.handle.await;
            }
            let result = operation.await;
            let _ = sender.send(Event::App(AppEvent::TransitionFinished {
                id,
                result: Box::new(result),
            }));
        });
        self.pending_transition = Some(PendingTransition {
            id,
            task,
            ready_result: None,
        });
        Some(id)
    }

    pub(super) fn configure_in_background(
        &mut self,
        change: SessionConfigChange,
        message: String,
        feedback: bool,
    ) {
        let controller = self.controller().clone();
        self.start_transition(async move {
            controller.configure(change).await?;
            Ok(TransitionResult::Configured {
                message,
                warnings: Vec::new(),
                model: false,
                feedback,
            })
        });
    }

    /// Configures the session first, then saves the global default. A failed save keeps the
    /// active connection and is reported, never rolled back.
    pub(super) fn connect_in_background(
        &mut self,
        connection: Option<Connection>,
        save: bool,
    ) -> Option<u64> {
        if self.transition_pending() {
            return None;
        }
        let controller = self.controller().clone();
        let store = self.config_store.config_store().clone();
        let config = self.session.config.clone();
        self.start_transition(async move {
            let connection =
                resolve_and_configure_connection(controller, store.clone(), config, connection)
                    .await?;
            let Some(connection) = connection else {
                return Ok(TransitionResult::Configured {
                    message: "Select a model with /model".into(),
                    warnings: Vec::new(),
                    model: false,
                    feedback: false,
                });
            };
            let (message, feedback) = match save
                .then(|| {
                    store.save_global_default_model(connection.provider_id(), connection.model())
                })
                .transpose()
            {
                Ok(_) => ("Ready".to_string(), false),
                Err(error) => (
                    format!(
                        "Using {}; default could not be saved: {error}",
                        connection.display_label()
                    ),
                    true,
                ),
            };
            Ok(TransitionResult::Configured {
                message,
                warnings: Vec::new(),
                model: true,
                feedback,
            })
        })
    }

    pub(super) fn open_session_in_background(
        &mut self,
        config: crate::session::SessionConfig,
        restore: bool,
        editor_text: Option<String>,
    ) {
        if self.transition_pending() {
            return;
        }
        self.cancel_stats();
        self.state.view.overlay = Overlay::None;
        let runtime = self.config_store.clone();
        let connection = self.session.connection.clone();
        let mode = self.session_mode();
        let width = self.state.view.messages_area.map(|area| area.width);
        self.start_transition(async move {
            let (attachment, warnings) = runtime
                .open_controller(
                    crate::runtime::SessionHostOpen {
                        session_config: config,
                        mode,
                        frontend: crate::runtime::SessionFrontend::Tui,
                        interactive: true,
                        connection,
                        resolve_default: false,
                        mcp_servers: Vec::new(),
                        require_trace: false,
                        tool_extensions: mimir_tools::Extensions::default(),
                    },
                    restore,
                )
                .await?;
            let broker = attachment.controller.attach_tui().await?;
            let (projection, updates) = attachment.controller.delivery_snapshot().await?;
            if let Some(goal) = attachment.controller.presentation().goal.clone() {
                crate::goal::persist_changes(
                    attachment.controller.memory(),
                    &projection.session_id,
                    &goal,
                )
                .await
                .map_err(|error| error.to_string())?;
            }
            let preparing = Arc::clone(&projection);
            let config = attachment.controller.presentation().config.clone();
            let live_invocations = updates.live_invocations().to_vec();
            let (prepared, render_cache) = tokio::task::spawn_blocking(move || {
                let mut state = crate::state::AppState::for_session(&config.id);
                state.replace_history_projection_with_artifact_root(
                    &preparing,
                    &config
                        .tool_output_artifact_dir()
                        .map_err(|error| error.to_string())?,
                    &config.cwd.join(".mimir").join("plans"),
                );
                state.transcript.restore_live_invocations(&live_invocations);
                let render_cache = width.map(|width| {
                    Box::new(crate::ui::TranscriptRenderCache::for_history(
                        &config.id, &state, width,
                    ))
                });
                Ok::<_, String>((Box::new(state), render_cache))
            })
            .await
            .map_err(|error| error.to_string())??;
            Ok(TransitionResult::Session {
                attachment,
                broker,
                updates,
                projection,
                prepared,
                render_cache,
                warnings,
                editor_text,
            })
        });
    }

    /// Whether the open model picker is waiting on transition `id`. Late results for a picker
    /// the user already closed never reopen it.
    fn model_picker_waits_on(&self, id: u64) -> bool {
        matches!(&self.state.view.overlay, Overlay::Model(model) if model.is_pending(id))
    }

    /// A model picker waiting on transition `id` returns to browsing with the failure, keeping
    /// its query and highlight; any other failure is reported in the transcript.
    fn report_transition_failure(&mut self, id: u64, error: &str) {
        match &mut self.state.view.overlay {
            Overlay::Model(model) if model.is_pending(id) => {
                model.fail_pending(format!("Could not use this model: {error}"));
            }
            _ => self
                .state
                .push_system(format!("Could not finish loading: {error}")),
        }
    }

    pub(super) fn finish_deferred_transition(&mut self) {
        if !self.stream_cancellation_tasks.is_empty() || self.controller().cancellation_is_pending()
        {
            return;
        }
        let Some(pending) = self.pending_transition.as_mut() else {
            return;
        };
        let Some(result) = pending.ready_result.take() else {
            return;
        };
        let id = pending.id;
        self.finish_transition(id, result);
    }

    pub(super) fn finish_transition(&mut self, id: u64, result: Result<TransitionResult, String>) {
        if self
            .pending_transition
            .as_ref()
            .is_none_or(|pending| pending.id != id)
        {
            return;
        }
        if !self.stream_cancellation_tasks.is_empty() || self.controller().cancellation_is_pending()
        {
            // Loading may finish after cancellation was accepted. Keep both the
            // old attachment and loaded result owned until recovery has settled,
            // without joining cleanup in the input/render event loop.
            self.pending_transition
                .as_mut()
                .expect("matched transition")
                .ready_result = Some(result);
            return;
        }
        self.pending_transition = None;
        self.apply_transition_result(id, result);
    }

    fn apply_transition_result(&mut self, id: u64, result: Result<TransitionResult, String>) {
        match result {
            Err(error) => {
                if !self.state.is_shell_mode() {
                    self.sync_input_mode_to_session_mode(self.controller().presentation().mode);
                }
                self.report_transition_failure(id, &error);
            }
            Ok(TransitionResult::Configured {
                message,
                warnings,
                model,
                feedback,
            }) => {
                if feedback {
                    self.state.push_system(message.clone());
                }
                for warning in warnings {
                    self.state.add_warning(warning);
                }
                self.session = self.controller().presentation().as_ref().clone();
                self.provider_credentials = self.config_store.config_store().load_auth().0;
                if model && self.model_picker_waits_on(id) {
                    self.close_overlay();
                } else {
                    self.refresh_model_inventory();
                }
                self.refresh_agents_overlay();
            }
            Ok(TransitionResult::PlanDecision { result, .. }) => {
                // SessionUpdate::PlanChanged is the sole owner of lifecycle state.
                if let Err(error) = result {
                    self.state
                        .push_system(format!("Error saving plan decision: {error}"));
                }
            }

            Ok(TransitionResult::Session {
                attachment,
                broker,
                updates,
                projection,
                prepared,
                render_cache,
                warnings,
                editor_text,
            }) => {
                self.cancel_stats();
                self.cancel_sessions();
                self.pending_shell_command = None;
                self.pending_turn_input_echo = None;
                let previous = std::mem::replace(&mut self.attachment, attachment);
                let sender = self.events.sender();
                // The registry owns retirement; this task reports its outcome without blocking rendering.
                tokio::spawn(async move {
                    previous.controller.detach_tui().await;
                    if let Err(error) = previous.release().await {
                        let _ = sender.send(Event::App(AppEvent::SessionCleanupFailed(error)));
                    }
                });
                self.updates = updates;
                self.session = self.controller().presentation().as_ref().clone();
                self.memory = self.controller().memory().clone();
                self.subagents = self.controller().subagents();
                self.tui_broker = broker;
                self.plan_store = crate::plan::PlanStore::for_cwd(&self.session.config.cwd);
                self.subagent_wait_eligible = false;
                self.pending_clipboard_paste = None;
                self.cancel_composer_completion();
                let draft = std::mem::take(&mut self.state.prompt);
                let earlier_warnings = std::mem::take(&mut self.state.view.warnings);
                self.state = *prepared;
                self.state.view.warnings = earlier_warnings;
                self.prepared_transcript_cache = render_cache;
                self.finish_session_projection(&projection);
                self.reconcile_delivery_checkpoint(&self.updates.checkpoint());
                if let Some(connection) = &self.session.connection {
                    self.state.stats.context_window = connection.context_window();
                }
                self.state.prompt = draft;
                self.state.view.overlay = Overlay::None;
                if self.state.input_is_empty()
                    && let Some(text) = editor_text
                {
                    self.state.restore_prompt_text(&text);
                }
                self.sync_tui_composer();
                for warning in warnings {
                    self.state.add_warning(warning);
                }
            }
        }
        self.state.request_redraw();
    }
}
