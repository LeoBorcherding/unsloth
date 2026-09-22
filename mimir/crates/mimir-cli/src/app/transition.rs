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
    pub label: &'static str,
    pub task: tokio::task::JoinHandle<()>,
}

pub(crate) enum TransitionResult {
    Configured {
        message: String,
        model: bool,
        feedback: bool,
    },
    PlanDecision {
        document: crate::plan::PlanDocument,
        result: Result<(), String>,
        decision: mimir_plugin::session_control::PlanDecision,
    },

    Session {
        attachment: Arc<SessionAttachment>,
        broker: mimir_plugin::TuiBrokerService,
        projection: Arc<mimir_memory::SessionProjectionSnapshot>,
        prepared: Box<crate::state::AppState>,
        render_cache: Option<Box<crate::ui::TranscriptRenderCache>>,
        warnings: Vec<String>,
        message: &'static str,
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
    pub(super) fn transition_pending(&mut self) -> bool {
        if let Some(pending) = &self.pending_transition {
            self.state.set_status(pending.label);
            true
        } else {
            false
        }
    }

    pub(super) fn start_transition(
        &mut self,
        label: &'static str,
        operation: impl Future<Output = Result<TransitionResult, String>> + Send + 'static,
    ) {
        if self.transition_pending() {
            return;
        }
        let id = self.next_background_request_id();
        let sender = self.events.sender();
        // The loading task owns accepted management work until it settles;
        // rendering stays responsive and old-session teardown cannot race it.
        let extension_tasks = std::mem::take(&mut self.extension_tasks);
        let task = tokio::spawn(async move {
            for (_, task) in extension_tasks {
                let _ = task.await;
            }
            let result = operation.await;
            let _ = sender.send(Event::App(AppEvent::TransitionFinished {
                id,
                result: Box::new(result),
            }));
        });
        self.pending_transition = Some(PendingTransition { id, label, task });
        self.state.set_status(label);
    }

    pub(super) fn configure_in_background(
        &mut self,
        change: SessionConfigChange,
        message: String,
        feedback: bool,
    ) {
        let controller = self.controller().clone();
        self.start_transition("Updating settings…", async move {
            controller.configure(change).await?;
            Ok(TransitionResult::Configured {
                message,
                model: false,
                feedback,
            })
        });
    }

    pub(super) fn connect_in_background(&mut self, connection: Option<Connection>, save: bool) {
        if self.transition_pending() {
            return;
        }
        self.state.view.overlay = Overlay::None;
        let controller = self.controller().clone();
        let store = self.config_store.config_store().clone();
        let config = self.session.config.clone();
        self.start_transition("Connecting model…", async move {
            let connection =
                resolve_and_configure_connection(controller, store.clone(), config, connection)
                    .await?;
            let Some(connection) = connection else {
                return Ok(TransitionResult::Configured {
                    message: "Select a model with /model".into(),
                    model: false,
                    feedback: false,
                });
            };
            let mut message = "Ready".to_string();
            if save
                && let Err(error) =
                    store.save_global_default_model(connection.provider_id(), connection.model())
            {
                message = format!("Model saved with error: {error}");
            }
            Ok(TransitionResult::Configured {
                message,
                model: true,
                feedback: false,
            })
        });
    }

    pub(super) fn open_session_in_background(
        &mut self,
        config: crate::session::SessionConfig,
        restore: bool,
        message: &'static str,
        editor_text: Option<String>,
    ) {
        if self.transition_pending() {
            return;
        }
        self.state.view.overlay = Overlay::None;
        let runtime = self.config_store.clone();
        let connection = self.session.connection.clone();
        let mode = self.session_mode();
        let width = self.state.view.messages_area.map(|area| area.width);
        self.start_transition("Loading session…", async move {
            let (attachment, warnings, restored) = runtime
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
            let projection = match restored {
                Some(projection) => projection,
                None => attachment.controller.projection().await?,
            };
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
            let (prepared, render_cache) = tokio::task::spawn_blocking(move || {
                let mut state = crate::state::AppState::for_session(&config.id);
                state.replace_history_projection_with_artifact_root(
                    &preparing,
                    &config
                        .tool_output_artifact_dir()
                        .map_err(|error| error.to_string())?,
                    &config.cwd.join(".mimir").join("plans"),
                );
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
                projection,
                prepared,
                render_cache,
                warnings,
                message,
                editor_text,
            })
        });
    }

    pub(super) fn finish_transition(&mut self, id: u64, result: Result<TransitionResult, String>) {
        if self
            .pending_transition
            .as_ref()
            .is_none_or(|pending| pending.id != id)
        {
            return;
        }
        self.pending_transition = None;
        match result {
            Err(error) => {
                if !self.state.is_shell_mode() {
                    self.sync_input_mode_to_session_mode(self.controller().presentation().mode);
                }
                self.state
                    .push_system(format!("Could not finish loading: {error}"));
                self.state.set_status("Loading failed · draft retained");
            }
            Ok(TransitionResult::Configured {
                message,
                model,
                feedback,
            }) => {
                if feedback {
                    self.state.push_system(message.clone());
                }
                self.session = self.controller().presentation().as_ref().clone();
                self.provider_credentials = self.config_store.config_store().load_auth().0;
                if model {
                    self.state.view.overlay = Overlay::None;
                }
                self.sync_runtime_plan_artifact();
                self.refresh_agents_overlay();
                let overridden = model
                    && self.session.connection.as_ref().is_some_and(|connection| {
                        self.trusted_project_overrides_default_model(
                            connection.provider_id(),
                            connection.model(),
                        )
                    });
                self.state.set_status(if overridden && message == "Ready" {
                    "Project settings override saved default model".into()
                } else {
                    message
                });
            }
            Ok(TransitionResult::PlanDecision {
                document,
                result,
                decision,
            }) => match result {
                Ok(()) => {
                    // SessionUpdate::PlanChanged is the sole owner of lifecycle state.
                    // This transition only settles the TUI's loading presentation.
                    match decision {
                        mimir_plugin::session_control::PlanDecision::SaveAndStop => self
                            .state
                            .set_status(format!("Plan saved · {}", document.path.display())),
                        mimir_plugin::session_control::PlanDecision::Implement => {
                            self.state.set_status("Implementing plan");
                        }
                    }
                }
                Err(error) => {
                    self.state
                        .push_system(format!("Error saving plan decision: {error}"));
                    self.state.set_status("Plan decision failed");
                }
            },

            Ok(TransitionResult::Session {
                attachment,
                broker,
                projection,
                prepared,
                render_cache,
                warnings,
                message,
                editor_text,
            }) => {
                self.clear_stream_control();
                self.pending_shell_command = None;
                self.pending_turn_input_echo = None;
                self.applied_steering_before_receipt.clear();
                self.active_agent_turn_interruption = super::AgentTurnInterruption::None;
                let previous = std::mem::replace(&mut self.attachment, attachment);
                let sender = self.events.sender();
                // The registry owns retirement; this task reports its outcome without blocking rendering.
                tokio::spawn(async move {
                    previous.controller.detach_tui().await;
                    if let Err(error) = previous.release().await {
                        let _ = sender.send(Event::App(AppEvent::SessionCleanupFailed(error)));
                    }
                });
                self.updates = self.controller().subscribe();
                self.session = self.controller().presentation().as_ref().clone();
                self.memory = self.controller().memory().clone();
                self.subagents = self.controller().subagents();
                self.tui_broker = broker;
                self.plan_store = crate::plan::PlanStore::for_cwd(&self.session.config.cwd);
                self.subagent_wait_eligible = false;
                self.pending_clipboard_paste = None;
                self.cancel_composer_completion();
                let draft = std::mem::take(&mut self.state.prompt);
                self.state = *prepared;
                self.prepared_transcript_cache = render_cache;
                self.finish_session_projection(&projection);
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
                self.state.set_status(if self.session.connection.is_some() {
                    message.to_string()
                } else {
                    format!("{message} · connect a model")
                });
                self.show_startup_warnings(warnings);
            }
        }
        self.state.request_redraw();
    }
}
