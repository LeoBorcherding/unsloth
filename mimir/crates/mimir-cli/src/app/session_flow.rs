use std::sync::Arc;

use crate::llm::connection::Connection;
use crate::session::{SessionListItem, load_transcript};
use crate::state::{Overlay, SessionsOverlay};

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
        self.state.push_system("Shortcuts: / command menu · /plan plan mode · Shift-Tab toggle Chat/Plan · ! bash mode · Ctrl-P plan view · Ctrl-T full transcript · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
        self.state.set_status("Help");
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
        let supports_thinking = connection.model_supports_thinking().unwrap_or(false);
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
        let save_result = match connection {
            Connection::Registry {
                provider_id, model, ..
            } => {
                self.session_config.default_provider = Some(provider_id.clone());
                self.session_config.default_model = Some(model.clone());
                self.config_store
                    .save_global_default_model(provider_id, model)
            }
            Connection::CustomOpenAi { model, .. } => {
                if let Some(provider_id) = custom_provider_id {
                    self.session_config.default_provider = Some(provider_id.to_string());
                    self.session_config.default_model = Some(model.clone());
                    self.config_store
                        .save_global_default_model(provider_id, model)
                } else {
                    Err(std::io::Error::other(
                        "custom provider must be defined in models.json",
                    ))
                }
            }
        };

        if let Err(error) = save_result {
            self.state
                .set_status(format!("Connected · save error: {error}"));
        } else {
            self.state
                .set_status(format!("Connected · {}", connection.display_label()));
        }
    }

    pub(super) fn reload_saved_connection_settings(&mut self) {
        let (settings, _) = self.config_store.load_settings(&self.session_config.cwd);
        self.session_config.model = settings.model;
        self.session_config.default_provider = settings.default_provider;
        self.session_config.default_model = settings.default_model;
        self.session_config.hidden_models = settings.hidden_models;
        self.session_config.custom_providers = settings.custom_providers;
    }

    #[expect(
        clippy::future_not_send,
        reason = "session resume mutates non-Send TUI state on the main task"
    )]
    pub(super) async fn resume_session(
        &mut self,
        session: SessionListItem,
    ) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session.clear_plan_artifact();
        self.session_config.id = session.id;
        let transcript = load_transcript(&self.session_config).await?;
        let messages = self.state.replace_history_transcript(&transcript)?;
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

    pub(super) fn refresh_status_from_session(&mut self) {
        self.state.set_status_items(self.session.status_items());
    }
}
