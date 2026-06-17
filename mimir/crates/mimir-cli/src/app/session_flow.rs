use std::sync::Arc;

use crate::llm::connection::{self, ConnectionDraft};
use crate::session::{SessionListItem, load_messages};
use crate::state::{LoginOverlay, Overlay, SessionsOverlay};

use super::{
    App, QUIT_CONFIRM_STATUS,
    events::{AppEvent, Event},
};

impl App {
    pub(super) fn open_login(&mut self) {
        let request_id = self.allocate_login_request_id();
        self.state.view.overlay = Overlay::Login(Box::new(LoginOverlay::with_provider_api_keys(
            request_id,
            self.provider_api_keys.clone(),
        )));
        self.state.set_status("Login");
    }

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
        self.state.push_system("Shortcuts: / command menu · /codebase Codebase Mode · /plan plan mode · Shift-Tab toggle Chat/Plan · ! bash mode · Ctrl-P plan view · Ctrl-T full transcript · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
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

    pub(super) fn disarm_quit(&mut self) {
        if self.quit_armed {
            self.quit_armed = false;
            if self.state.view.status == QUIT_CONFIRM_STATUS {
                self.state.set_status("Ready");
            }
        }
    }

    pub(super) fn submit_login(&mut self) {
        #[cfg(not(test))]
        let mut auth_save_error = None;
        #[cfg(test)]
        let auth_save_error: Option<String> = None;
        let draft = match &mut self.state.view.overlay {
            Overlay::Login(login) => match login.stage {
                crate::state::LoginStage::ProviderApiKey => {
                    match login.entered_provider_api_key() {
                        Ok((provider_id, api_key)) => {
                            self.provider_api_keys
                                .insert(provider_id.clone(), api_key.clone());
                            login.remember_provider_api_key(provider_id.clone(), api_key.clone());
                            #[cfg(not(test))]
                            if let Err(error) =
                                crate::config::save_provider_api_key(&provider_id, &api_key)
                            {
                                auth_save_error = Some(error.to_string());
                            }
                            ConnectionDraft::Registry {
                                provider_id,
                                auth: cersei::provider::router::RegistryAuth::ApiKey(api_key),
                            }
                        }
                        Err(error) => {
                            login.error = Some(error);
                            self.state.set_status("Login error");
                            return;
                        }
                    }
                }
                crate::state::LoginStage::CustomCredentials => match login.custom_credentials() {
                    Ok(credentials) => ConnectionDraft::CustomOpenAi { credentials },
                    Err(error) => {
                        login.error = Some(error);
                        self.state.set_status("Login error");
                        return;
                    }
                },
                _ => return,
            },
            _ => return,
        };

        if let Some(error) = auth_save_error {
            self.state
                .push_system(format!("Error saving auth: {error}"));
        }
        self.start_model_fetch(draft);
    }

    pub(super) fn fetch_provider_models(&mut self, provider_id: &str) {
        let draft = match &self.state.view.overlay {
            Overlay::Login(login) => login.selected_provider_connection_draft(),
            _ => return,
        };
        let draft = match draft {
            Ok(draft) => draft,
            Err(error) => {
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.show_error(error);
                }
                self.state.set_status("Login error");
                return;
            }
        };

        if let ConnectionDraft::Registry {
            provider_id: selected,
            ..
        } = &draft
            && selected != provider_id
        {
            return;
        }

        self.start_model_fetch(draft);
    }

    fn start_model_fetch(&mut self, draft: ConnectionDraft) {
        let request_id = self.allocate_login_request_id();
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_validating(request_id, draft.clone());
        }
        self.state.set_status("Fetching models");

        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = connection::fetch_models(draft).await;
            let _ = sender.send(Event::App(AppEvent::ModelsFetched { request_id, result }));
        });
    }

    pub(super) fn handle_models_fetched(
        &mut self,
        request_id: u64,
        result: Result<Vec<String>, String>,
    ) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        if login.request_id != request_id {
            return;
        }

        match result {
            Ok(models) => {
                login.show_models(models);
                self.state.set_status("Select model");
            }
            Err(error) => {
                login.show_error(error);
                self.state.set_status("Login error");
            }
        }
    }

    pub(super) async fn connect_model(&mut self, model: &str) -> color_eyre::Result<()> {
        let connection = match &self.state.view.overlay {
            Overlay::Login(login) => login
                .connection_for_model(model)
                .map_err(|error| color_eyre::eyre::eyre!(error))?,
            _ => return Ok(()),
        };

        let agent = self.build_agent_for_connection(&connection).await?;

        self.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        self.connected_provider = Some(connection.clone());
        self.state.view.overlay = Overlay::None;
        self.state
            .set_status(format!("Connected · {}", connection.display_label()));
        Ok(())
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
        self.session_config.id = session.id;
        let messages = load_messages(&self.session_config).await?;
        self.state.replace_history(&messages);
        self.restore_plan_for_session()?;

        let status = if let Some(provider) = &self.connected_provider {
            let provider = provider.clone();
            let agent = self.build_agent_for_connection(&provider).await?;
            agent.restore_todo_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            "Session resumed"
        } else {
            "Session selected · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        self.state.set_status(status);
        Ok(())
    }

    pub(super) fn refresh_todos_from_session(&mut self) {
        self.state.set_todos(self.session.todos());
    }

    const fn allocate_login_request_id(&mut self) -> u64 {
        let request_id = self.next_login_request_id;
        self.next_login_request_id = self.next_login_request_id.saturating_add(1);
        request_id
    }
}
