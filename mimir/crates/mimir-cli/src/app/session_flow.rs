use std::sync::Arc;

use crate::agent;
use crate::llm::openai_compatible;
use crate::session::{SessionListItem, load_messages};
use crate::state::{LoginOverlay, Overlay, SessionsOverlay};

use super::{
    App, ConnectedProvider, QUIT_CONFIRM_STATUS,
    events::{AppEvent, Event},
};

impl App {
    pub(super) fn open_login(&mut self) {
        let request_id = self.allocate_login_request_id();
        self.state.view.overlay = Overlay::Login(Box::new(LoginOverlay::new(request_id)));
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
        self.state.push_system("Shortcuts: / command menu · /plan plan mode · Shift-Tab toggle Chat/Plan · ! bash mode · Ctrl-P plan view · Ctrl-T full tool output · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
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
        let credentials = match &self.state.view.overlay {
            Overlay::Login(login) => match login.credentials() {
                Ok(credentials) => credentials,
                Err(error) => {
                    if let Overlay::Login(login) = &mut self.state.view.overlay {
                        login.show_error(error);
                    }
                    self.state.set_status("Login error");
                    return;
                }
            },
            _ => return,
        };

        let request_id = self.allocate_login_request_id();
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_validating(request_id);
        }
        self.state.set_status("Validating provider");

        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = openai_compatible::fetch_models(credentials).await;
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
        let credentials = match &self.state.view.overlay {
            Overlay::Login(login) => login
                .credentials()
                .map_err(|error| color_eyre::eyre::eyre!(error))?,
            _ => return Ok(()),
        };

        let agent = agent::build_agent(&credentials, model, &self.session_config).await?;

        self.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        self.connected_provider = Some(ConnectedProvider {
            credentials,
            model: model.to_string(),
        });
        self.state.view.overlay = Overlay::None;
        self.state
            .set_status(format!("Connected · openai-compatible/{model}"));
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
        self.restore_plan_from_messages(&messages)?;

        let status = if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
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
