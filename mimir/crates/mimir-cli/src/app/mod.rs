use std::sync::Arc;

pub mod events;
mod input;

use crate::agent;
use crate::app::events::{AppEvent, Event, EventHandler};
use crate::llm::openai_compatible;
use crate::session::{CerseiSession, SessionConfig, SessionListItem, load_messages};
use crate::state::{AppState, LoginOverlay, Overlay, SessionsOverlay};
use crate::ui::terminal::TerminalHost;

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// The event loop ticks at 30 FPS, so 15 ticks gives a steady 500 ms cursor blink.
const CURSOR_BLINK_TICKS: u8 = 15;
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";

#[derive(Debug)]
pub struct App {
    pub state: AppState,
    pub session: CerseiSession,
    session_config: SessionConfig,
    connected_provider: Option<ConnectedProvider>,
    pub events: EventHandler,
    next_login_request_id: u64,
    cursor_blink_ticks: u8,
    quit_armed: bool,
}

#[derive(Debug, Clone)]
struct ConnectedProvider {
    credentials: openai_compatible::Credentials,
    model: String,
}

impl App {
    pub fn new() -> Self {
        Self {
            state: AppState::new(),
            session: CerseiSession::new(),
            session_config: SessionConfig::new(),
            connected_provider: None,
            events: EventHandler::new(),
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        Self {
            state: AppState::new(),
            session: CerseiSession::new(),
            session_config: SessionConfig::new(),
            connected_provider: None,
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[cfg(test)]
    fn new_with_session_config(events: EventHandler, session_config: SessionConfig) -> Self {
        Self {
            state: AppState::new(),
            session: CerseiSession::new(),
            session_config,
            connected_provider: None,
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI loop is awaited on the main task and owns non-Send Ratatui state"
    )]
    pub(crate) async fn run(mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        let mut render_due = true;
        while !self.state.view.should_quit {
            if render_due {
                terminal.draw(&mut self)?;
                self.state.mark_clean();
            }

            if self.session.is_streaming() {
                match self.next_streaming_action().await? {
                    StreamingAction::Event(event) => {
                        let is_tick = matches!(event, Event::Tick);
                        self.handle_event(event).await?;
                        render_due = if is_tick && self.state.view.is_streaming {
                            true
                        } else {
                            self.state.view.dirty
                        };
                    }
                    StreamingAction::Agent(event) => {
                        self.handle_agent_event(event.map(|event| *event));
                        render_due = !self.state.view.is_streaming && self.state.view.dirty;
                    }
                }
            } else {
                let event = self.events.next().await?;
                self.handle_event(event).await?;
                render_due = self.state.view.dirty;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI loop is awaited on the main task and owns non-Send Ratatui state"
    )]
    async fn next_streaming_action(&mut self) -> color_eyre::Result<StreamingAction> {
        tokio::select! {
            biased;
            event = self.events.next() => Ok(StreamingAction::Event(event?)),
            agent_event = self.session.next_event() => {
                Ok(StreamingAction::Agent(agent_event.map(Box::new)))
            },
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI event handler owns non-Send Ratatui state on the main task"
    )]
    async fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            Event::Tick => self.tick(),
            Event::Crossterm(event) => match event {
                crossterm::event::Event::Key(key_event)
                    if key_event.kind == crossterm::event::KeyEventKind::Press =>
                {
                    self.handle_key_events(key_event).await?;
                }
                crossterm::event::Event::Paste(text) if !self.state.view.is_streaming => {
                    self.handle_paste(&text);
                }
                crossterm::event::Event::Mouse(mouse_event) => {
                    self.handle_mouse_event(mouse_event);
                }
                crossterm::event::Event::Resize(_, _) => {
                    self.state.request_redraw();
                }
                _ => {}
            },
            Event::App(app_event) => self.handle_app_event(app_event),
        }
        Ok(())
    }

    fn handle_app_event(&mut self, app_event: AppEvent) {
        match app_event {
            AppEvent::SubmitInput(prompt) => {
                self.disarm_quit();
                self.submit_prompt(&prompt);
            }
            AppEvent::ModelsFetched { request_id, result } => {
                self.handle_models_fetched(request_id, result);
            }
            AppEvent::Cancel => {
                self.disarm_quit();
                self.session.cancel();
                self.state.cancel_stream();
            }
            AppEvent::Quit => self.state.quit(),
        }
    }

    fn handle_agent_event(&mut self, event: Option<cersei::events::AgentEvent>) {
        if let Some(event) = event {
            self.state.apply_agent_event(event);
        } else if self.state.view.is_streaming {
            self.state.commit_assistant();
        }
    }

    fn submit_prompt(&mut self, prompt: &str) {
        self.state.push_user(prompt);
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /login.");
            self.state.set_status("No agent attached");
            return;
        }

        self.state.begin_stream();
        if let Err(error) = self.session.start(prompt) {
            self.state.fail_stream(error.to_string());
        }
    }

    fn open_commands(&mut self) {
        self.state.view.overlay =
            Overlay::Commands(Box::new(crate::commands::CommandPalette::dialog()));
        self.state.set_status("Commands");
    }

    fn open_command_menu(&mut self) {
        self.state.view.overlay =
            Overlay::CommandMenu(Box::new(crate::commands::CommandPalette::inline()));
        self.state.set_status("Commands");
    }

    fn open_login(&mut self) {
        let request_id = self.allocate_login_request_id();
        self.state.view.overlay = Overlay::Login(Box::new(LoginOverlay::new(request_id)));
        self.state.set_status("Login");
    }

    fn open_sessions(&mut self, sessions: color_eyre::Result<Vec<SessionListItem>>) {
        self.state.view.overlay = match sessions {
            Ok(sessions) => Overlay::Sessions(Box::new(SessionsOverlay::new(sessions))),
            Err(error) => {
                Overlay::Sessions(Box::new(SessionsOverlay::with_error(error.to_string())))
            }
        };
        self.state.set_status("Sessions");
    }

    fn close_overlay(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.set_status("Ready");
    }

    fn show_help(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.push_system("Shortcuts: / command menu · Ctrl-P command dialog · Ctrl-T full tool output · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
        self.state.set_status("Help");
    }

    fn arm_quit(&mut self) {
        if self.quit_armed {
            self.events.send(AppEvent::Quit);
            return;
        }

        self.quit_armed = true;
        self.state.set_status(QUIT_CONFIRM_STATUS);
    }

    fn disarm_quit(&mut self) {
        if self.quit_armed {
            self.quit_armed = false;
            if self.state.view.status == QUIT_CONFIRM_STATUS {
                self.state.set_status("Ready");
            }
        }
    }

    fn submit_login(&mut self) {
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

    fn handle_models_fetched(&mut self, request_id: u64, result: Result<Vec<String>, String>) {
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

    async fn connect_model(&mut self, model: &str) -> color_eyre::Result<()> {
        let credentials = match &self.state.view.overlay {
            Overlay::Login(login) => login
                .credentials()
                .map_err(|error| color_eyre::eyre::eyre!(error))?,
            _ => return Ok(()),
        };

        let agent = agent::build_agent(&credentials, model, &self.session_config).await?;

        self.session.attach_agent(Arc::new(agent));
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
    async fn resume_session(&mut self, session: SessionListItem) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session_config.id = session.id;
        let messages = load_messages(&self.session_config).await?;
        self.state.replace_history(&messages);

        let status = if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
            self.session.attach_agent(Arc::new(agent));
            "Session resumed"
        } else {
            "Session selected · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        self.state.set_status(status);
        Ok(())
    }

    const fn allocate_login_request_id(&mut self) -> u64 {
        let request_id = self.next_login_request_id;
        self.next_login_request_id = self.next_login_request_id.saturating_add(1);
        request_id
    }

    pub const fn tick(&mut self) {
        self.cursor_blink_ticks = self.cursor_blink_ticks.saturating_add(1);
        if self.cursor_blink_ticks >= CURSOR_BLINK_TICKS {
            self.cursor_blink_ticks = 0;
            self.state.toggle_cursor();
        }
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

enum StreamingAction {
    Event(Event),
    Agent(Option<Box<cersei::events::AgentEvent>>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::load_sessions;
    use cersei::prelude::Message;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEventKind};
    use serde_json::json;
    use std::path::PathBuf;
    use std::time::Duration;

    #[tokio::test]
    async fn ctrl_c_while_streaming_queues_cancel() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Cancel) => {}
            event => panic!("expected cancel app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn escape_while_streaming_queues_cancel() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Cancel) => {}
            event => panic!("expected cancel app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn resize_event_requests_redraw() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.mark_clean();

        app.handle_event(Event::Crossterm(crossterm::event::Event::Resize(120, 40)))
            .await
            .unwrap();

        assert!(app.state.view.dirty);
    }

    #[tokio::test]
    async fn ctrl_c_empty_prompt_requires_second_press_to_quit() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.quit_armed);
        assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Quit) => {}
            event => panic!("expected quit app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn q_inserts_text_instead_of_quitting() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "q");
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn escape_idle_does_not_quit() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(!app.state.view.should_quit);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );
    }

    #[test]
    fn cancel_app_event_adds_operation_aborted_message() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_app_event(AppEvent::Cancel);

        assert!(!app.state.view.is_streaming);
        assert_eq!(app.state.view.status, "Operation aborted");
        let turn = app
            .state
            .transcript
            .turns
            .last()
            .expect("abort message should be added");
        assert_eq!(turn.role, crate::state::TurnRole::System);
        assert_eq!(turn.text_content(), "Operation aborted");
    }

    #[tokio::test]
    async fn enter_submits_buffered_input() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("hello agent");

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt, "hello agent"),
            event => panic!("expected submit app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn slash_opens_inline_command_menu() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();

        let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
            panic!("expected inline command menu");
        };
        assert_eq!(commands.filter.text(), "/");
        assert!(app.state.prompt.is_empty());
    }

    #[tokio::test]
    async fn ctrl_p_opens_command_dialog_without_clearing_draft() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft prompt");

        app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::Commands(_)));
        assert_eq!(app.state.prompt.text(), "draft prompt");

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert_eq!(app.state.prompt.text(), "draft prompt");
    }

    #[tokio::test]
    async fn inline_command_menu_filters_live() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
            .await
            .unwrap();

        let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
            panic!("expected inline command menu");
        };
        let filtered = commands.filtered_commands();
        assert_eq!(commands.filter.text(), "/se");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, crate::commands::CommandId::Sessions);
    }

    #[tokio::test]
    async fn inline_sessions_command_opens_sessions_overlay() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let session_config = SessionConfig {
            id: "fresh-session".to_string(),
            dir: tempdir.path().to_path_buf(),
            cwd: PathBuf::from("/workspace/app"),
        };
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        for character in ['s', 'e', 's', 's'] {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
    }

    #[tokio::test]
    async fn backspace_on_bare_slash_closes_inline_command_menu() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::None));
    }

    #[tokio::test]
    async fn escape_closes_open_overlay() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.open_commands();

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::None));
    }

    #[tokio::test]
    async fn modified_enter_inserts_prompt_newline() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("first");

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT))
            .await
            .unwrap();
        app.state.insert_str("second");

        assert_eq!(app.state.prompt.text(), "first\nsecond");
    }

    #[tokio::test]
    async fn ctrl_u_clears_prompt() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft");

        app.handle_key_events(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.state.prompt.is_empty());
    }

    #[tokio::test]
    async fn up_keeps_non_empty_multiline_prompt_in_editor() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("history");
        app.state.submit_input();
        app.state.insert_str("draft");

        app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "draft");
    }

    #[tokio::test]
    async fn page_up_scrolls_chat_with_non_empty_prompt() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft");
        app.state.update_transcript_scroll_dimensions(20, 5);

        app.handle_key_events(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "draft");
        assert!(!app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 5);
    }

    #[test]
    fn mouse_wheel_scrolls_chat() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.update_transcript_scroll_dimensions(20, 5);

        app.handle_mouse_event(crossterm::event::MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });

        assert!(!app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 9);
    }

    #[test]
    fn mouse_wheel_does_not_scroll_behind_overlay() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.update_transcript_scroll_dimensions(20, 5);
        app.open_commands();

        app.handle_mouse_event(crossterm::event::MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });

        assert!(app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 15);
    }

    #[test]
    fn tick_toggles_cursor_after_blink_interval() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        for _ in 0..CURSOR_BLINK_TICKS.saturating_sub(1) {
            app.tick();
        }
        assert!(app.state.view.cursor_visible);

        app.tick();

        assert!(!app.state.view.cursor_visible);
    }

    #[tokio::test]
    async fn paste_inserts_multiline_prompt_text() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_event(Event::Crossterm(crossterm::event::Event::Paste(
            "first\nsecond".to_string(),
        )))
        .await
        .unwrap();

        assert_eq!(app.state.prompt.text(), "first\nsecond");
    }

    #[tokio::test]
    async fn enter_on_session_resumes_full_transcript() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let session_config = SessionConfig {
            id: "fresh-session".to_string(),
            dir: tempdir.path().to_path_buf(),
            cwd: PathBuf::from("/workspace/app"),
        };
        let content = [
            json!({
                "type": "session",
                "version": 3,
                "id": "session-a",
                "timestamp": "2026-06-08T10:00:00Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-08T10:01:00Z",
                "message": Message::user("root prompt")
            }),
            json!({
                "type": "message",
                "id": "old-leaf",
                "parentId": "root",
                "timestamp": "2026-06-08T10:02:00Z",
                "message": Message::assistant("old answer")
            }),
            json!({
                "type": "message",
                "id": "new-leaf",
                "parentId": "root",
                "timestamp": "2026-06-08T10:03:00Z",
                "message": Message::assistant("new answer")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        std::fs::write(
            tempdir.path().join("session-a.jsonl"),
            format!("{content}\n"),
        )
        .expect("session file should be written");

        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let sessions = load_sessions(&app.session_config.dir).await;
        app.open_sessions(sessions);

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.session_config.id, "session-a");
        assert!(matches!(app.state.view.overlay, Overlay::None));
        let contents = app
            .state
            .transcript
            .turns
            .iter()
            .map(crate::state::Turn::text_content)
            .collect::<Vec<_>>();
        assert_eq!(contents, ["root prompt", "new answer"]);
        assert_eq!(app.state.view.status, "Session selected · connect a model");
    }
}
