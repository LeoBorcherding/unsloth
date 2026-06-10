use crate::commands::{CommandId, CommandPalette};
use crate::session::{SessionListItem, load_sessions};
use crate::state::{LoginOverlay, LoginStage, Overlay, SessionsOverlay};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};

use super::events::AppEvent;
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        if self.handle_key_preflight(key_event).await? {
            return Ok(());
        }

        match (key_event.modifiers, key_event.code) {
            (_, KeyCode::Char('/'))
                if !self.state.view.is_streaming && self.state.input_is_empty() =>
            {
                self.disarm_quit();
                self.open_command_menu();
            }
            (KeyModifiers::CONTROL, KeyCode::Char('c')) | (_, KeyCode::Esc)
                if self.state.view.is_streaming =>
            {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            (KeyModifiers::CONTROL, KeyCode::Char('c')) if self.state.input_is_empty() => {
                self.arm_quit();
            }
            (KeyModifiers::CONTROL, KeyCode::Char('c' | 'u')) => {
                self.disarm_quit();
                self.state.clear_input();
            }
            (modifiers, KeyCode::Char('t' | 'T')) if modifiers.contains(KeyModifiers::CONTROL) => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            (modifiers, KeyCode::Enter)
                if !self.state.view.is_streaming
                    && (modifiers.contains(KeyModifiers::ALT)
                        || modifiers.contains(KeyModifiers::SHIFT)) =>
            {
                self.disarm_quit();
                self.state.insert_prompt_newline();
            }
            (_, KeyCode::Enter) if !self.state.view.is_streaming => {
                self.disarm_quit();
                if let Some(prompt) = self.state.submit_input() {
                    self.events.send(AppEvent::SubmitInput(prompt));
                }
            }
            (_, KeyCode::Up)
                if !self.state.view.is_streaming && self.state.can_browse_input_history() =>
            {
                self.disarm_quit();
                self.state.history_previous();
            }
            (_, KeyCode::Down)
                if !self.state.view.is_streaming && self.state.is_browsing_input_history() =>
            {
                self.disarm_quit();
                self.state.history_next();
            }
            (_, KeyCode::Up) if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_up(1);
            }
            (_, KeyCode::Down) if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_down(1);
            }
            (_, KeyCode::PageUp) => {
                self.disarm_quit();
                self.state.scroll_up(10);
            }
            (_, KeyCode::PageDown) => {
                self.disarm_quit();
                self.state.scroll_down(10);
            }
            (_, KeyCode::Home) => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            (_, KeyCode::End) => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            _ if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.handle_prompt_key(key_event);
            }
            _ => {}
        }
        Ok(())
    }

    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    async fn handle_key_preflight(&mut self, key_event: KeyEvent) -> color_eyre::Result<bool> {
        if !self.state.view.is_streaming
            && key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            self.disarm_quit();
            self.open_commands();
            return Ok(true);
        }

        if self.state.view.overlay.is_open() {
            self.handle_overlay_key_events(key_event).await?;
            return Ok(true);
        }

        if self.state.transcript.transcript_expansion_is_open()
            && self.handle_transcript_expansion_key(key_event)
        {
            return Ok(true);
        }

        Ok(false)
    }

    pub(super) fn handle_mouse_event(&mut self, mouse_event: MouseEvent) {
        if self.state.view.overlay.is_open() {
            return;
        }

        match mouse_event.kind {
            MouseEventKind::ScrollUp => self.state.scroll_up(MOUSE_SCROLL_ROWS),
            MouseEventKind::ScrollDown => self.state.scroll_down(MOUSE_SCROLL_ROWS),
            _ => {}
        }
    }

    pub(super) fn handle_paste(&mut self, text: &str) {
        self.disarm_quit();
        if self.state.transcript.transcript_expansion_is_open() {
            return;
        }
        match &mut self.state.view.overlay {
            Overlay::CommandMenu(commands) | Overlay::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
            }
            Overlay::Login(login) => match login.stage {
                LoginStage::Credentials => login.active_editor_mut().insert_str(text),
                LoginStage::ModelPicker => {
                    login.model_filter.insert_str(text);
                    login.clamp_model_selection();
                }
                LoginStage::Validating => {}
            },
            Overlay::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
            }
            Overlay::None => self.state.insert_str(text),
        }
        self.state.view.dirty = true;
    }

    #[expect(
        clippy::future_not_send,
        reason = "overlay handling may await session loading while owning TUI state"
    )]
    async fn handle_overlay_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        let action = match &mut self.state.view.overlay {
            Overlay::None => OverlayAction::None,
            Overlay::CommandMenu(commands) => handle_command_menu_key(commands, key_event),
            Overlay::Commands(commands) => handle_command_key(commands, key_event),
            Overlay::Login(login) => handle_login_key(login, key_event),
            Overlay::Sessions(sessions) => handle_sessions_key(sessions, key_event),
        };

        match action {
            OverlayAction::None => {}
            OverlayAction::Close => self.close_overlay(),
            OverlayAction::OpenCommands => self.open_commands(),
            OverlayAction::OpenLogin => self.open_login(),
            OverlayAction::OpenSessions => {
                let sessions = load_sessions(&self.session_config.dir).await;
                self.open_sessions(sessions);
            }
            OverlayAction::ShowHelp => self.show_help(),
            OverlayAction::SubmitLogin => self.submit_login(),
            OverlayAction::ConnectModel(model) => self.connect_model(&model).await?,
            OverlayAction::ResumeSession(session) => self.resume_session(session).await?,
        }
        self.state.view.dirty = true;
        Ok(())
    }

    fn handle_transcript_expansion_key(&mut self, key_event: KeyEvent) -> bool {
        match (key_event.modifiers, key_event.code) {
            (modifiers, KeyCode::Char('c' | 'C'))
                if self.state.view.is_streaming && modifiers.contains(KeyModifiers::CONTROL) =>
            {
                false
            }
            (_, KeyCode::Esc) => {
                self.disarm_quit();
                self.state.close_transcript_expansion();
                true
            }
            (modifiers, KeyCode::Char('n' | 'N')) if modifiers.contains(KeyModifiers::CONTROL) => {
                self.disarm_quit();
                self.state.show_full_session_transcript();
                self.state.scroll_to_bottom();
                true
            }
            (_, KeyCode::Up) => {
                self.disarm_quit();
                self.state.scroll_up(1);
                true
            }
            (_, KeyCode::Down) => {
                self.disarm_quit();
                self.state.scroll_down(1);
                true
            }
            (_, KeyCode::PageUp) => {
                self.disarm_quit();
                self.state.scroll_up(10);
                true
            }
            (_, KeyCode::PageDown) => {
                self.disarm_quit();
                self.state.scroll_down(10);
                true
            }
            (_, KeyCode::Home) => {
                self.disarm_quit();
                self.state.scroll_to_top();
                true
            }
            (_, KeyCode::End) => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
                true
            }
            _ => true,
        }
    }
}

enum OverlayAction {
    None,
    Close,
    OpenCommands,
    OpenLogin,
    OpenSessions,
    ShowHelp,
    SubmitLogin,
    ConnectModel(String),
    ResumeSession(SessionListItem),
}

fn handle_command_key(commands: &mut CommandPalette, key_event: KeyEvent) -> OverlayAction {
    match key_event.code {
        KeyCode::Esc => OverlayAction::Close,
        KeyCode::Up => {
            commands.select_previous();
            OverlayAction::None
        }
        KeyCode::Down | KeyCode::Tab => {
            commands.select_next();
            OverlayAction::None
        }
        KeyCode::Enter => dispatch_command(commands.selected_command().map(|command| command.id)),
        _ => {
            commands.filter.handle_key(key_event);
            commands.clamp_selection();
            OverlayAction::None
        }
    }
}

fn handle_command_menu_key(commands: &mut CommandPalette, key_event: KeyEvent) -> OverlayAction {
    match key_event.code {
        KeyCode::Esc => OverlayAction::Close,
        KeyCode::Backspace if commands.is_bare_slash() => OverlayAction::Close,
        KeyCode::Up => {
            commands.select_previous();
            OverlayAction::None
        }
        KeyCode::Down | KeyCode::Tab => {
            commands.select_next();
            OverlayAction::None
        }
        KeyCode::Enter => dispatch_command(commands.selected_command().map(|command| command.id)),
        _ => {
            commands.filter.handle_key(key_event);
            commands.clamp_selection();
            OverlayAction::None
        }
    }
}

const fn dispatch_command(command: Option<CommandId>) -> OverlayAction {
    match command {
        Some(CommandId::Login) => OverlayAction::OpenLogin,
        Some(CommandId::Sessions) => OverlayAction::OpenSessions,
        Some(CommandId::Help) => OverlayAction::ShowHelp,
        None => OverlayAction::None,
    }
}

fn handle_sessions_key(sessions: &mut SessionsOverlay, key_event: KeyEvent) -> OverlayAction {
    match key_event.code {
        KeyCode::Esc => OverlayAction::OpenCommands,
        KeyCode::Up => {
            sessions.select_previous();
            OverlayAction::None
        }
        KeyCode::Down | KeyCode::Tab => {
            sessions.select_next();
            OverlayAction::None
        }
        KeyCode::Enter => sessions
            .selected_session()
            .map_or(OverlayAction::None, OverlayAction::ResumeSession),
        _ => {
            sessions.filter.handle_key(key_event);
            sessions.clamp_selection();
            OverlayAction::None
        }
    }
}

fn handle_login_key(login: &mut LoginOverlay, key_event: KeyEvent) -> OverlayAction {
    match login.stage {
        LoginStage::Credentials => match key_event.code {
            KeyCode::Esc => OverlayAction::OpenCommands,
            KeyCode::Tab | KeyCode::BackTab => {
                login.next_field();
                OverlayAction::None
            }
            KeyCode::Enter => OverlayAction::SubmitLogin,
            _ => {
                login.active_editor_mut().handle_key(key_event);
                OverlayAction::None
            }
        },
        LoginStage::Validating => match key_event.code {
            KeyCode::Esc => OverlayAction::Close,
            _ => OverlayAction::None,
        },
        LoginStage::ModelPicker => match key_event.code {
            KeyCode::Esc => {
                login.stage = LoginStage::Credentials;
                OverlayAction::None
            }
            KeyCode::Up => {
                login.select_previous_model();
                OverlayAction::None
            }
            KeyCode::Down | KeyCode::Tab => {
                login.select_next_model();
                OverlayAction::None
            }
            KeyCode::Enter => login
                .selected_model()
                .map_or(OverlayAction::None, OverlayAction::ConnectModel),
            _ => {
                login.model_filter.handle_key(key_event);
                login.clamp_model_selection();
                OverlayAction::None
            }
        },
    }
}
