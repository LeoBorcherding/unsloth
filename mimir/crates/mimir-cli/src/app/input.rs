use crate::commands::{CommandId, CommandPalette};
use crate::session::{SessionListItem, load_sessions};
use crate::state::{
    CodebaseOverlay, CodebaseOverlayItem, InputMode, LoginConnectionOption, LoginOverlay,
    LoginStage, Overlay, SessionsOverlay, prompt::normalize_paste_newlines,
};
use crate::ui::plan_tab_at;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};

use super::events::AppEvent;
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "central key dispatch keeps mode precedence visible in one place"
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
            (_, KeyCode::Char('!'))
                if !self.state.view.is_streaming
                    && self.state.input_is_empty()
                    && !self.state.is_bash_mode() =>
            {
                self.disarm_quit();
                self.state.enter_bash_mode();
                self.state.set_status("Bash Mode");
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
                    if self.state.is_bash_mode() {
                        self.run_user_bash(&prompt).await;
                    } else {
                        self.events.send(AppEvent::SubmitInput(prompt));
                    }
                } else if self.state.is_bash_mode() {
                    self.run_user_bash("").await;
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
        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('p' | 'P'))
        {
            self.disarm_quit();
            if self.state.plan.action.is_some() {
                self.state.plan.close_actions();
                self.state.plan.close_view();
                self.set_input_mode(InputMode::Chat);
                return Ok(true);
            }
            self.toggle_plan_view();
            return Ok(true);
        }

        if self.state.view.overlay.is_open() {
            self.handle_overlay_key_events(key_event).await?;
            return Ok(true);
        }

        if !self.state.view.is_streaming
            && self.state.plan.action.is_some()
            && self.handle_plan_action_key(key_event).await?
        {
            return Ok(true);
        }

        if self.state.plan.view_open
            && self.handle_plan_view_key(key_event, !self.state.view.is_streaming)
        {
            return Ok(true);
        }

        if !self.state.view.is_streaming && matches!(key_event.code, KeyCode::BackTab) {
            self.disarm_quit();
            if self.state.is_bash_mode() {
                self.set_input_mode(InputMode::Chat);
                self.state.clear_input();
            } else {
                self.toggle_plan_mode();
            }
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
            MouseEventKind::Down(_) if self.state.plan.view_open => {
                if let Some(area) = self.state.view.messages_area
                    && let Some(tab) =
                        plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                {
                    self.state.plan.select_tab(tab);
                    self.state.view.dirty = true;
                }
            }
            MouseEventKind::ScrollUp if self.state.plan.view_open => {
                self.state.plan_scroll_up(MOUSE_SCROLL_ROWS);
            }
            MouseEventKind::ScrollDown if self.state.plan.view_open => {
                self.state.plan_scroll_down(MOUSE_SCROLL_ROWS);
            }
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
        let text = normalize_paste_newlines(text);
        let text = text.as_ref();
        match &mut self.state.view.overlay {
            Overlay::CommandMenu(commands) | Overlay::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
            }
            Overlay::Codebase(_) => {}
            Overlay::Login(login) => match login.stage {
                LoginStage::ProviderApiKey => {
                    login.api_key.insert_str(text);
                }
                LoginStage::CustomCredentials => {
                    login.active_editor_mut().insert_str(text);
                }
                LoginStage::ModelPicker => {
                    login.model_filter.insert_str(text);
                    login.clamp_model_selection();
                }
                LoginStage::ConnectionMenu | LoginStage::ProviderList | LoginStage::Validating => {}
            },
            Overlay::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
            }
            Overlay::None => self.state.insert_paste(text),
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
            Overlay::Codebase(codebase) => handle_codebase_key(codebase, key_event),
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
            OverlayAction::ShowCodebase => self.open_codebase_settings(),
            OverlayAction::ToggleCodebaseMode => self.toggle_codebase_mode().await,
            OverlayAction::ToggleCodebaseAutoIndex => self.toggle_codebase_auto_index().await,
            OverlayAction::SubmitPlanPrompt(prompt) => {
                self.state.view.overlay = Overlay::None;
                self.submit_prompt(&format!("/plan {prompt}"));
            }
            OverlayAction::TogglePlanMode => {
                self.state.view.overlay = Overlay::None;
                self.toggle_plan_mode();
            }
            OverlayAction::ShowHelp => self.show_help(),
            OverlayAction::SubmitLogin => self.submit_login(),
            OverlayAction::FetchProviderModels(provider_id) => {
                self.fetch_provider_models(&provider_id);
            }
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

    fn toggle_plan_view(&mut self) {
        self.disarm_quit();
        if self.state.plan.has_document() || self.state.is_plan_mode() {
            self.state.plan.toggle_view();
            if self.state.plan.view_open {
                self.state.set_status("Plan view");
            } else {
                self.state.set_status("Ready");
            }
        } else {
            self.state.set_status("No plan yet");
        }
        self.state.view.dirty = true;
    }

    #[expect(
        clippy::future_not_send,
        reason = "plan action handling can rebuild session while owning TUI state"
    )]
    async fn handle_plan_action_key(&mut self, key_event: KeyEvent) -> color_eyre::Result<bool> {
        let Some(action) = &mut self.state.plan.action else {
            return Ok(false);
        };

        match key_event.code {
            KeyCode::Esc | KeyCode::Char('b' | 'B') => {
                self.state.plan.close_actions();
                self.state.plan.close_view();
                self.set_input_mode(InputMode::Chat);
            }
            KeyCode::Up => action.select_previous(),
            KeyCode::Down => action.select_next(),
            KeyCode::Enter => {
                let selected = action.selected_action();
                self.handle_plan_action(selected).await?;
            }
            _ => return Ok(true),
        }
        self.state.view.dirty = true;
        Ok(true)
    }

    fn handle_plan_view_key(&mut self, key_event: KeyEvent, allow_actions: bool) -> bool {
        match key_event.code {
            KeyCode::Esc | KeyCode::Char('b' | 'B')
                if allow_actions && self.state.plan.action.is_none() =>
            {
                self.state.plan.close_view();
                self.state.set_status("Ready");
            }
            KeyCode::Tab | KeyCode::Right => self.state.plan.select_next_tab(),
            KeyCode::Left => self.state.plan.select_previous_tab(),
            KeyCode::Up if self.state.plan.action.is_none() || !allow_actions => {
                self.state.plan_scroll_up(1);
            }
            KeyCode::Down if self.state.plan.action.is_none() || !allow_actions => {
                self.state.plan_scroll_down(1);
            }
            KeyCode::PageUp => self.state.plan_scroll_up(10),
            KeyCode::PageDown => self.state.plan_scroll_down(10),
            KeyCode::Home => self.state.plan_scroll_to_top(),
            KeyCode::End => self.state.plan_scroll_to_bottom(),
            KeyCode::Char('o' | 'O') if allow_actions => self.show_plan_path(),
            KeyCode::Char('s' | 'S') if allow_actions => self.save_current_plan(),
            _ => return false,
        }
        self.state.view.dirty = true;
        true
    }
}

enum OverlayAction {
    None,
    Close,
    OpenCommands,
    OpenLogin,
    OpenSessions,
    ShowCodebase,
    ToggleCodebaseMode,
    ToggleCodebaseAutoIndex,
    SubmitPlanPrompt(String),
    TogglePlanMode,
    ShowHelp,
    SubmitLogin,
    FetchProviderModels(String),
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
        KeyCode::Enter => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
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
        KeyCode::Enter => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
        _ => {
            commands.filter.handle_key(key_event);
            commands.clamp_selection();
            OverlayAction::None
        }
    }
}

fn plan_prompt_from_filter(commands: &CommandPalette) -> Option<String> {
    let text = commands.filter.text();
    let rest = text.trim().strip_prefix("/plan")?;
    if rest.is_empty() || !rest.chars().next().is_some_and(char::is_whitespace) {
        return None;
    }
    let prompt = rest.trim();
    (!prompt.is_empty()).then(|| prompt.to_string())
}

const fn dispatch_command(command: Option<CommandId>) -> OverlayAction {
    match command {
        Some(CommandId::Login) => OverlayAction::OpenLogin,
        Some(CommandId::Sessions) => OverlayAction::OpenSessions,
        Some(CommandId::Codebase) => OverlayAction::ShowCodebase,
        Some(CommandId::Plan) => OverlayAction::TogglePlanMode,
        Some(CommandId::Help) => OverlayAction::ShowHelp,
        None => OverlayAction::None,
    }
}

fn handle_codebase_key(codebase: &mut CodebaseOverlay, key_event: KeyEvent) -> OverlayAction {
    match key_event.code {
        KeyCode::Esc => OverlayAction::OpenCommands,
        KeyCode::Up | KeyCode::BackTab => {
            codebase.select_previous();
            OverlayAction::None
        }
        KeyCode::Down | KeyCode::Tab => {
            codebase.select_next();
            OverlayAction::None
        }
        KeyCode::Enter | KeyCode::Char(' ') => match codebase.selected_item() {
            CodebaseOverlayItem::Enabled => OverlayAction::ToggleCodebaseMode,
            CodebaseOverlayItem::AutoIndex => OverlayAction::ToggleCodebaseAutoIndex,
        },
        _ => OverlayAction::None,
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
        LoginStage::ConnectionMenu => match key_event.code {
            KeyCode::Esc => OverlayAction::OpenCommands,
            KeyCode::Up | KeyCode::BackTab => {
                login.select_previous_connection_option();
                OverlayAction::None
            }
            KeyCode::Down | KeyCode::Tab => {
                login.select_next_connection_option();
                OverlayAction::None
            }
            KeyCode::Enter => match login.selected_connection_option() {
                LoginConnectionOption::Subscription => {
                    login.show_subscription_placeholder();
                    OverlayAction::None
                }
                LoginConnectionOption::ApiKey => {
                    login.open_provider_list();
                    OverlayAction::None
                }
                LoginConnectionOption::Custom => {
                    login.open_custom_connection();
                    OverlayAction::None
                }
            },
            _ => OverlayAction::None,
        },
        LoginStage::ProviderList => match key_event.code {
            KeyCode::Esc => {
                login.return_to_connection_menu();
                OverlayAction::None
            }
            KeyCode::Up | KeyCode::BackTab => {
                login.select_previous_provider();
                OverlayAction::None
            }
            KeyCode::Down | KeyCode::Tab => {
                login.select_next_provider();
                OverlayAction::None
            }
            KeyCode::Enter => {
                let Some(entry) = login.selected_provider_entry() else {
                    return OverlayAction::None;
                };
                if entry.requires_key() && !login.provider_configured(entry) {
                    login.open_provider_api_key();
                    OverlayAction::None
                } else {
                    OverlayAction::FetchProviderModels(entry.id.to_string())
                }
            }
            _ => OverlayAction::None,
        },
        LoginStage::ProviderApiKey => match key_event.code {
            KeyCode::Esc => {
                login.open_provider_list();
                OverlayAction::None
            }
            KeyCode::Enter => OverlayAction::SubmitLogin,
            _ => {
                login.api_key.handle_key(key_event);
                OverlayAction::None
            }
        },
        LoginStage::CustomCredentials => match key_event.code {
            KeyCode::Esc => {
                login.return_to_connection_menu();
                OverlayAction::None
            }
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
                login.return_from_model_picker();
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
