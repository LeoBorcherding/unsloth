use crate::commands::{CommandId, CommandPalette};
use crate::session::{SessionListItem, load_sessions};
use crate::state::{
    CodebaseOverlay, CodebaseOverlayItem, InputMode, LoginConnectionOption, LoginOverlay,
    LoginStage, ModelOverlay, ModelOverlayItem, Overlay, SessionsOverlay,
    prompt::{TextEdit, normalize_paste_newlines},
};
use crate::ui::plan_tab_at;
use crossterm::event::{KeyEvent, MouseEvent, MouseEventKind};

use super::events::AppEvent;
use super::ui_action::{UiAction, UiSurface};
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        let surface = self.input_surface();
        let action = UiAction::from_key(surface, key_event);

        if self.handle_global_action(action) {
            return Ok(());
        }

        if self.handle_surface_action(surface, action).await? {
            return Ok(());
        }

        self.handle_prompt_action(action).await;
        Ok(())
    }

    fn input_surface(&self) -> UiSurface {
        if self.state.view.overlay.is_open() {
            return UiSurface::Overlay;
        }
        if !self.state.view.is_streaming && self.state.plan.review_is_pending() {
            return UiSurface::PlanReview;
        }
        if self.state.plan.is_view_open() {
            return UiSurface::PlanView {
                allow_actions: !self.state.view.is_streaming,
            };
        }
        if self.state.transcript.transcript_expansion_is_open() {
            return UiSurface::TranscriptExpansion;
        }
        UiSurface::Prompt
    }

    fn handle_global_action(&mut self, action: UiAction) -> bool {
        if action == UiAction::TogglePlanView {
            self.toggle_plan_view();
            return true;
        }
        false
    }

    #[expect(
        clippy::future_not_send,
        reason = "input dispatch may await overlay or plan effects while owning TUI state"
    )]
    async fn handle_surface_action(
        &mut self,
        surface: UiSurface,
        action: UiAction,
    ) -> color_eyre::Result<bool> {
        match surface {
            UiSurface::Overlay => {
                self.handle_overlay_key_events(action).await?;
                Ok(true)
            }
            UiSurface::PlanReview => self.handle_plan_review_action(action).await,
            UiSurface::PlanView { allow_actions } => {
                Ok(self.handle_plan_view_action(action, allow_actions))
            }
            UiSurface::TranscriptExpansion => Ok(self.handle_transcript_expansion_action(action)),
            UiSurface::Prompt => Ok(false),
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "prompt actions can run user bash while owning TUI state"
    )]
    async fn handle_prompt_action(&mut self, action: UiAction) {
        match action {
            UiAction::OpenCommandMenu
                if !self.state.view.is_streaming && self.state.input_is_empty() =>
            {
                self.disarm_quit();
                self.open_command_menu();
            }
            UiAction::EnterBashMode
                if !self.state.view.is_streaming
                    && self.state.input_is_empty()
                    && !self.state.is_bash_mode() =>
            {
                self.disarm_quit();
                self.state.enter_bash_mode();
                self.state.set_status("Bash Mode");
            }
            UiAction::Back | UiAction::Interrupt if self.state.view.is_streaming => {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            UiAction::Interrupt if self.state.input_is_empty() => {
                self.arm_quit();
            }
            UiAction::Interrupt | UiAction::ClearInput => {
                self.disarm_quit();
                self.state.clear_input();
            }
            UiAction::OpenLatestTranscript => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            UiAction::InsertNewline if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.insert_prompt_newline();
            }
            UiAction::Submit if !self.state.view.is_streaming => {
                self.submit_current_input().await;
            }
            UiAction::Previous
                if !self.state.view.is_streaming && self.state.can_browse_input_history() =>
            {
                self.disarm_quit();
                self.state.history_previous();
            }
            UiAction::Next
                if !self.state.view.is_streaming && self.state.is_browsing_input_history() =>
            {
                self.disarm_quit();
                self.state.history_next();
            }
            UiAction::Previous if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_up(1);
            }
            UiAction::Next if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_down(1);
            }
            UiAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
            }
            UiAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
            }
            UiAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            UiAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            UiAction::BackTab if !self.state.view.is_streaming => {
                self.handle_prompt_backtab();
            }
            UiAction::OpenCommandMenu if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(TextEdit::plain_char('/'));
            }
            UiAction::EnterBashMode if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(TextEdit::plain_char('!'));
            }
            UiAction::EditText(edit) if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(edit);
            }
            UiAction::Back if !self.state.view.is_streaming => {
                self.disarm_quit();
            }
            _ => {}
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "submitting input can run user bash while owning TUI state"
    )]
    async fn submit_current_input(&mut self) {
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

    fn handle_prompt_backtab(&mut self) {
        if !self.state.view.is_streaming {
            self.disarm_quit();
            if self.state.is_bash_mode() {
                self.set_input_mode(InputMode::Chat);
                self.state.clear_input();
            } else {
                self.toggle_plan_mode();
            }
        }
    }

    pub(super) fn handle_mouse_event(&mut self, mouse_event: MouseEvent) {
        if self.state.view.overlay.is_open() {
            return;
        }

        match mouse_event.kind {
            MouseEventKind::Down(_) if self.state.plan.is_view_open() => {
                if let Some(area) = self.state.view.messages_area
                    && let Some(tab) =
                        plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                {
                    self.state.plan.select_tab(tab);
                    self.state.view.dirty = true;
                }
            }
            MouseEventKind::ScrollUp if self.state.plan.is_view_open() => {
                self.state.plan_scroll_up(MOUSE_SCROLL_ROWS);
            }
            MouseEventKind::ScrollDown if self.state.plan.is_view_open() => {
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
            Overlay::Codebase(_) | Overlay::Model(_) => {}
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
    async fn handle_overlay_key_events(&mut self, action: UiAction) -> color_eyre::Result<()> {
        let action = match &mut self.state.view.overlay {
            Overlay::None => OverlayAction::None,
            Overlay::CommandMenu(commands) => handle_command_menu_key(commands, action),
            Overlay::Commands(commands) => handle_command_key(commands, action),
            Overlay::Codebase(codebase) => handle_codebase_key(codebase, action),
            Overlay::Login(login) => handle_login_key(login, action),
            Overlay::Model(model) => handle_model_key(model, action),
            Overlay::Sessions(sessions) => handle_sessions_key(sessions, action),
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
            OverlayAction::OpenModel => self.open_model_settings(),
            OverlayAction::ApplyModelSettings(settings) => {
                self.apply_model_settings(settings).await;
            }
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

    fn handle_transcript_expansion_action(&mut self, action: UiAction) -> bool {
        match action {
            UiAction::Interrupt if self.state.view.is_streaming => false,
            UiAction::Back => {
                self.disarm_quit();
                self.state.close_transcript_expansion();
                true
            }
            UiAction::ShowFullTranscript => {
                self.disarm_quit();
                self.state.show_full_session_transcript();
                self.state.scroll_to_bottom();
                true
            }
            UiAction::Previous => {
                self.disarm_quit();
                self.state.scroll_up(1);
                true
            }
            UiAction::Next => {
                self.disarm_quit();
                self.state.scroll_down(1);
                true
            }
            UiAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
                true
            }
            UiAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
                true
            }
            UiAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
                true
            }
            UiAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
                true
            }
            UiAction::BackTab => false,
            _ => true,
        }
    }

    fn toggle_plan_view(&mut self) {
        self.disarm_quit();
        self.reload_current_plan();
        if self.state.plan.has_document() || self.state.is_plan_mode() {
            self.state.plan.toggle_view();
            self.refresh_plan_status();
        } else {
            self.state.set_status("No plan yet");
        }
        self.state.view.dirty = true;
    }

    #[expect(
        clippy::future_not_send,
        reason = "plan action handling can rebuild session while owning TUI state"
    )]
    async fn handle_plan_review_action(&mut self, ui_action: UiAction) -> color_eyre::Result<bool> {
        if !self.state.plan.review_is_pending() {
            return Ok(false);
        }

        match ui_action {
            UiAction::Back => {
                self.state.plan.close_view();
                self.refresh_plan_status();
            }
            UiAction::Previous => {
                if let Some(action) = self.state.plan.review_action_mut() {
                    action.select_previous();
                }
            }
            UiAction::Next => {
                if let Some(action) = self.state.plan.review_action_mut() {
                    action.select_next();
                }
            }
            UiAction::Activate => {
                let Some(selected) = self.state.plan.selected_review_action() else {
                    return Ok(false);
                };
                self.handle_plan_action(selected).await?;
            }
            _ => return Ok(true),
        }
        self.state.view.dirty = true;
        Ok(true)
    }

    fn handle_plan_view_action(&mut self, action: UiAction, allow_actions: bool) -> bool {
        let review_is_pending = self.state.plan.review_is_pending();
        match action {
            UiAction::Back if allow_actions && !review_is_pending => {
                self.state.plan.close_view();
                self.refresh_plan_status();
            }
            UiAction::MoveRight => self.state.plan.select_next_tab(),
            UiAction::MoveLeft => self.state.plan.select_previous_tab(),
            UiAction::Previous if !review_is_pending || !allow_actions => {
                self.state.plan_scroll_up(1);
            }
            UiAction::Next if !review_is_pending || !allow_actions => {
                self.state.plan_scroll_down(1);
            }
            UiAction::PageUp => self.state.plan_scroll_up(10),
            UiAction::PageDown => self.state.plan_scroll_down(10),
            UiAction::Home => self.state.plan_scroll_to_top(),
            UiAction::End => self.state.plan_scroll_to_bottom(),
            UiAction::OpenPlanPath if allow_actions => self.show_plan_path(),
            UiAction::SavePlan if allow_actions => self.save_current_plan(),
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
    OpenModel,
    ApplyModelSettings(crate::session::ModelSettings),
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

fn handle_command_key(commands: &mut CommandPalette, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::Close,
        UiAction::Previous | UiAction::BackTab => {
            commands.select_previous();
            OverlayAction::None
        }
        UiAction::Next => {
            commands.select_next();
            OverlayAction::None
        }
        UiAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
        UiAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_command_menu_key(commands: &mut CommandPalette, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::Close,
        UiAction::EditText(edit) if edit.is_backspace() && commands.is_bare_slash() => {
            OverlayAction::Close
        }
        UiAction::Previous | UiAction::BackTab => {
            commands.select_previous();
            OverlayAction::None
        }
        UiAction::Next => {
            commands.select_next();
            OverlayAction::None
        }
        UiAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
        UiAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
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
        Some(CommandId::Model) => OverlayAction::OpenModel,
        Some(CommandId::Sessions) => OverlayAction::OpenSessions,
        Some(CommandId::Codebase) => OverlayAction::ShowCodebase,
        Some(CommandId::Plan) => OverlayAction::TogglePlanMode,
        Some(CommandId::Help) => OverlayAction::ShowHelp,
        None => OverlayAction::None,
    }
}

fn handle_codebase_key(codebase: &mut CodebaseOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::OpenCommands,
        UiAction::Previous | UiAction::BackTab => {
            codebase.select_previous();
            OverlayAction::None
        }
        UiAction::Next => {
            codebase.select_next();
            OverlayAction::None
        }
        UiAction::Activate => match codebase.selected_item() {
            CodebaseOverlayItem::Enabled => OverlayAction::ToggleCodebaseMode,
            CodebaseOverlayItem::AutoIndex => OverlayAction::ToggleCodebaseAutoIndex,
        },
        UiAction::EditText(edit) if edit.is_plain_char(' ') => match codebase.selected_item() {
            CodebaseOverlayItem::Enabled => OverlayAction::ToggleCodebaseMode,
            CodebaseOverlayItem::AutoIndex => OverlayAction::ToggleCodebaseAutoIndex,
        },
        _ => OverlayAction::None,
    }
}

fn handle_model_key(model: &mut ModelOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::OpenCommands,
        UiAction::MoveLeft => {
            match model.selected_item() {
                ModelOverlayItem::ContextWindow => model.decrease_context_window(),
            }
            OverlayAction::None
        }
        UiAction::MoveRight => {
            match model.selected_item() {
                ModelOverlayItem::ContextWindow => model.increase_context_window(),
            }
            OverlayAction::None
        }
        UiAction::Activate => OverlayAction::ApplyModelSettings(model.settings.clone()),
        _ => OverlayAction::None,
    }
}

fn handle_sessions_key(sessions: &mut SessionsOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::OpenCommands,
        UiAction::Previous | UiAction::BackTab => {
            sessions.select_previous();
            OverlayAction::None
        }
        UiAction::Next => {
            sessions.select_next();
            OverlayAction::None
        }
        UiAction::Activate => sessions
            .selected_session()
            .map_or(OverlayAction::None, OverlayAction::ResumeSession),
        UiAction::EditText(edit) => {
            sessions.filter.apply_edit(edit);
            sessions.clamp_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_login_key(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match login.stage {
        LoginStage::ConnectionMenu => handle_login_connection_menu(login, action),
        LoginStage::ProviderList => handle_login_provider_list(login, action),
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => handle_login_validating(action),
        LoginStage::ModelPicker => handle_login_model_picker(login, action),
    }
}

fn handle_login_connection_menu(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::OpenCommands,
        UiAction::Previous | UiAction::BackTab => {
            login.select_previous_connection_option();
            OverlayAction::None
        }
        UiAction::Next => {
            login.select_next_connection_option();
            OverlayAction::None
        }
        UiAction::Activate => match login.selected_connection_option() {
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
    }
}

fn handle_login_provider_list(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => {
            login.return_to_connection_menu();
            OverlayAction::None
        }
        UiAction::Previous | UiAction::BackTab => {
            login.select_previous_provider();
            OverlayAction::None
        }
        UiAction::Next => {
            login.select_next_provider();
            OverlayAction::None
        }
        UiAction::Activate => {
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
    }
}

fn handle_login_api_key(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => {
            login.open_provider_list();
            OverlayAction::None
        }
        UiAction::Activate => OverlayAction::SubmitLogin,
        UiAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_login_custom_credentials(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => {
            login.return_to_connection_menu();
            OverlayAction::None
        }
        UiAction::Next | UiAction::BackTab => {
            login.next_field();
            OverlayAction::None
        }
        UiAction::Activate => OverlayAction::SubmitLogin,
        UiAction::EditText(edit) => {
            login.active_editor_mut().apply_edit(edit);
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

const fn handle_login_validating(action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => OverlayAction::Close,
        _ => OverlayAction::None,
    }
}

fn handle_login_model_picker(login: &mut LoginOverlay, action: UiAction) -> OverlayAction {
    match action {
        UiAction::Back => {
            login.return_from_model_picker();
            OverlayAction::None
        }
        UiAction::Previous => {
            login.select_previous_model();
            OverlayAction::None
        }
        UiAction::Next => {
            login.select_next_model();
            OverlayAction::None
        }
        UiAction::Activate => login
            .selected_model()
            .map_or(OverlayAction::None, OverlayAction::ConnectModel),
        UiAction::EditText(edit) => {
            login.model_filter.apply_edit(edit);
            login.clamp_model_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}
