use crate::commands::{CommandId, CommandPalette};
use crate::session::{SessionListItem, load_sessions};
use crate::state::{
    CodebaseOverlay, CodebaseOverlayItem, LoginConnectionOption, LoginOverlay, LoginStage,
    ModelOverlay, ModelOverlayItem, Overlay, SessionsOverlay,
};

use super::super::App;
use super::super::ui_action::OverlayInputAction;

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "overlay handling may await session loading while owning TUI state"
    )]
    pub(super) async fn handle_overlay_key_events(
        &mut self,
        action: OverlayInputAction,
    ) -> color_eyre::Result<()> {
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

fn handle_command_key(commands: &mut CommandPalette, action: OverlayInputAction) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            commands.select_next();
            OverlayAction::None
        }
        OverlayInputAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_command_menu_key(
    commands: &mut CommandPalette,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::Close,
        OverlayInputAction::EditText(edit) if edit.is_backspace() && commands.is_bare_slash() => {
            OverlayAction::Close
        }
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            commands.select_next();
            OverlayAction::None
        }
        OverlayInputAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayAction::SubmitPlanPrompt,
        ),
        OverlayInputAction::EditText(edit) => {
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

fn handle_codebase_key(
    codebase: &mut CodebaseOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            codebase.select_previous();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            codebase.select_next();
            OverlayAction::None
        }
        OverlayInputAction::Activate => match codebase.selected_item() {
            CodebaseOverlayItem::Enabled => OverlayAction::ToggleCodebaseMode,
            CodebaseOverlayItem::AutoIndex => OverlayAction::ToggleCodebaseAutoIndex,
        },
        OverlayInputAction::EditText(edit) if edit.is_plain_char(' ') => {
            match codebase.selected_item() {
                CodebaseOverlayItem::Enabled => OverlayAction::ToggleCodebaseMode,
                CodebaseOverlayItem::AutoIndex => OverlayAction::ToggleCodebaseAutoIndex,
            }
        }
        _ => OverlayAction::None,
    }
}

fn handle_model_key(model: &mut ModelOverlay, action: OverlayInputAction) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::OpenCommands,
        OverlayInputAction::MoveLeft => {
            match model.selected_item() {
                ModelOverlayItem::ContextWindow => model.decrease_context_window(),
            }
            OverlayAction::None
        }
        OverlayInputAction::MoveRight => {
            match model.selected_item() {
                ModelOverlayItem::ContextWindow => model.increase_context_window(),
            }
            OverlayAction::None
        }
        OverlayInputAction::Activate => OverlayAction::ApplyModelSettings(model.settings.clone()),
        _ => OverlayAction::None,
    }
}

fn handle_sessions_key(
    sessions: &mut SessionsOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            sessions.select_previous();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            sessions.select_next();
            OverlayAction::None
        }
        OverlayInputAction::Activate => sessions
            .selected_session()
            .map_or(OverlayAction::None, OverlayAction::ResumeSession),
        OverlayInputAction::EditText(edit) => {
            sessions.filter.apply_edit(edit);
            sessions.clamp_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_login_key(login: &mut LoginOverlay, action: OverlayInputAction) -> OverlayAction {
    match login.stage {
        LoginStage::ConnectionMenu => handle_login_connection_menu(login, action),
        LoginStage::ProviderList => handle_login_provider_list(login, action),
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => handle_login_validating(action),
        LoginStage::ModelPicker => handle_login_model_picker(login, action),
    }
}

fn handle_login_connection_menu(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            login.select_previous_connection_option();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            login.select_next_connection_option();
            OverlayAction::None
        }
        OverlayInputAction::Activate => match login.selected_connection_option() {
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

fn handle_login_provider_list(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => {
            login.return_to_connection_menu();
            OverlayAction::None
        }
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            login.select_previous_provider();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            login.select_next_provider();
            OverlayAction::None
        }
        OverlayInputAction::Activate => {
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

fn handle_login_api_key(login: &mut LoginOverlay, action: OverlayInputAction) -> OverlayAction {
    match action {
        OverlayInputAction::Back => {
            login.open_provider_list();
            OverlayAction::None
        }
        OverlayInputAction::Activate => OverlayAction::SubmitLogin,
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

fn handle_login_custom_credentials(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => {
            login.return_to_connection_menu();
            OverlayAction::None
        }
        OverlayInputAction::Next | OverlayInputAction::BackTab => {
            login.next_field();
            OverlayAction::None
        }
        OverlayInputAction::Activate => OverlayAction::SubmitLogin,
        OverlayInputAction::EditText(edit) => {
            login.active_editor_mut().apply_edit(edit);
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}

const fn handle_login_validating(action: OverlayInputAction) -> OverlayAction {
    match action {
        OverlayInputAction::Back => OverlayAction::Close,
        _ => OverlayAction::None,
    }
}

fn handle_login_model_picker(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayAction {
    match action {
        OverlayInputAction::Back => {
            login.return_from_model_picker();
            OverlayAction::None
        }
        OverlayInputAction::Previous => {
            login.select_previous_model();
            OverlayAction::None
        }
        OverlayInputAction::Next => {
            login.select_next_model();
            OverlayAction::None
        }
        OverlayInputAction::Activate => login
            .selected_model()
            .map_or(OverlayAction::None, OverlayAction::ConnectModel),
        OverlayInputAction::EditText(edit) => {
            login.model_filter.apply_edit(edit);
            login.clamp_model_selection();
            OverlayAction::None
        }
        _ => OverlayAction::None,
    }
}
