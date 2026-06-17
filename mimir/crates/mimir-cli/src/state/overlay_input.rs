use crate::commands::{CommandId, CommandPalette};
use crate::session::SessionListItem;
use crate::state::prompt::TextEdit;
use crate::state::{
    CodebaseOverlay, CodebaseOverlayItem, LoginOverlay, LoginStage, ModelChoice, ModelOverlay,
    ModelOverlayAction, ModelOverlayMode, Overlay, SessionsOverlay,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OverlayInputAction {
    Activate,
    Back,
    BackTab,
    EditText(TextEdit),
    MoveLeft,
    MoveRight,
    Next,
    Previous,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum OverlayEffect {
    None,
    Close,
    OpenCommands,
    OpenSessions,
    ShowCodebase,
    OpenModel,
    OpenProviderConnector,
    ConnectModelChoice(ModelChoice),
    ToggleModelVisibility(ModelChoice),
    ToggleCodebaseMode,
    ToggleCodebaseAutoIndex,
    SubmitPlanPrompt(String),
    TogglePlanMode,
    ShowHelp,
    SubmitLogin,
    ConnectModel(String),
    ResumeSession(SessionListItem),
}

impl Overlay {
    pub(crate) fn handle_input(&mut self, action: OverlayInputAction) -> OverlayEffect {
        match self {
            Self::None => OverlayEffect::None,
            Self::CommandMenu(commands) => handle_command_menu_key(commands, action),
            Self::Commands(commands) => handle_command_key(commands, action),
            Self::Codebase(codebase) => handle_codebase_key(codebase, action),
            Self::Login(login) => handle_login_key(login, action),
            Self::Model(model) => handle_model_key(model, action),
            Self::Sessions(sessions) => handle_sessions_key(sessions, action),
        }
    }
}

fn handle_command_key(commands: &mut CommandPalette, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            commands.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayEffect::SubmitPlanPrompt,
        ),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

fn handle_command_menu_key(
    commands: &mut CommandPalette,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::EditText(edit) if edit.is_backspace() && commands.is_bare_slash() => {
            OverlayEffect::Close
        }
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            commands.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => plan_prompt_from_filter(commands).map_or_else(
            || dispatch_command(commands.selected_command().map(|command| command.id)),
            OverlayEffect::SubmitPlanPrompt,
        ),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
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

const fn dispatch_command(command: Option<CommandId>) -> OverlayEffect {
    match command {
        Some(CommandId::Model) => OverlayEffect::OpenModel,
        Some(CommandId::Sessions) => OverlayEffect::OpenSessions,
        Some(CommandId::Codebase) => OverlayEffect::ShowCodebase,
        Some(CommandId::Plan) => OverlayEffect::TogglePlanMode,
        Some(CommandId::Help) => OverlayEffect::ShowHelp,
        None => OverlayEffect::None,
    }
}

fn handle_codebase_key(
    codebase: &mut CodebaseOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            codebase.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            codebase.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => codebase_overlay_effect(codebase.selected_item()),
        OverlayInputAction::EditText(edit) if edit.is_plain_char(' ') => {
            codebase_overlay_effect(codebase.selected_item())
        }
        _ => OverlayEffect::None,
    }
}

const fn codebase_overlay_effect(item: CodebaseOverlayItem) -> OverlayEffect {
    match item {
        CodebaseOverlayItem::Enabled => OverlayEffect::ToggleCodebaseMode,
        CodebaseOverlayItem::AutoIndex => OverlayEffect::ToggleCodebaseAutoIndex,
    }
}

fn handle_model_key(model: &mut ModelOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back if model.mode == ModelOverlayMode::Manage => {
            model.show_selector();
            OverlayEffect::None
        }
        OverlayInputAction::Back => OverlayEffect::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            model.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            model.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match model.selected_action() {
            ModelOverlayAction::ConnectProvider => OverlayEffect::OpenProviderConnector,
            ModelOverlayAction::SelectModel(choice) => OverlayEffect::ConnectModelChoice(choice),
            ModelOverlayAction::ManageModels => {
                model.show_manage();
                OverlayEffect::None
            }
            ModelOverlayAction::ToggleModel(choice) => OverlayEffect::ToggleModelVisibility(choice),
            ModelOverlayAction::None => OverlayEffect::None,
        },
        OverlayInputAction::EditText(edit) => {
            model.apply_filter_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => OverlayEffect::None,
    }
}

fn handle_sessions_key(
    sessions: &mut SessionsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            sessions.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            sessions.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => sessions
            .selected_session()
            .map_or(OverlayEffect::None, OverlayEffect::ResumeSession),
        OverlayInputAction::EditText(edit) => {
            sessions.filter.apply_edit(edit);
            sessions.clamp_selection();
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

fn handle_login_key(login: &mut LoginOverlay, action: OverlayInputAction) -> OverlayEffect {
    match login.stage {
        LoginStage::ProviderList => handle_login_provider_list(login, action),
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => handle_login_validating(action),
        LoginStage::ModelPicker => handle_login_model_picker(login, action),
    }
}

fn handle_login_provider_list(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::OpenModel,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            login.select_previous_provider();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            login.select_next_provider();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => {
            if login.selected_provider_is_custom() {
                login.open_custom_connection();
                OverlayEffect::None
            } else if let Some(entry) = login.selected_provider_entry() {
                if entry.requires_key() && !login.provider_configured(entry) {
                    login.open_provider_api_key();
                    OverlayEffect::None
                } else {
                    OverlayEffect::SubmitLogin
                }
            } else {
                OverlayEffect::None
            }
        }
        _ => OverlayEffect::None,
    }
}

fn handle_login_api_key(login: &mut LoginOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.open_provider_list();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::SubmitLogin,
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

fn handle_login_custom_credentials(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.open_provider_list();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::BackTab => {
            login.next_field();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::SubmitLogin,
        OverlayInputAction::EditText(edit) => {
            login.active_editor_mut().apply_edit(edit);
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

const fn handle_login_validating(action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        _ => OverlayEffect::None,
    }
}

fn handle_login_model_picker(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.return_from_model_picker();
            OverlayEffect::None
        }
        OverlayInputAction::Previous => {
            login.select_previous_model();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            login.select_next_model();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => login
            .selected_model()
            .map_or(OverlayEffect::None, OverlayEffect::ConnectModel),
        OverlayInputAction::EditText(edit) => {
            login.model_filter.apply_edit(edit);
            login.clamp_model_selection();
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}
#[cfg(test)]
mod tests {
    use crate::codebase::{CodebaseSettings, CodebaseStatus};
    use crate::state::PromptEditor;

    use super::*;

    #[test]
    fn command_menu_submits_plan_prompt_from_inline_filter() {
        let mut commands = CommandPalette::inline();
        commands.filter.insert_str("plan refactor input");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(
            effect,
            OverlayEffect::SubmitPlanPrompt("refactor input".to_string())
        );
    }

    #[test]
    fn command_palette_dispatches_selected_command_as_effect() {
        let mut overlay = Overlay::Commands(Box::new(CommandPalette::dialog()));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::OpenModel);
    }

    #[test]
    fn codebase_space_toggles_selected_item() {
        let codebase =
            CodebaseOverlay::new(CodebaseSettings::default(), CodebaseStatus::disabled());
        let mut overlay = Overlay::Codebase(Box::new(codebase));

        let effect = overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(' ')));

        assert_eq!(effect, OverlayEffect::ToggleCodebaseMode);
    }

    #[test]
    fn sessions_activation_returns_selected_session_effect() {
        let now = chrono::Utc::now();
        let session = SessionListItem {
            id: "session-a".to_string(),
            path: None,
            cwd: None,
            created_at: now,
            updated_at: now,
            title: "First".to_string(),
            message_count: 1,
            model: None,
        };
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay {
            filter: PromptEditor::new(),
            sessions: vec![session.clone()],
            selected: 0,
            error: None,
        }));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::ResumeSession(session));
    }
}
