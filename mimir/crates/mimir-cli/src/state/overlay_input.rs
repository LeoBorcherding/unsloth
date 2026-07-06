use crate::commands::{CommandId, CommandPalette, slash_command_tail};
use crate::session::{ModelSettings, SessionListItem};
use crate::state::{
    LoginOverlay, LoginStage, ModelChoice, ModelOverlay, ModelOverlayAction, ModelOverlayMode,
    OAuthLoginMethod, Overlay, SessionsOverlay, SettingsChange, SettingsOverlay, TextEdit,
    TreeActionTarget, TreeOverlay,
};
use cersei_tools::web_search::WebSearchProvider;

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
    OpenSettings,
    OpenTree,
    OpenModel,
    OpenProviderConnector,
    ConnectModelChoice(ModelChoice),
    ToggleModelVisibility(ModelChoice),
    SubmitInitPrompt(String),
    SubmitModePrompt(String),

    SubmitRawPrompt(String),
    TogglePlanMode,
    SetModelSettings(ModelSettings),
    SetWebSearchProvider(WebSearchProvider),

    SetTheme(String),
    CompactContext(Option<String>),
    NewSession,
    Quit,
    BeginTreeAction(TreeActionTarget),

    StartChatGptBrowserOAuth,
    SubmitChatGptBrowserOAuth {
        input: String,
        verifier: String,
        expected_state: Option<String>,
    },
    ShowHelp,
    SubmitLogin,

    CancelChatGptOAuth,

    BeginChatGptDeviceOAuth,
    ConnectModel(String),
    ResumeSession(SessionListItem),
}

impl Overlay {
    pub(crate) fn handle_input(&mut self, action: OverlayInputAction) -> OverlayEffect {
        match self {
            Self::None => OverlayEffect::None,
            Self::CommandMenu(commands) => handle_command_menu_key(commands, action),
            Self::Commands(commands) => handle_command_key(commands, action),
            Self::Login(login) => handle_login_key(login, action),
            Self::Model(model) => handle_model_key(model, action),
            Self::Settings(settings) => handle_settings_key(settings, action),
            Self::Sessions(sessions) => handle_sessions_key(sessions, action),
            Self::Tree(tree) => handle_tree_key(tree, action),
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
        OverlayInputAction::Activate => prompt_effect_from_filter(commands).unwrap_or_else(|| {
            dispatch_command(commands.selected_command().map(|command| command.id))
        }),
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
        OverlayInputAction::Activate => prompt_effect_from_filter(commands).unwrap_or_else(|| {
            dispatch_command(commands.selected_command().map(|command| command.id))
        }),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}

fn prompt_effect_from_filter(commands: &CommandPalette) -> Option<OverlayEffect> {
    let text = commands.filter.text();
    if let Some(prompt) = slash_command_tail(&text, "/plan").filter(|prompt| !prompt.is_empty()) {
        return Some(OverlayEffect::SubmitModePrompt(prompt.to_string()));
    }
    if let Some(instructions) = slash_command_tail(&text, "/compact") {
        return Some(OverlayEffect::CompactContext(non_empty_tail(instructions)));
    }
    if slash_command_tail(&text, "/memory").is_some() {
        return Some(OverlayEffect::SubmitRawPrompt(text));
    }
    slash_command_tail(&text, "/init")
        .map(|focus| OverlayEffect::SubmitInitPrompt(focus.to_string()))
}

fn non_empty_tail(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn dispatch_command(command: Option<CommandId>) -> OverlayEffect {
    match command {
        Some(CommandId::Model) => OverlayEffect::OpenModel,
        Some(CommandId::Settings) => OverlayEffect::OpenSettings,
        Some(CommandId::Sessions) => OverlayEffect::OpenSessions,
        Some(CommandId::New) => OverlayEffect::NewSession,
        Some(CommandId::Tree) => OverlayEffect::OpenTree,
        Some(CommandId::Init) => OverlayEffect::SubmitInitPrompt(String::new()),
        Some(CommandId::Plan) => OverlayEffect::TogglePlanMode,
        Some(CommandId::Compact) => OverlayEffect::CompactContext(None),

        Some(CommandId::Memory) => OverlayEffect::SubmitRawPrompt("/memory".to_string()),
        Some(CommandId::Quit) => OverlayEffect::Quit,
        Some(CommandId::Help) => OverlayEffect::ShowHelp,
        None => OverlayEffect::None,
    }
}

fn handle_tree_key(tree: &mut TreeOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            tree.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            tree.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => tree
            .action_target()
            .map_or(OverlayEffect::None, OverlayEffect::BeginTreeAction),
        OverlayInputAction::EditText(_) => OverlayEffect::None,
        OverlayInputAction::MoveLeft => {
            tree.fold_selected();
            OverlayEffect::None
        }
        OverlayInputAction::MoveRight => {
            tree.unfold_selected();
            OverlayEffect::None
        }
    }
}

fn handle_settings_key(
    settings: &mut SettingsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::OpenCommands,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            settings.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            settings.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft => {
            let change = settings.decrease_selected();
            settings_effect(settings, change)
        }
        OverlayInputAction::MoveRight | OverlayInputAction::Activate => {
            let change = settings.increase_selected();
            settings_effect(settings, change)
        }
        OverlayInputAction::EditText(_) => OverlayEffect::None,
    }
}

fn settings_effect(settings: &SettingsOverlay, change: Option<SettingsChange>) -> OverlayEffect {
    match change {
        Some(SettingsChange::Model) => OverlayEffect::SetModelSettings(settings.model.clone()),
        Some(SettingsChange::WebSearchProvider) => {
            OverlayEffect::SetWebSearchProvider(settings.web_search_provider)
        }
        Some(SettingsChange::Theme) => OverlayEffect::SetTheme(settings.theme_name.clone()),
        None => OverlayEffect::None,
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

        LoginStage::OAuthMethod => handle_login_oauth_method(login, action),
        LoginStage::OAuthBrowserCode => handle_login_oauth_browser_code(login, action),
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => handle_login_validating(action),

        LoginStage::OAuthDeviceCode => handle_login_validating(action),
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
                if entry.requires_auth() && !login.provider_configured(entry) {
                    if login.provider_uses_chatgpt_oauth(entry) {
                        login.open_oauth_method_picker();
                        OverlayEffect::None
                    } else {
                        login.open_provider_api_key();
                        OverlayEffect::None
                    }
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
fn handle_login_oauth_method(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.open_provider_list();
            OverlayEffect::None
        }
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            login.select_previous_oauth_method();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            login.select_next_oauth_method();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match login.oauth_method {
            OAuthLoginMethod::DeviceCode => OverlayEffect::BeginChatGptDeviceOAuth,
            OAuthLoginMethod::BrowserCode => OverlayEffect::StartChatGptBrowserOAuth,
        },
        _ => OverlayEffect::None,
    }
}

fn handle_login_oauth_browser_code(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            login.open_oauth_method_picker();
            OverlayEffect::CancelChatGptOAuth
        }
        OverlayInputAction::Activate => match login.entered_oauth_authorization_input() {
            Ok(input) => match (
                login.oauth_authorization_verifier.clone(),
                login.oauth_authorization_state.clone(),
            ) {
                (Some(verifier), expected_state) => OverlayEffect::SubmitChatGptBrowserOAuth {
                    input,
                    verifier,
                    expected_state,
                },
                (None, _) => {
                    login.error = Some("Start browser login before pasting a code".to_string());
                    OverlayEffect::None
                }
            },
            Err(error) => {
                login.error = Some(error);
                OverlayEffect::None
            }
        },
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayEffect::None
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
    use cersei_memory::{SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeSnapshot};
    use cersei_types::Message;

    use super::*;

    fn tree_from(transcript: &SessionTranscript, target: &SessionLeafTarget) -> TreeOverlay {
        let snapshot = SessionTreeSnapshot::from_transcript(
            "test-session".to_string(),
            0,
            transcript,
            target.clone(),
        )
        .expect("test transcript should produce tree snapshot");
        TreeOverlay::from_snapshot(&snapshot)
    }

    #[test]
    fn command_menu_submits_plan_prompt_from_inline_filter() {
        let mut commands = CommandPalette::inline();
        commands.filter.insert_str("plan refactor input");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(
            effect,
            OverlayEffect::SubmitModePrompt("refactor input".to_string())
        );
    }

    #[test]
    fn command_menu_submits_init_prompt_from_inline_filter() {
        let mut commands = CommandPalette::inline();
        commands.filter.insert_str("init api docs");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(
            effect,
            OverlayEffect::SubmitInitPrompt("api docs".to_string())
        );
    }

    #[test]
    fn command_menu_submits_compact_instructions_from_inline_filter() {
        let mut commands = CommandPalette::inline();
        commands.filter.insert_str("compact preserve tool outputs");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(
            effect,
            OverlayEffect::CompactContext(Some("preserve tool outputs".to_string()))
        );
    }

    #[test]
    fn command_palette_dispatches_selected_command_as_effect() {
        let mut overlay = Overlay::Commands(Box::new(CommandPalette::dialog()));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::OpenModel);
    }

    #[test]
    fn command_palette_dispatches_compact_command_as_effect() {
        let mut commands = CommandPalette::dialog();
        commands.filter.insert_str("compact");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::CompactContext(None));
    }

    #[test]
    fn command_palette_dispatches_quit_command_as_effect() {
        let mut commands = CommandPalette::dialog();
        commands.filter.insert_str("quit");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::Quit);
    }

    #[test]
    fn settings_adjusts_thinking_effort_with_arrows() {
        let mut overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            ModelSettings {
                thinking_effort: crate::session::ThinkingEffort::High,
                ..ModelSettings::default()
            },
            WebSearchProvider::Auto,
            "silkcircuit-neon",
            vec!["silkcircuit-neon".to_string(), "github-light".to_string()],
        )));

        let effect = overlay.handle_input(OverlayInputAction::MoveRight);
        assert_eq!(
            effect,
            OverlayEffect::SetModelSettings(ModelSettings {
                thinking_effort: crate::session::ThinkingEffort::Max,
                ..ModelSettings::default()
            })
        );

        let effect = overlay.handle_input(OverlayInputAction::MoveLeft);
        assert_eq!(
            effect,
            OverlayEffect::SetModelSettings(ModelSettings {
                thinking_effort: crate::session::ThinkingEffort::High,
                ..ModelSettings::default()
            })
        );
    }

    #[test]
    fn settings_adjusts_context_window_on_selected_row() {
        let mut overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            ModelSettings::default(),
            WebSearchProvider::Auto,
            "silkcircuit-neon",
            vec!["silkcircuit-neon".to_string(), "github-light".to_string()],
        )));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Next),
            OverlayEffect::None
        );
        let effect = overlay.handle_input(OverlayInputAction::MoveRight);
        assert_eq!(
            effect,
            OverlayEffect::SetModelSettings(ModelSettings {
                context_window_tokens: Some(1_000),
                context_window_tokens_manual: true,
                ..ModelSettings::default()
            })
        );
    }

    #[test]
    fn settings_adjusts_web_search_provider_on_runtime_row() {
        let mut overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            ModelSettings::default(),
            WebSearchProvider::Auto,
            "silkcircuit-neon",
            vec!["silkcircuit-neon".to_string(), "github-light".to_string()],
        )));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Next),
            OverlayEffect::None
        );
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Next),
            OverlayEffect::None
        );
        assert_eq!(
            overlay.handle_input(OverlayInputAction::MoveRight),
            OverlayEffect::SetWebSearchProvider(WebSearchProvider::Perplexity)
        );
        assert_eq!(
            overlay.handle_input(OverlayInputAction::MoveLeft),
            OverlayEffect::SetWebSearchProvider(WebSearchProvider::Auto)
        );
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
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(vec![session.clone()])));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(effect, OverlayEffect::ResumeSession(session));
    }

    #[test]
    fn tree_activation_begins_inline_action_target() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![SessionEntry::new_message(
                "entry".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root prompt"),
            )],
            path: None,
        };
        let mut overlay = Overlay::Tree(Box::new(tree_from(
            &transcript,
            &SessionLeafTarget::Entry("entry".to_string()),
        )));

        let effect = overlay.handle_input(OverlayInputAction::Activate);

        assert_eq!(
            effect,
            OverlayEffect::BeginTreeAction(TreeActionTarget {
                selected_entry_id: "entry".to_string()
            })
        );
    }
}
