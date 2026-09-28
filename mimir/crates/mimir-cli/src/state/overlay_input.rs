use crate::commands::{AcceptedCommand, CommandPalette};
use crate::session::SessionListItem;
use crate::state::overlay::TreeOverlayActionChoice;
use crate::state::{
    AgentsAction, AgentsOverlay, LoginOverlay, LoginStage, ModelChoice, ModelOverlay,
    ModelOverlayAction, ModelOverlayMode, OAuthLoginMethod, Overlay, SessionsOverlay,
    SettingsChange, SettingsOverlay, StatsOverlay, TextEdit, TextEditKey, TextEditModifiers,
    TreeMode, TreeNavigationSelection, TreeOverlay,
};
use mimir_tools::web_search::WebSearchProvider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OverlayInputAction {
    Activate,
    Back,
    BackTab,
    Tab,
    EditText(TextEdit),
    MoveLeft,
    MoveRight,

    PageDown,
    PageUp,
    Next,
    Previous,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum OverlayEffect {
    None,
    Close,
    Extensions(crate::state::overlay::ExtensionAction),
    Back,

    OpenModel,
    RefreshProviderModels,
    OpenProviderConnector,

    ConnectModelChoice(ModelChoice),
    ToggleModelVisibility(ModelChoice),

    ContinueInlineCommand {
        text: String,
        cursor: usize,
    },

    ExecuteCommand(AcceptedCommand),
    RejectCommand(String),
    SetWebSearchProvider(WebSearchProvider),

    SetTheme(String),
    SetSubagentSettings {
        settings: crate::config::SubagentSettings,
        changed: crate::state::SubagentSetting,
    },
    StopSubagent(String),
    SteerSubagent {
        run_id: String,
        attempt: u32,
        message: String,
    },
    RefreshSubagents,
    NavigateTree(TreeNavigationSelection),
    ForkTree(crate::state::TreeActionTarget),
    CancelTreeOperation,

    StartChatGptBrowserOAuth,
    SubmitChatGptBrowserOAuth {
        input: String,
        verifier: String,
        expected_state: Option<String>,
    },
    SubmitLogin,

    CancelChatGptOAuth,

    BeginChatGptDeviceOAuth,
    ConnectModel(String),
    ResumeSession(SessionListItem),
}

/// Converts plain horizontal arrows into a caret move within an overlay editor.
fn caret_edit(action: OverlayInputAction) -> Option<TextEdit> {
    let key = match action {
        OverlayInputAction::MoveLeft => TextEditKey::Left,
        OverlayInputAction::MoveRight => TextEditKey::Right,
        _ => return None,
    };
    Some(TextEdit::new(
        key,
        TextEditModifiers::new(false, false, false),
    ))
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

            Self::Stats(stats) => handle_stats_key(stats, action),
            Self::Extensions(extensions) => extensions.handle_input(action),
            Self::Tree(tree) => handle_tree_key(tree, action),
            Self::Agents(agents) => handle_agents_key(agents, action),
            Self::Warnings(warnings) => handle_warnings_key(warnings, action),
        }
    }
}

const WARNINGS_PAGE_ROWS: isize = 8;

fn handle_warnings_key(
    warnings: &mut crate::state::WarningsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => return OverlayEffect::Back,
        OverlayInputAction::MoveLeft => warnings.show_previous(),
        OverlayInputAction::MoveRight => warnings.show_next(),
        OverlayInputAction::Previous => warnings.scroll(-1),
        OverlayInputAction::Next => warnings.scroll(1),
        OverlayInputAction::PageUp => warnings.scroll(-WARNINGS_PAGE_ROWS),
        OverlayInputAction::PageDown => warnings.scroll(WARNINGS_PAGE_ROWS),
        _ => {}
    }
    OverlayEffect::None
}

fn handle_stats_key(stats: &mut StatsOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Tab | OverlayInputAction::MoveRight => {
            stats.select_next_tab();
            OverlayEffect::None
        }
        OverlayInputAction::BackTab | OverlayInputAction::MoveLeft => {
            stats.select_previous_tab();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            stats.scroll_models(1);
            OverlayEffect::None
        }
        OverlayInputAction::Previous => {
            stats.scroll_models(-1);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            stats.scroll_models(10);
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            stats.scroll_models(-10);
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => {
            match edit.plain_character() {
                Some('r' | 'R') => stats.select_next_period(),
                Some('1') => stats.select_period(crate::state::StatsPeriod::Overall),
                Some('2') => stats.select_period(crate::state::StatsPeriod::Session),
                Some('3') => stats.select_period(crate::state::StatsPeriod::Week),
                Some('4') => stats.select_period(crate::state::StatsPeriod::Month),
                _ => {}
            }
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::None,
    }
}

fn handle_command_key(commands: &mut CommandPalette, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            commands.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            commands.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => prompt_effect_from_filter(commands)
            .unwrap_or_else(|| dispatch_selected_command(commands)),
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
        OverlayInputAction::Tab => complete_selected_command(commands),
        OverlayInputAction::Activate => inline_command_handoff(commands)
            .or_else(|| prompt_effect_from_filter(commands))
            .unwrap_or_else(|| dispatch_selected_command(commands)),
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            inline_command_handoff(commands).unwrap_or(OverlayEffect::None)
        }
        _ => OverlayEffect::None,
    }
}

/// Tab completes the selected command into the composer, ready for arguments, unless the filter
/// already holds it.
fn complete_selected_command(commands: &CommandPalette) -> OverlayEffect {
    let Some(command) = commands.selected_command() else {
        return OverlayEffect::None;
    };
    let text = format!("{} ", command.display_name());
    if commands.filter.text().starts_with(&text) {
        return OverlayEffect::None;
    }
    OverlayEffect::ContinueInlineCommand {
        cursor: text.len(),
        text,
    }
}

fn inline_command_handoff(commands: &CommandPalette) -> Option<OverlayEffect> {
    commands
        .prompt_handoff()
        .map(|(text, cursor)| OverlayEffect::ContinueInlineCommand { text, cursor })
}

fn prompt_effect_from_filter(commands: &CommandPalette) -> Option<OverlayEffect> {
    commands.accept_filter().map(command_effect)
}

fn dispatch_selected_command(commands: &CommandPalette) -> OverlayEffect {
    commands
        .accept_selected()
        .map_or(OverlayEffect::None, command_effect)
}

fn command_effect(
    command: Result<AcceptedCommand, crate::commands::CommandRegistryError>,
) -> OverlayEffect {
    match command {
        Ok(command) => OverlayEffect::ExecuteCommand(command),
        Err(error) => OverlayEffect::RejectCommand(error.to_string()),
    }
}

fn handle_agents_key(agents: &mut AgentsOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => {
            if agents.back() {
                OverlayEffect::None
            } else {
                OverlayEffect::Back
            }
        }
        OverlayInputAction::Previous => {
            agents.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            agents.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::BackTab => {
            agents.previous_section();
            OverlayEffect::None
        }
        OverlayInputAction::Tab => {
            agents.next_section();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft => {
            if agents.is_steering() {
                agents.apply_message_edit(TextEdit::new(
                    TextEditKey::Left,
                    TextEditModifiers::new(false, false, false),
                ));
                OverlayEffect::None
            } else if agents.section == crate::state::AgentsSection::Settings {
                agents_effect(agents.decrease_selected_setting())
            } else {
                agents.previous_section();
                OverlayEffect::None
            }
        }
        OverlayInputAction::MoveRight => {
            if agents.is_steering() {
                agents.apply_message_edit(TextEdit::new(
                    TextEditKey::Right,
                    TextEditModifiers::new(false, false, false),
                ));
                OverlayEffect::None
            } else if agents.section == crate::state::AgentsSection::Settings {
                agents_effect(agents.increase_selected_setting())
            } else {
                agents.next_section();
                OverlayEffect::None
            }
        }
        OverlayInputAction::Activate => agents_effect(agents.activate()),
        OverlayInputAction::EditText(edit) => {
            agents.apply_message_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown | OverlayInputAction::PageUp => OverlayEffect::None,
    }
}

fn agents_effect(action: AgentsAction) -> OverlayEffect {
    match action {
        AgentsAction::None => OverlayEffect::None,
        AgentsAction::Stop(run_id) => OverlayEffect::StopSubagent(run_id),
        AgentsAction::Steer {
            run_id,
            attempt,
            message,
        } => OverlayEffect::SteerSubagent {
            run_id,
            attempt,
            message,
        },
        AgentsAction::Refresh => OverlayEffect::RefreshSubagents,
        AgentsAction::SetSettings { settings, changed } => {
            OverlayEffect::SetSubagentSettings { settings, changed }
        }
    }
}

fn handle_tree_key(tree: &mut TreeOverlay, action: OverlayInputAction) -> OverlayEffect {
    match tree.mode {
        TreeMode::Browse => handle_tree_browse_key(tree, action),
        TreeMode::Search => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => {
                tree.mode = TreeMode::Browse;
                OverlayEffect::None
            }
            OverlayInputAction::EditText(edit) => {
                tree.apply_search_edit(edit);
                OverlayEffect::None
            }
            OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
                if let Some(edit) = caret_edit(action) {
                    tree.search.apply_edit(edit);
                }
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        TreeMode::Actions => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Previous | OverlayInputAction::BackTab => {
                tree.select_previous_action();
                OverlayEffect::None
            }
            OverlayInputAction::Next | OverlayInputAction::Tab => {
                tree.select_next_action();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => activate_tree_action(tree),
            _ => OverlayEffect::None,
        },
        TreeMode::CustomSummary => match action {
            OverlayInputAction::Back => {
                tree.back();
                OverlayEffect::None
            }
            OverlayInputAction::Activate => commit_tree_navigation(tree),
            OverlayInputAction::EditText(edit) => {
                tree.apply_custom_summary_edit(edit);
                OverlayEffect::None
            }
            OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
                if let Some(edit) = caret_edit(action) {
                    tree.custom_summary.apply_edit(edit);
                }
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        TreeMode::Busy => match action {
            OverlayInputAction::Back => OverlayEffect::CancelTreeOperation,
            _ => OverlayEffect::None,
        },
    }
}

fn handle_tree_browse_key(tree: &mut TreeOverlay, action: OverlayInputAction) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Close,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            tree.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            tree.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            tree.page_up(10);
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            tree.page_down(10);
            OverlayEffect::None
        }
        OverlayInputAction::Activate => {
            tree.open_actions();
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => match edit.plain_character() {
            Some('/') => {
                tree.begin_search();
                OverlayEffect::None
            }
            Some('f' | 'F') => {
                tree.cycle_filter();
                OverlayEffect::None
            }
            _ => OverlayEffect::None,
        },
        OverlayInputAction::MoveLeft => {
            tree.fold_or_select_previous_branch();
            OverlayEffect::None
        }
        OverlayInputAction::MoveRight => {
            tree.unfold_or_select_next_branch();
            OverlayEffect::None
        }
    }
}

fn activate_tree_action(tree: &mut TreeOverlay) -> OverlayEffect {
    if tree.selected_action() == TreeOverlayActionChoice::CustomSummary {
        tree.begin_custom_summary();
        return OverlayEffect::None;
    }
    if tree.selected_action() == TreeOverlayActionChoice::ForkSession {
        return tree
            .action_target()
            .map_or(OverlayEffect::None, OverlayEffect::ForkTree);
    }
    commit_tree_navigation(tree)
}

fn commit_tree_navigation(tree: &TreeOverlay) -> OverlayEffect {
    tree.navigation_selection()
        .map_or(OverlayEffect::None, OverlayEffect::NavigateTree)
}

fn handle_settings_key(
    settings: &mut SettingsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            settings.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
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
        OverlayInputAction::EditText(_)
        | OverlayInputAction::PageDown
        | OverlayInputAction::PageUp => OverlayEffect::None,
    }
}

fn settings_effect(settings: &SettingsOverlay, change: Option<SettingsChange>) -> OverlayEffect {
    match change {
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
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            model.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            model.select_next();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match model.selected_action() {
            ModelOverlayAction::ConnectProvider => OverlayEffect::OpenProviderConnector,
            ModelOverlayAction::SelectModel(choice) => OverlayEffect::ConnectModelChoice(choice),
            ModelOverlayAction::RefreshProviderModels => OverlayEffect::RefreshProviderModels,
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
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                model.apply_filter_edit(edit);
            }
            OverlayEffect::None
        }
        OverlayInputAction::PageDown | OverlayInputAction::PageUp => OverlayEffect::None,
    }
}

fn handle_sessions_key(
    sessions: &mut SessionsOverlay,
    action: OverlayInputAction,
) -> OverlayEffect {
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous | OverlayInputAction::BackTab => {
            sessions.select_previous();
            OverlayEffect::None
        }
        OverlayInputAction::Next | OverlayInputAction::Tab => {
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
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                sessions.filter.apply_edit(edit);
            }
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
        LoginStage::Validating | LoginStage::OAuthDeviceCode => handle_login_validating(action),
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
        OverlayInputAction::Next | OverlayInputAction::Tab => {
            login.select_next_provider();
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => {
            login.provider_filter.apply_edit(edit);
            login.clamp_provider_selection();
            OverlayEffect::None
        }

        OverlayInputAction::Activate => {
            if login.selected_provider_is_custom() {
                login.open_custom_connection();
                OverlayEffect::None
            } else if let Some(entry) = login.selected_provider_entry() {
                if entry.requires_auth() && !login.provider_configured(entry) {
                    if LoginOverlay::provider_uses_chatgpt_oauth(entry) {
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
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.provider_filter.apply_edit(edit);
            }
            OverlayEffect::None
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
        OverlayInputAction::Next | OverlayInputAction::Tab => {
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
            Ok(input) => {
                if let (Some(verifier), expected_state) = (
                    login.oauth_authorization_verifier.clone(),
                    login.oauth_authorization_state.clone(),
                ) {
                    OverlayEffect::SubmitChatGptBrowserOAuth {
                        input,
                        verifier,
                        expected_state,
                    }
                } else {
                    login.error = Some("Start browser login before pasting a code".to_string());
                    OverlayEffect::None
                }
            }
            Err(error) => {
                login.error = Some(error);
                OverlayEffect::None
            }
        },
        OverlayInputAction::EditText(edit) => {
            login.api_key.apply_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.api_key.apply_edit(edit);
            }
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
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.api_key.apply_edit(edit);
            }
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
        OverlayInputAction::Next | OverlayInputAction::BackTab | OverlayInputAction::Tab => {
            login.next_field();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::SubmitLogin,
        OverlayInputAction::EditText(edit) => {
            login.active_editor_mut().apply_edit(edit);
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.active_editor_mut().apply_edit(edit);
            }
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
        OverlayInputAction::Next | OverlayInputAction::Tab => {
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
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                login.model_filter.apply_edit(edit);
            }
            OverlayEffect::None
        }
        _ => OverlayEffect::None,
    }
}
#[cfg(test)]
mod tests {
    use mimir_memory::{SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeSnapshot};
    use mimir_types::Message;

    use super::*;

    use crate::commands::{CommandOutcome, SessionCommand, TuiCommand, test_command_snapshot};

    fn inline_commands() -> CommandPalette {
        CommandPalette::inline(test_command_snapshot())
    }

    fn dialog_commands() -> CommandPalette {
        CommandPalette::dialog(test_command_snapshot())
    }

    async fn execute_command(effect: OverlayEffect) -> Result<CommandOutcome, String> {
        let OverlayEffect::ExecuteCommand(command) = effect else {
            panic!("expected accepted command, got {effect:?}");
        };
        command.dispatch().await
    }

    fn tree_from(transcript: &SessionTranscript, target: &SessionLeafTarget) -> TreeOverlay {
        let snapshot = SessionTreeSnapshot::from_transcript("test-session", transcript, target)
            .expect("test transcript should produce tree snapshot");
        TreeOverlay::from_snapshot(&snapshot)
    }

    #[test]
    fn stats_range_shortcut_resets_model_position_and_back_returns() {
        let mut stats = StatsOverlay {
            tab: crate::state::StatsTab::Models,
            model_index: 3,
            ..StatsOverlay::default()
        };
        let effect = handle_stats_key(
            &mut stats,
            OverlayInputAction::EditText(TextEdit::plain_char('2')),
        );
        assert_eq!(effect, OverlayEffect::None);
        assert_eq!(stats.period, crate::state::StatsPeriod::Session);
        assert_eq!(stats.model_index, 0);
        assert_eq!(
            handle_stats_key(&mut stats, OverlayInputAction::Back),
            OverlayEffect::Back
        );
    }

    #[test]
    fn custom_credentials_horizontal_keys_move_the_active_field_caret() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));
        if let Overlay::Login(login) = &mut overlay {
            login.open_custom_connection();
        }
        for character in "ollama".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }

        let effect_left = overlay.handle_input(OverlayInputAction::MoveLeft);
        overlay.handle_input(OverlayInputAction::MoveLeft);
        overlay.handle_input(OverlayInputAction::MoveRight);

        assert_eq!(effect_left, OverlayEffect::None);
        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.name.text(), "ollama");
        assert_eq!(login.name.cursor_byte_offset(), Some("ollam".len()));
        assert_eq!(login.active_field, crate::state::LoginField::Name);
    }

    #[test]
    fn provider_api_key_horizontal_keys_move_the_caret() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));
        if let Overlay::Login(login) = &mut overlay {
            login.open_provider_api_key();
        }
        for character in "sk-123".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.api_key.cursor_byte_offset(), Some("sk-12".len()));
    }

    #[test]
    fn oauth_browser_code_horizontal_keys_move_the_caret() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));
        if let Overlay::Login(login) = &mut overlay {
            login.stage = LoginStage::OAuthBrowserCode;
        }
        for character in "callback".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);
        overlay.handle_input(OverlayInputAction::MoveRight);
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.api_key.cursor_byte_offset(), Some("callbac".len()));
    }

    #[test]
    fn provider_list_horizontal_keys_move_the_filter_caret() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));
        for character in "open".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        let selected_before = {
            let Overlay::Login(login) = &overlay else {
                panic!("expected login overlay");
            };
            login.selected_provider
        };
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.provider_filter.text(), "open");
        assert_eq!(
            login.provider_filter.cursor_byte_offset(),
            Some("ope".len())
        );
        assert_eq!(login.selected_provider, selected_before);
    }

    #[test]
    fn model_picker_horizontal_keys_move_the_filter_caret() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));
        if let Overlay::Login(login) = &mut overlay {
            login.show_models(vec!["model-a".to_string(), "model-b".to_string()]);
        }
        for character in "model".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.model_filter.cursor_byte_offset(), Some("mode".len()));
        assert_eq!(login.selected_model, 0);
    }

    #[test]
    fn model_overlay_horizontal_keys_move_the_filter_caret() {
        let choice = ModelChoice::new(
            "provider-a".to_string(),
            "Provider A".to_string(),
            "model-a".to_string(),
        );
        let mut overlay = Overlay::Model(Box::new(ModelOverlay::new(
            vec![choice],
            std::collections::HashMap::new(),
            None,
            None,
        )));
        for character in "model".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        let selected_before = {
            let Overlay::Model(model) = &overlay else {
                panic!("expected model overlay");
            };
            model.selected
        };
        overlay.handle_input(OverlayInputAction::MoveLeft);
        overlay.handle_input(OverlayInputAction::MoveLeft);
        overlay.handle_input(OverlayInputAction::MoveRight);

        let Overlay::Model(model) = overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(model.filter.text(), "model");
        assert_eq!(model.filter.cursor_byte_offset(), Some("mode".len()));
        assert_eq!(model.selected, selected_before);
    }

    fn single_entry_transcript() -> SessionTranscript {
        SessionTranscript {
            header: None,
            entries: vec![SessionEntry::new_message(
                "entry".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root prompt"),
            )],
            path: None,
        }
    }

    #[test]
    fn sessions_filter_horizontal_keys_move_the_caret() {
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
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(vec![session])));
        for character in "first".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Sessions(sessions) = overlay else {
            panic!("expected sessions overlay");
        };
        assert_eq!(sessions.filter.text(), "first");
        assert_eq!(sessions.filter.cursor_byte_offset(), Some("firs".len()));
    }

    #[test]
    fn tree_search_horizontal_keys_move_the_caret() {
        let transcript = single_entry_transcript();
        let mut overlay = Overlay::Tree(Box::new(tree_from(
            &transcript,
            &SessionLeafTarget::Entry("entry".to_string()),
        )));
        overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char('/')));
        for character in "root".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Tree(tree) = overlay else {
            panic!("expected tree overlay");
        };
        assert_eq!(tree.mode, TreeMode::Search);
        assert_eq!(tree.search.cursor_byte_offset(), Some("roo".len()));
    }

    #[test]
    fn tree_custom_summary_horizontal_keys_move_the_caret() {
        let transcript = single_entry_transcript();
        let mut overlay = Overlay::Tree(Box::new(tree_from(
            &transcript,
            &SessionLeafTarget::Entry("entry".to_string()),
        )));
        {
            let Overlay::Tree(tree) = &mut overlay else {
                panic!("expected tree overlay");
            };
            tree.begin_custom_summary();
        }
        for character in "summary".chars() {
            overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                character,
            )));
        }
        overlay.handle_input(OverlayInputAction::MoveLeft);

        let Overlay::Tree(tree) = overlay else {
            panic!("expected tree overlay");
        };
        assert_eq!(tree.mode, TreeMode::CustomSummary);
        assert_eq!(
            tree.custom_summary.cursor_byte_offset(),
            Some("summar".len())
        );
    }

    #[test]
    fn provider_picker_routes_text_to_filter() {
        let mut overlay = Overlay::Login(Box::new(LoginOverlay::new(1)));

        let effect = overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char('z')));

        assert_eq!(effect, OverlayEffect::None);
        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.provider_filter.text(), "z");
    }

    #[test]
    fn command_menu_tab_completes_and_down_moves_selection() {
        let mut commands = inline_commands();
        commands.filter.insert_str("mo");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Tab),
            OverlayEffect::ContinueInlineCommand {
                text: "/model ".to_string(),
                cursor: "/model ".len(),
            }
        );

        let mut commands = inline_commands();
        commands.filter.insert_str("model ");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Tab),
            OverlayEffect::None
        );
        let Overlay::CommandMenu(commands) = &overlay else {
            panic!("expected inline command menu");
        };
        assert_eq!(commands.filter.text(), "/model ");

        let mut overlay = Overlay::CommandMenu(Box::new(inline_commands()));
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Next),
            OverlayEffect::None
        );
        let Overlay::CommandMenu(commands) = &overlay else {
            panic!("expected inline command menu");
        };
        assert_eq!(commands.selected, 1);
    }

    #[test]
    fn command_menu_hands_argument_commands_to_prompt_editor() {
        for (prefix, final_character, expected) in [
            ("ini", 't', "/init"),
            ("pla", 'n', "/plan"),
            ("goa", 'l', "/goal"),
        ] {
            let mut commands = inline_commands();
            commands.filter.insert_str(prefix);
            let mut overlay = Overlay::CommandMenu(Box::new(commands));

            let effect = overlay.handle_input(OverlayInputAction::EditText(TextEdit::plain_char(
                final_character,
            )));

            assert_eq!(
                effect,
                OverlayEffect::ContinueInlineCommand {
                    text: expected.to_string(),
                    cursor: expected.len(),
                }
            );
        }
    }

    #[tokio::test]
    async fn command_menu_routes_compress_arguments_for_clear_rejection() {
        let mut commands = inline_commands();
        commands.filter.insert_str("compress preserve tool outputs");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(
            outcome,
            Err("Usage: /compress (this command takes no arguments)".to_string())
        );
    }

    #[tokio::test]
    async fn command_menu_submits_effort_from_inline_filter() {
        let mut commands = inline_commands();
        commands.filter.insert_str("effort high");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(
            outcome,
            Ok(CommandOutcome::Native(TuiCommand::Effort(Some(
                "high".to_string()
            ))))
        );
    }

    #[tokio::test]
    async fn command_menu_rejects_extensions_arguments_from_inline_filter() {
        let mut commands = inline_commands();
        commands.filter.insert_str("extensions plugins");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));
        assert_eq!(
            execute_command(overlay.handle_input(OverlayInputAction::Activate))
                .await
                .unwrap_err(),
            "Usage: /extensions (this command takes no arguments)"
        );
    }

    #[tokio::test]
    async fn command_palette_dispatches_selected_command_as_effect() {
        let mut overlay = Overlay::Commands(Box::new(dialog_commands()));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(outcome, Ok(CommandOutcome::Native(TuiCommand::Model)));
    }

    #[tokio::test]
    async fn command_palette_dispatches_compress_command_as_canonical_prompt() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("compress");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(
            outcome,
            Ok(CommandOutcome::Native(TuiCommand::Session(
                SessionCommand::Compress
            )))
        );
    }

    #[tokio::test]
    async fn command_palette_dispatches_extensions_command() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("extensions");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(outcome, Ok(CommandOutcome::Native(TuiCommand::Extensions)));
    }

    #[tokio::test]
    async fn command_palette_dispatches_quit_command_as_effect() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("quit");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let outcome = execute_command(overlay.handle_input(OverlayInputAction::Activate)).await;

        assert_eq!(outcome, Ok(CommandOutcome::Native(TuiCommand::Quit)));
    }

    #[test]
    fn settings_adjusts_web_search_provider_on_runtime_row() {
        let mut overlay = Overlay::Settings(Box::new(SettingsOverlay::new(
            WebSearchProvider::Parallel,
            "silkcircuit-neon",
            vec!["silkcircuit-neon".to_string(), "github-light".to_string()],
        )));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::MoveRight),
            OverlayEffect::SetWebSearchProvider(WebSearchProvider::Exa)
        );
        assert_eq!(
            overlay.handle_input(OverlayInputAction::MoveLeft),
            OverlayEffect::SetWebSearchProvider(WebSearchProvider::Parallel)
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
    fn tree_activation_opens_overlay_actions() {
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

        assert_eq!(effect, OverlayEffect::None);
        let Overlay::Tree(tree) = overlay else {
            panic!("expected tree overlay");
        };
        assert_eq!(tree.mode, TreeMode::Actions);
        assert_eq!(
            tree.selected_row().map(|row| row.entry_id.as_str()),
            Some("entry")
        );
    }
}
