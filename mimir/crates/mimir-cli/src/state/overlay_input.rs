use crate::commands::{AcceptedCommand, CommandPalette};
use crate::session::SessionListItem;
use crate::state::overlay::TreeOverlayActionChoice;
use crate::state::{
    AgentsAction, AgentsOverlay, LoginOverlay, LoginStage, ModelChoice, ModelFocus, ModelOverlay,
    ModelPhase, OAuthLoginMethod, Overlay, ProviderKey, ProviderStatus, SessionsOverlay,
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

    RefreshProviderModels,
    SelectModel(ModelChoice),
    ToggleModelVisibility(ModelChoice),
    ReloadSessions,
    /// The sessions filter changed, so its conversation search must follow.
    SearchSessions,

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
    StopSubagent {
        run_id: String,
        attempt: u32,
    },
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
    SubmitSetup,

    CancelChatGptOAuth,

    BeginChatGptDeviceOAuth,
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
    /// `page_rows` is the visible height of the open dialog's list, which sizes paging and decides
    /// where the retained scroll position moves.
    pub(crate) fn handle_input(
        &mut self,
        action: OverlayInputAction,
        page_rows: usize,
    ) -> OverlayEffect {
        match self {
            Self::None => OverlayEffect::None,
            Self::CommandMenu(commands) => handle_command_menu_key(commands, action),
            Self::Commands(commands) => {
                let effect = handle_command_key(commands, action, page_rows);
                commands.reveal(page_rows);
                effect
            }
            Self::Model(model) => {
                let effect = handle_model_key(model, action, page_rows);
                model.reveal(page_rows);
                effect
            }
            Self::Settings(settings) => handle_settings_key(settings, action),
            Self::Sessions(sessions) => {
                let effect = handle_sessions_key(sessions, action, page_rows);
                sessions.reveal(page_rows);
                effect
            }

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

fn handle_command_key(
    commands: &mut CommandPalette,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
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
        OverlayInputAction::PageUp => {
            commands.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            commands.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) if edit.ctrl_character() == Some('l') => {
            commands.filter.clear();
            commands.clamp_selection();
            OverlayEffect::None
        }
        OverlayInputAction::EditText(edit) => {
            commands.filter.apply_edit(edit);
            commands.clamp_selection();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                commands.filter.apply_edit(edit);
            }
            OverlayEffect::None
        }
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
        AgentsAction::Stop { run_id, attempt } => OverlayEffect::StopSubagent { run_id, attempt },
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

/// Rows moved by `PageUp` and `PageDown`: one visible page of the list.
fn page(page_rows: usize) -> isize {
    isize::try_from(page_rows.max(1)).unwrap_or(isize::MAX)
}

fn handle_model_key(
    model: &mut ModelOverlay,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
    if let ModelPhase::Setup(login) = &mut model.phase {
        return match handle_setup_key(login, action) {
            SetupInput::Stay(effect) => effect,
            SetupInput::Leave(effect) => {
                model.leave_setup();
                effect
            }
        };
    }
    if matches!(model.phase, ModelPhase::Pending { .. }) {
        return if action == OverlayInputAction::Back {
            OverlayEffect::Back
        } else {
            OverlayEffect::None
        };
    }
    if let Some(scroll) = model.details {
        model.details = details_scroll(scroll, action, page_rows);
        return OverlayEffect::None;
    }
    match action {
        OverlayInputAction::Back => OverlayEffect::Back,
        OverlayInputAction::Previous => {
            model.move_selection(-1);
            OverlayEffect::None
        }
        OverlayInputAction::Next => {
            model.move_selection(1);
            OverlayEffect::None
        }
        OverlayInputAction::PageUp => {
            model.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            model.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::Tab | OverlayInputAction::BackTab => {
            model.toggle_focus();
            OverlayEffect::None
        }
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                model.apply_query_edit(edit);
            }
            OverlayEffect::None
        }
        OverlayInputAction::Activate => activate_model(model),
        OverlayInputAction::EditText(edit) => handle_model_text(model, edit),
    }
}

/// Printable text always edits the query; only Ctrl and function-key chords act.
fn handle_model_text(model: &mut ModelOverlay, edit: TextEdit) -> OverlayEffect {
    match (edit.ctrl_character(), edit.function_key()) {
        (Some('l'), _) => model.clear_query(),
        (Some('t'), _) => {
            if model.focus != ModelFocus::Models {
                model.info("Ctrl+T changes visibility in the Models list. Tab moves there.");
                return OverlayEffect::None;
            }
            return model
                .selected_model()
                .map_or(OverlayEffect::None, OverlayEffect::ToggleModelVisibility);
        }
        (_, Some(3)) => {
            if model.selected_row().is_some() {
                model.details = Some(0);
            }
        }
        (_, Some(4)) => model.toggle_show_hidden(),
        (_, Some(5)) => return OverlayEffect::RefreshProviderModels,
        (_, Some(6)) if model.reconfiguration().is_some() => {
            if model.focus == ModelFocus::Providers {
                model.begin_reconfiguration();
            } else {
                model.info("F6 changes provider setup in the Providers list. Tab moves there.");
            }
        }
        (_, Some(_)) => {}
        _ => model.apply_query_edit(edit),
    }
    OverlayEffect::None
}

fn activate_model(model: &mut ModelOverlay) -> OverlayEffect {
    if model.focus == ModelFocus::Models {
        let Some(choice) = model.selected_model() else {
            return OverlayEffect::None;
        };
        if model.is_hidden(&choice) {
            model.info("Hidden model. Ctrl+T to unhide");
            return OverlayEffect::None;
        }
        return OverlayEffect::SelectModel(choice);
    }
    let Some(row) = model.selected_row() else {
        return OverlayEffect::None;
    };
    let (key, status, has_models, reason) = (
        row.key.clone(),
        row.status,
        !row.models.is_empty(),
        row.empty_reason(),
    );
    match key {
        ProviderKey::Custom => {
            let login = model.custom_setup();
            model.begin_setup(login);
        }
        ProviderKey::Provider(_) if status == Some(ProviderStatus::Unconfigured) => {
            if let Some(spec) = model
                .selected_provider_entry()
                .and_then(|entry| entry.spec.clone())
            {
                model.begin_setup(LoginOverlay::for_provider(spec));
            }
        }
        _ if has_models => model.focus = ModelFocus::Models,
        _ => model.info(reason),
    }
    OverlayEffect::None
}

/// Scrolls an open details view; `None` closes it.
fn details_scroll(scroll: u16, action: OverlayInputAction, page_rows: usize) -> Option<u16> {
    let page = u16::try_from(page_rows.max(1)).unwrap_or(u16::MAX);
    match action {
        OverlayInputAction::Back => None,
        OverlayInputAction::Previous => Some(scroll.saturating_sub(1)),
        OverlayInputAction::Next => Some(scroll.saturating_add(1)),
        OverlayInputAction::PageUp => Some(scroll.saturating_sub(page)),
        OverlayInputAction::PageDown => Some(scroll.saturating_add(page)),
        _ => Some(scroll),
    }
}

fn handle_sessions_key(
    sessions: &mut SessionsOverlay,
    action: OverlayInputAction,
    page_rows: usize,
) -> OverlayEffect {
    if let Some(scroll) = sessions.details {
        sessions.details = details_scroll(scroll, action, page_rows);
        return OverlayEffect::None;
    }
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
        OverlayInputAction::PageUp => {
            sessions.move_selection(-page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::PageDown => {
            sessions.move_selection(page(page_rows));
            OverlayEffect::None
        }
        OverlayInputAction::Activate => match sessions.selected_session() {
            Some(session) if sessions.is_current(&session) => {
                sessions.notice = Some("This session is already open".to_string());
                OverlayEffect::None
            }
            Some(session) => OverlayEffect::ResumeSession(session),
            None => OverlayEffect::None,
        },
        OverlayInputAction::EditText(edit) => match (edit.ctrl_character(), edit.function_key()) {
            (Some('l'), _) => {
                sessions.filter.clear();
                sessions.clamp_selection();
                OverlayEffect::SearchSessions
            }
            (_, Some(3)) => {
                if sessions.selected_session().is_some() {
                    sessions.details = Some(0);
                }
                OverlayEffect::None
            }
            (Some('a'), _) => {
                sessions.toggle_all_folders();
                OverlayEffect::ReloadSessions
            }
            (_, Some(5)) => OverlayEffect::ReloadSessions,
            (_, Some(_)) => OverlayEffect::None,
            _ => {
                let before = sessions.search_query();
                sessions.filter.apply_edit(edit);
                sessions.clamp_selection();
                if sessions.search_query() == before {
                    OverlayEffect::None
                } else {
                    OverlayEffect::SearchSessions
                }
            }
        },
        OverlayInputAction::MoveLeft | OverlayInputAction::MoveRight => {
            if let Some(edit) = caret_edit(action) {
                sessions.filter.apply_edit(edit);
            }
            OverlayEffect::None
        }
    }
}

/// Setup input either stays in its stage or leaves setup for model browsing.
enum SetupInput {
    Stay(OverlayEffect),
    Leave(OverlayEffect),
}

fn handle_setup_key(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    match login.stage {
        LoginStage::OAuthMethod => handle_login_oauth_method(login, action),
        LoginStage::OAuthBrowserCode => {
            SetupInput::Stay(handle_login_oauth_browser_code(login, action))
        }
        LoginStage::OAuthDeviceCode => {
            if action == OverlayInputAction::Back {
                login.open_oauth_method_picker();
                SetupInput::Stay(OverlayEffect::CancelChatGptOAuth)
            } else {
                SetupInput::Stay(OverlayEffect::None)
            }
        }
        LoginStage::ProviderApiKey => handle_login_api_key(login, action),
        LoginStage::CustomCredentials => handle_login_custom_credentials(login, action),
        LoginStage::Validating => match action {
            // A custom draft returns to its form; a native key is already saved, so browse.
            OverlayInputAction::Back if login.is_custom() => {
                login.open_custom_connection();
                login.pending_connection = None;
                SetupInput::Stay(OverlayEffect::None)
            }
            OverlayInputAction::Back => SetupInput::Leave(OverlayEffect::None),
            _ => SetupInput::Stay(OverlayEffect::None),
        },
    }
}

fn handle_login_oauth_method(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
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
    };
    SetupInput::Stay(effect)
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

fn handle_login_api_key(login: &mut LoginOverlay, action: OverlayInputAction) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
        OverlayInputAction::Activate => OverlayEffect::SubmitSetup,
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
    };
    SetupInput::Stay(effect)
}

fn handle_login_custom_credentials(
    login: &mut LoginOverlay,
    action: OverlayInputAction,
) -> SetupInput {
    let effect = match action {
        OverlayInputAction::Back => return SetupInput::Leave(OverlayEffect::None),
        OverlayInputAction::Next | OverlayInputAction::BackTab | OverlayInputAction::Tab => {
            login.next_field();
            OverlayEffect::None
        }
        OverlayInputAction::Activate => OverlayEffect::SubmitSetup,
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
    };
    SetupInput::Stay(effect)
}
#[cfg(test)]
mod tests {
    use mimir_memory::{SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeSnapshot};
    use mimir_types::Message;

    use super::*;

    use crate::commands::{CommandOutcome, SessionCommand, TuiCommand, test_command_snapshot};

    const TEST_PAGE_ROWS: usize = 8;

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
            last_request_tokens: None,
            updated_at: now,
            title: "First".to_string(),
            message_count: 1,
            model: None,
        };
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(vec![session])));
        for character in "first".chars() {
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::plain_char(character)),
                TEST_PAGE_ROWS,
            );
        }
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);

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
        overlay.handle_input(
            OverlayInputAction::EditText(TextEdit::plain_char('/')),
            TEST_PAGE_ROWS,
        );
        for character in "root".chars() {
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::plain_char(character)),
                TEST_PAGE_ROWS,
            );
        }
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);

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
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::plain_char(character)),
                TEST_PAGE_ROWS,
            );
        }
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);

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
    fn command_menu_tab_completes_and_down_moves_selection() {
        let mut commands = inline_commands();
        commands.filter.insert_str("mo");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Tab, TEST_PAGE_ROWS),
            OverlayEffect::ContinueInlineCommand {
                text: "/model ".to_string(),
                cursor: "/model ".len(),
            }
        );

        let mut commands = inline_commands();
        commands.filter.insert_str("model ");
        let mut overlay = Overlay::CommandMenu(Box::new(commands));
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Tab, TEST_PAGE_ROWS),
            OverlayEffect::None
        );
        let Overlay::CommandMenu(commands) = &overlay else {
            panic!("expected inline command menu");
        };
        assert_eq!(commands.filter.text(), "/model ");

        let mut overlay = Overlay::CommandMenu(Box::new(inline_commands()));
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Next, TEST_PAGE_ROWS),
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

            let effect = overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::plain_char(final_character)),
                TEST_PAGE_ROWS,
            );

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

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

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

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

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
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await
                .unwrap_err(),
            "Usage: /extensions (this command takes no arguments)"
        );
    }

    #[tokio::test]
    async fn command_palette_dispatches_selected_command_as_effect() {
        let mut overlay = Overlay::Commands(Box::new(dialog_commands()));

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

        assert_eq!(outcome, Ok(CommandOutcome::Native(TuiCommand::Model)));
    }

    #[tokio::test]
    async fn command_palette_dispatches_compress_command_as_canonical_prompt() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("compress");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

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

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

        assert_eq!(outcome, Ok(CommandOutcome::Native(TuiCommand::Extensions)));
    }

    #[tokio::test]
    async fn command_palette_dispatches_quit_command_as_effect() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("quit");
        let mut overlay = Overlay::Commands(Box::new(commands));

        let outcome =
            execute_command(overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS))
                .await;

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
            overlay.handle_input(OverlayInputAction::MoveRight, TEST_PAGE_ROWS),
            OverlayEffect::SetWebSearchProvider(WebSearchProvider::Exa)
        );
        assert_eq!(
            overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS),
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
            last_request_tokens: None,
            updated_at: now,
            title: "First".to_string(),
            message_count: 1,
            model: None,
        };
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(vec![session.clone()])));

        let effect = overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS);

        assert_eq!(effect, OverlayEffect::ResumeSession(session));
    }

    #[test]
    fn ctrl_a_switches_sessions_between_this_folder_and_all_folders() {
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(Vec::new())));
        let ctrl_a = || OverlayInputAction::EditText(TextEdit::ctrl_char('a'));
        let all_folders = |overlay: &Overlay| {
            let Overlay::Sessions(sessions) = overlay else {
                panic!("sessions overlay should stay open");
            };
            sessions.all_folders
        };

        assert_eq!(
            overlay.handle_input(ctrl_a(), TEST_PAGE_ROWS),
            OverlayEffect::ReloadSessions
        );
        assert!(all_folders(&overlay));
        assert_eq!(
            overlay.handle_input(ctrl_a(), TEST_PAGE_ROWS),
            OverlayEffect::ReloadSessions
        );
        assert!(!all_folders(&overlay));
    }

    #[test]
    fn sessions_search_follows_filter_edits_only() {
        let mut overlay = Overlay::Sessions(Box::new(SessionsOverlay::new(Vec::new())));
        let mut send = |action| overlay.handle_input(action, TEST_PAGE_ROWS);

        assert_eq!(
            send(OverlayInputAction::EditText(TextEdit::plain_char('x'))),
            OverlayEffect::SearchSessions
        );
        assert_eq!(send(OverlayInputAction::MoveLeft), OverlayEffect::None);
        assert_eq!(
            send(OverlayInputAction::EditText(TextEdit::plain_char(' '))),
            OverlayEffect::None,
            "trailing space does not change the search"
        );
        assert_eq!(
            send(OverlayInputAction::EditText(TextEdit::ctrl_char('l'))),
            OverlayEffect::SearchSessions
        );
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

        let effect = overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS);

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

    fn model_overlay() -> ModelOverlay {
        let choice = |model: &str| {
            ModelChoice::with_name(
                "openrouter".to_string(),
                "OpenRouter".to_string(),
                model.to_string(),
                None,
            )
        };
        let provider = |id: &str, status| crate::state::ProviderEntry {
            id: id.to_string(),
            name: id.to_string(),
            status,
            eligible: true,
            search_only: false,
            spec: mimir_provider::registry::ProviderRegistry::builtin()
                .provider(id)
                .cloned(),
        };
        ModelOverlay::new(
            crate::state::ModelInventory {
                providers: vec![
                    provider("openrouter", ProviderStatus::Configured),
                    provider("anthropic", ProviderStatus::Unconfigured),
                ],
                models: vec![choice("model a"), choice("model b")],
                ..Default::default()
            },
            1,
        )
    }

    fn type_text(overlay: &mut Overlay, text: &str) {
        for character in text.chars() {
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::plain_char(character)),
                TEST_PAGE_ROWS,
            );
        }
    }

    #[test]
    fn model_browse_text_only_searches_and_chords_act() {
        let mut overlay = Overlay::Model(Box::new(model_overlay()));
        type_text(&mut overlay, "model b ");
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(model.query.text(), "model b ");
        assert_eq!(
            model.selected_model().map(|choice| choice.model),
            Some("model b".to_string())
        );

        assert_eq!(
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::ctrl_char('t')),
                TEST_PAGE_ROWS
            ),
            OverlayEffect::ToggleModelVisibility(ModelChoice::with_name(
                "openrouter".to_string(),
                "OpenRouter".to_string(),
                "model b".to_string(),
                None,
            ))
        );
        overlay.handle_input(
            OverlayInputAction::EditText(TextEdit::ctrl_char('u')),
            TEST_PAGE_ROWS,
        );
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(model.query.text(), "model b", "Ctrl+U undoes the last edit");

        overlay.handle_input(
            OverlayInputAction::EditText(TextEdit::ctrl_char('l')),
            TEST_PAGE_ROWS,
        );
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(model.query.text(), "");
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS),
            OverlayEffect::SelectModel(ModelChoice::with_name(
                "openrouter".to_string(),
                "OpenRouter".to_string(),
                "model b".to_string(),
                None,
            ))
        );
    }

    #[test]
    fn provider_setup_back_returns_to_browsing_with_the_query() {
        let mut overlay = Overlay::Model(Box::new(model_overlay()));
        type_text(&mut overlay, "anth");
        overlay.handle_input(OverlayInputAction::Tab, TEST_PAGE_ROWS);
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS),
            OverlayEffect::None
        );
        {
            let Overlay::Model(model) = &overlay else {
                panic!("expected model overlay");
            };
            let ModelPhase::Setup(login) = &model.phase else {
                panic!("Enter on an unconfigured provider starts setup");
            };
            assert_eq!(login.stage, LoginStage::ProviderApiKey);
        }
        type_text(&mut overlay, "sk-12");
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);
        {
            let Overlay::Model(model) = &overlay else {
                panic!("expected model overlay");
            };
            let ModelPhase::Setup(login) = &model.phase else {
                panic!("typing stays in setup");
            };
            assert_eq!(login.api_key.text(), "sk-12");
            assert_eq!(login.api_key.cursor_byte_offset(), Some("sk-1".len()));
            assert_eq!(model.query.text(), "anth");
        }
        assert_eq!(
            overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS),
            OverlayEffect::SubmitSetup
        );
        overlay.handle_input(OverlayInputAction::Back, TEST_PAGE_ROWS);
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert!(matches!(model.phase, ModelPhase::Browse));
        assert_eq!(model.query.text(), "anth");
    }

    #[test]
    fn custom_setup_fields_keep_caret_editing() {
        let mut model = model_overlay();
        model.begin_setup(LoginOverlay::custom());
        let mut overlay = Overlay::Model(Box::new(model));
        type_text(&mut overlay, "ollama");
        overlay.handle_input(OverlayInputAction::MoveLeft, TEST_PAGE_ROWS);
        overlay.handle_input(OverlayInputAction::Tab, TEST_PAGE_ROWS);
        assert!(overlay.insert_paste_text("http://localhost:11434"));

        let Overlay::Model(model) = overlay else {
            panic!("expected model overlay");
        };
        let ModelPhase::Setup(login) = &model.phase else {
            panic!("expected custom setup");
        };
        assert_eq!(login.name.text(), "ollama");
        assert_eq!(login.name.cursor_byte_offset(), Some("ollam".len()));
        assert_eq!(login.base_url.text(), "http://localhost:11434");
    }

    #[test]
    fn hidden_model_enter_explains_instead_of_selecting() {
        let mut model = model_overlay();
        model.replace_hidden_models(
            std::collections::HashMap::from([(
                "openrouter".to_string(),
                vec!["model a".to_string()],
            )]),
            false,
        );
        model.toggle_show_hidden();
        model.move_selection(-1);
        assert_eq!(model.selected_model().unwrap().model, "model a");
        let mut overlay = Overlay::Model(Box::new(model));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS),
            OverlayEffect::None
        );
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(
            model.notice,
            Some(crate::state::ModelNotice::Info(
                "Hidden model. Ctrl+T to unhide".to_string()
            ))
        );
    }

    #[test]
    fn current_session_enter_reports_instead_of_resuming() {
        let now = chrono::Utc::now();
        let session = SessionListItem {
            id: "open".to_string(),
            path: None,
            cwd: None,
            created_at: now,
            last_request_tokens: None,
            updated_at: now,
            title: "Open".to_string(),
            message_count: 1,
            model: None,
        };
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(1, vec![session]);
        let mut overlay = Overlay::Sessions(Box::new(sessions));

        assert_eq!(
            overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS),
            OverlayEffect::None
        );
        assert_eq!(
            overlay.handle_input(
                OverlayInputAction::EditText(TextEdit::new(
                    TextEditKey::F(5),
                    TextEditModifiers::new(false, false, false),
                )),
                TEST_PAGE_ROWS
            ),
            OverlayEffect::ReloadSessions
        );
        let Overlay::Sessions(sessions) = overlay else {
            panic!("expected sessions overlay");
        };
        assert_eq!(
            sessions.notice.as_deref(),
            Some("This session is already open")
        );
    }

    fn f_key(number: u8) -> OverlayInputAction {
        OverlayInputAction::EditText(TextEdit::new(
            TextEditKey::F(number),
            TextEditModifiers::new(false, false, false),
        ))
    }

    fn numbered_sessions(count: usize) -> SessionsOverlay {
        let now = chrono::Utc::now();
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(
            1,
            (0..count)
                .map(|index| SessionListItem {
                    id: format!("session-{index:02}"),
                    path: None,
                    cwd: None,
                    created_at: now,
                    last_request_tokens: None,
                    updated_at: now,
                    title: format!("Task {index:02}"),
                    message_count: 1,
                    model: None,
                })
                .collect(),
        );
        sessions
    }

    fn two_long_providers() -> ModelOverlay {
        let provider = |id: &str| crate::state::ProviderEntry {
            id: id.to_string(),
            name: id.to_string(),
            status: ProviderStatus::Configured,
            eligible: true,
            search_only: false,
            spec: None,
        };
        let models = ["alpha", "beta"]
            .into_iter()
            .flat_map(|id| {
                (0..20).map(move |index| {
                    ModelChoice::with_name(
                        id.to_string(),
                        id.to_string(),
                        format!("m{index:02}"),
                        None,
                    )
                })
            })
            .collect();
        ModelOverlay::new(
            crate::state::ModelInventory {
                providers: vec![provider("alpha"), provider("beta")],
                models,
                ..Default::default()
            },
            1,
        )
    }

    fn model_window(overlay: &Overlay, page: usize) -> (usize, String) {
        let Overlay::Model(model) = overlay else {
            panic!("expected model overlay");
        };
        let row = model.selected_row().expect("a previewed provider");
        let index = model
            .selected_model_index(&row)
            .expect("a highlighted model");
        (
            model.model_start(&row, index, page),
            row.models[index].model.clone(),
        )
    }

    #[test]
    fn paging_moves_by_the_visible_rows_of_each_dialog() {
        let mut sessions = Overlay::Sessions(Box::new(numbered_sessions(30)));
        sessions.handle_input(OverlayInputAction::PageDown, 4);
        sessions.handle_input(OverlayInputAction::PageDown, 7);
        sessions.handle_input(OverlayInputAction::PageUp, 3);
        let Overlay::Sessions(sessions) = &sessions else {
            panic!("expected sessions overlay");
        };
        assert_eq!(sessions.selected, 8);
        assert_eq!(sessions.list_start(3), 6);

        let mut commands = Overlay::Commands(Box::new(dialog_commands()));
        commands.handle_input(OverlayInputAction::PageDown, 3);
        commands.handle_input(OverlayInputAction::PageDown, 6);
        let Overlay::Commands(commands) = &commands else {
            panic!("expected commands overlay");
        };
        assert!(commands.filtered_commands().len() > 9);
        assert_eq!(commands.selected, 9);

        let mut models = Overlay::Model(Box::new(two_long_providers()));
        models.handle_input(OverlayInputAction::PageDown, 4);
        assert_eq!(model_window(&models, 4), (1, "m04".to_string()));
        models.handle_input(OverlayInputAction::PageUp, 2);
        assert_eq!(model_window(&models, 2), (1, "m02".to_string()));
    }

    #[test]
    fn details_scroll_by_the_visible_body_rows() {
        let mut sessions = Overlay::Sessions(Box::new(numbered_sessions(3)));
        sessions.handle_input(f_key(3), 6);
        sessions.handle_input(OverlayInputAction::PageDown, 6);
        sessions.handle_input(OverlayInputAction::PageDown, 5);
        sessions.handle_input(OverlayInputAction::PageUp, 2);
        let Overlay::Sessions(sessions) = &sessions else {
            panic!("expected sessions overlay");
        };
        assert_eq!(sessions.details, Some(9));
    }

    #[test]
    fn each_provider_keeps_its_own_model_scroll_and_highlight() {
        let mut overlay = Overlay::Model(Box::new(two_long_providers()));
        overlay.handle_input(OverlayInputAction::PageDown, 5);
        overlay.handle_input(OverlayInputAction::PageDown, 5);
        assert_eq!(model_window(&overlay, 5), (6, "m10".to_string()));

        overlay.handle_input(OverlayInputAction::Tab, 5);
        overlay.handle_input(OverlayInputAction::Next, 5);
        overlay.handle_input(OverlayInputAction::Tab, 5);
        overlay.handle_input(OverlayInputAction::PageDown, 5);
        assert_eq!(model_window(&overlay, 5), (1, "m05".to_string()));

        overlay.handle_input(OverlayInputAction::Tab, 5);
        overlay.handle_input(OverlayInputAction::Previous, 5);
        assert_eq!(model_window(&overlay, 5), (6, "m10".to_string()));

        overlay.handle_input(OverlayInputAction::Next, 5);
        assert_eq!(model_window(&overlay, 5), (1, "m05".to_string()));
        assert_eq!(
            model_window(&overlay, 3),
            (3, "m05".to_string()),
            "a shorter window moves the top only as far as the highlight needs"
        );
    }

    #[test]
    fn a_resize_keeps_the_highlight_visible_without_recentering() {
        let mut overlay = Overlay::Model(Box::new(two_long_providers()));
        overlay.handle_input(OverlayInputAction::PageDown, 5);
        overlay.handle_input(OverlayInputAction::PageDown, 5);
        overlay.handle_input(OverlayInputAction::Previous, 5);
        assert_eq!(model_window(&overlay, 5), (6, "m09".to_string()));
        assert_eq!(model_window(&overlay, 12), (6, "m09".to_string()));
    }

    #[test]
    fn a_search_that_hides_the_remembered_provider_acts_on_the_provider_it_shows() {
        let mut overlay = Overlay::Model(Box::new(model_overlay()));
        overlay.handle_input(OverlayInputAction::Tab, TEST_PAGE_ROWS);
        type_text(&mut overlay, "anthropic");
        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert_eq!(
            model.selected_row().map(|row| row.key),
            Some(ProviderKey::Provider("anthropic".to_string()))
        );

        overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS);

        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        let ModelPhase::Setup(login) = &model.phase else {
            panic!("expected setup, got {:?}", model.phase);
        };
        assert_eq!(
            login.provider.as_ref().map(|spec| spec.id.as_str()),
            Some("anthropic")
        );
    }

    #[test]
    fn a_search_that_hides_the_staged_provider_selects_the_native_model_as_native() {
        let mut model = model_overlay();
        let mut login = LoginOverlay::custom();
        login.models = vec![mimir_provider::DiscoveredModel {
            id: "staged-only".into(),
            metadata: mimir_provider::DiscoveredModelMetadata::default(),
        }];
        model.stage_custom(login);
        assert!(model.staged_is_selected());
        let mut overlay = Overlay::Model(Box::new(model));

        type_text(&mut overlay, "model b");
        let effect = overlay.handle_input(OverlayInputAction::Activate, TEST_PAGE_ROWS);

        let Overlay::Model(model) = &overlay else {
            panic!("expected model overlay");
        };
        assert!(!model.staged_is_selected());
        assert_eq!(
            effect,
            OverlayEffect::SelectModel(ModelChoice::with_name(
                "openrouter".to_string(),
                "OpenRouter".to_string(),
                "model b".to_string(),
                None,
            ))
        );
    }

    #[test]
    fn paste_is_ignored_while_details_hide_the_query() {
        let mut models = Overlay::Model(Box::new(model_overlay()));
        type_text(&mut models, "model");
        models.handle_input(f_key(3), TEST_PAGE_ROWS);
        assert!(!models.insert_paste_text(" b"));
        let Overlay::Model(model) = &models else {
            panic!("expected model overlay");
        };
        assert_eq!(model.query.text(), "model");
        assert_eq!(model.details, Some(0));

        models.handle_input(OverlayInputAction::Back, TEST_PAGE_ROWS);
        assert!(models.insert_paste_text(" b"));
        let Overlay::Model(model) = &models else {
            panic!("expected model overlay");
        };
        assert_eq!(model.query.text(), "model b");

        let mut sessions = Overlay::Sessions(Box::new(numbered_sessions(3)));
        sessions.handle_input(OverlayInputAction::Next, TEST_PAGE_ROWS);
        sessions.handle_input(f_key(3), TEST_PAGE_ROWS);
        assert!(!sessions.insert_paste_text("Task 02"));
        let Overlay::Sessions(open) = &sessions else {
            panic!("expected sessions overlay");
        };
        assert_eq!(open.filter.text(), "");
        assert_eq!(open.selected, 1);

        sessions.handle_input(OverlayInputAction::Back, TEST_PAGE_ROWS);
        assert!(sessions.insert_paste_text("Task 02"));
        let Overlay::Sessions(open) = &sessions else {
            panic!("expected sessions overlay");
        };
        assert_eq!(open.filter.text(), "Task 02");
    }
}
