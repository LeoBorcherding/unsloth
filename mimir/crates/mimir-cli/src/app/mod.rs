mod agent_event;
pub mod events;

mod frame_schedule;
mod input;
mod model_flow;
mod open_url;
mod plan_flow;
mod plan_watcher;
mod prompt_flow;
mod retained_terminals;
mod session_events;
mod session_flow;
mod transition;
pub(crate) use transition::resolve_and_configure_connection;

mod extensions_flow;
mod shell_flow;
mod stats_flow;
#[cfg(test)]
mod tests;
mod ui_action;
mod wheel;

use crate::app::events::{AppEvent, Event, EventHandler};
use crate::app::plan_watcher::PlanArtifactWatcher;
use crate::file_reference::FileReferenceSearchSession;
use crate::llm::connection::Connection;
#[cfg(test)]
use crate::session::SessionConfig;
use crate::state::{AppState, Overlay};
#[cfg(test)]
use crate::ui::theme;

use crate::ui::terminal::TerminalHost;

use mimir_agent::{TreeNavigationRequest, TreeNavigationTarget, TreeSummaryMode};
use mimir_memory::{
    SessionLeafTarget,
    instructions::{InstructionFileInfo, InstructionScope},
};
use ratatui::termina::event::{KeyCode, KeyEvent, KeyEventKind, Modifiers as KeyModifiers};
use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

// Visual redraws are capped at 60 FPS.
pub(crate) const VISUAL_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

const STREAMING_STATUS_INTERVAL: Duration = Duration::from_millis(100);

const HIDDEN_SUBAGENT_POLL_INTERVAL: Duration = Duration::from_secs(1);
const GIT_BRANCH_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StartupSplashInfo {
    cwd: PathBuf,
    context_labels: Vec<String>,
    skill_names: Vec<String>,
    mcp_server_names: Vec<String>,
    plugin_names: Vec<String>,
}

impl StartupSplashInfo {
    pub(crate) fn new(
        cwd: PathBuf,
        context_labels: Vec<String>,
        skill_names: Vec<String>,
        mut mcp_server_names: Vec<String>,
        mut plugin_names: Vec<String>,
    ) -> Self {
        mcp_server_names.sort_unstable();
        mcp_server_names.dedup();
        plugin_names.sort_unstable();
        plugin_names.dedup();
        Self {
            cwd,
            context_labels,
            skill_names,
            mcp_server_names,
            plugin_names,
        }
    }

    pub(crate) fn cwd(&self) -> &Path {
        &self.cwd
    }

    pub(crate) fn context_labels(&self) -> &[String] {
        &self.context_labels
    }

    pub(crate) fn skill_names(&self) -> &[String] {
        &self.skill_names
    }

    pub(crate) fn mcp_server_names(&self) -> &[String] {
        &self.mcp_server_names
    }

    pub(crate) fn plugin_names(&self) -> &[String] {
        &self.plugin_names
    }
}

fn startup_splash_info(
    session: &crate::runtime::controller::SessionPresentation,
    mcp: &crate::mcp::McpRuntime,
    runtime: &crate::runtime::RuntimeHost,
) -> StartupSplashInfo {
    let mut skill_names = crate::skills::skill_choices(&session.prompt_context)
        .into_iter()
        .map(|skill| skill.label)
        .collect::<Vec<_>>();
    skill_names.sort_unstable();
    skill_names.dedup();
    StartupSplashInfo::new(
        session.config.cwd.clone(),
        startup_context_labels(&session.config.cwd),
        skill_names,
        mcp.standalone_names().into_iter().collect(),
        session
            .plugin_names
            .iter()
            .cloned()
            .chain(runtime.process_plugin_names())
            .collect(),
    )
}

fn startup_context_labels(cwd: &Path) -> Vec<String> {
    let instructions = mimir_memory::instructions::load_all_instruction_files(cwd);
    context_labels_for_instructions(&instructions, cwd)
}

fn context_labels_for_instructions(
    instructions: &[InstructionFileInfo],
    cwd: &Path,
) -> Vec<String> {
    let context_files = instructions
        .iter()
        .filter(|instruction| is_agents_file(&instruction.path))
        .collect::<Vec<_>>();

    if context_files.len() == 1 && context_files[0].scope == InstructionScope::Project {
        return vec!["AGENTS.md".to_string()];
    }

    let home = home_dir_for_context_label();
    let mut labels = Vec::new();
    for instruction in context_files {
        let label = context_path_label(&instruction.path, cwd, home.as_deref());
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    labels
}

fn is_agents_file(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("AGENTS.md")
}

fn context_path_label(path: &Path, cwd: &Path, home: Option<&Path>) -> String {
    if let Ok(relative) = path.strip_prefix(cwd)
        && !relative.as_os_str().is_empty()
    {
        return relative.display().to_string();
    }

    if let Some(home) = home
        && let Ok(relative) = path.strip_prefix(home)
        && !relative.as_os_str().is_empty()
    {
        return home_relative_label(relative);
    }

    path.display().to_string()
}

fn home_relative_label(relative: &Path) -> String {
    let mut label = String::from("~");
    label.push(std::path::MAIN_SEPARATOR);
    label.push_str(&relative.display().to_string());
    label
}

fn home_dir_for_context_label() -> Option<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("USERPROFILE").map(PathBuf::from))
        .or_else(|| {
            let drive = env::var_os("HOMEDRIVE")?;
            let path = env::var_os("HOMEPATH")?;
            let mut home = PathBuf::from(drive);
            home.push(path);
            Some(home)
        })
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub(crate) struct App {
    pub state: AppState,
    attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
    session: crate::runtime::controller::SessionPresentation,
    updates: crate::runtime::controller::delivery::DeliveryReceiver,
    subagents: crate::subagents::runs::SubagentRuns,
    tui_broker: mimir_plugin::TuiBrokerService,
    memory: mimir_memory::JsonlSessionStore,
    plan_store: crate::plan::PlanStore,
    startup_splash: StartupSplashInfo,
    config_store: crate::runtime::RuntimeHost,
    plan_watcher: PlanArtifactWatcher,
    provider_credentials: HashMap<String, mimir_provider::registry::ProviderCredential>,
    git_branch: Option<String>,
    git_branch_refresh_in_flight: bool,
    last_git_branch_refresh: Option<Instant>,
    retained_terminals: retained_terminals::RetainedTerminals,
    mention_file_search: Option<FileReferenceSearchSession>,

    pending_follow_up_submissions: HashMap<String, prompt_flow::PendingFollowUp>,
    failed_follow_ups: std::collections::VecDeque<(String, crate::state::SubmittedPrompt)>,
    pending_turn_input_echo: Option<crate::state::TextPart>,
    subagent_wait_eligible: bool,
    subagent_animation_active: bool,

    goal_view: Option<crate::goal::GoalViewState>,

    resize_redraw: frame_schedule::ResizeRedraw,
    wheel: wheel::WheelScroll,

    stream_control: StreamControl,
    rewind_escape_at: Option<Instant>,
    pub events: EventHandler,
    next_background_request_id: u64,
    pending_sessions_request: Option<u64>,
    sessions_tasks: HashMap<
        u64,
        (
            tokio_util::sync::CancellationToken,
            tokio::task::JoinHandle<()>,
        ),
    >,

    pending_stats_request: Option<u64>,
    stats_refresh_dirty: bool,
    stats_tasks: HashMap<u64, stats_flow::StatsTask>,
    extension_tasks: HashMap<u64, tokio::task::JoinHandle<()>>,
    pending_transition: Option<transition::PendingTransition>,
    pub(crate) prepared_transcript_cache: Option<Box<crate::ui::TranscriptRenderCache>>,
    pending_shell_command: Option<PendingShellCommand>,
    pending_human_commands: std::collections::HashMap<String, PendingHumanCommand>,

    pending_compression: Option<PendingCompression>,

    pending_clipboard_paste: Option<u64>,
    pending_composer_completion: Option<PendingComposerCompletion>,

    pending_chatgpt_oauth: Option<ChatGptOAuthRequest>,

    pending_tree_fork: Option<PendingTreeFork>,

    catalog_refresh: Option<CatalogRefreshTask>,
    model_work: model_flow::ModelWork,
}

impl std::fmt::Debug for App {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("App")
            .field("session", &self.session)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct PendingHumanCommand {
    cancellation: CancellationToken,
    prompt: Option<crate::state::SubmittedPrompt>,
}

impl Drop for PendingHumanCommand {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

#[derive(Debug)]
struct PendingShellCommand {
    completion: crate::runtime::controller::RequestCompletion,
    command: String,
}

#[derive(Debug)]
struct PendingComposerCompletion {
    request_id: u64,
    revision: u64,
    cancellation: CancellationToken,
}
#[derive(Debug)]
struct PendingCompression {
    completion: crate::runtime::controller::RequestCompletion,
    session_id: String,
    cancellation: CancellationToken,
    started_at: Instant,
}

#[derive(Debug)]
struct ChatGptOAuthRequest {
    request_id: u64,
    cancellation: CancellationToken,
}

#[derive(Debug)]
struct PendingTreeFork {
    request_id: u64,
    source_session_id: String,
    cancellation: CancellationToken,
}

#[derive(Debug)]
struct CatalogRefreshTask {
    cancellation: CancellationToken,
    handle: tokio::task::JoinHandle<()>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum StreamControl {
    #[default]
    Idle,
    Cancelling(StreamRewindTarget),
    Cancelled(StreamRewindTarget),
    RewindPending(StreamRewindTarget),
    Rewinding(StreamRewindTarget),
}

impl StreamControl {
    fn accepts_rewind_escape(&self) -> bool {
        matches!(
            self,
            Self::Cancelling(_) | Self::Cancelled(_) | Self::RewindPending(_) | Self::Rewinding(_)
        )
    }

    fn blocks_idle_work(&self) -> bool {
        matches!(self, Self::RewindPending(_) | Self::Rewinding(_))
    }

    fn mark_cancelled_if_cancelling(&mut self) {
        *self = match std::mem::take(self) {
            Self::Cancelling(target) => Self::Cancelled(target),
            state => state,
        };
    }

    fn take_rewind_pending(&mut self) -> Option<StreamRewindTarget> {
        match std::mem::take(self) {
            Self::RewindPending(target) => Some(target),
            state => {
                *self = state;
                None
            }
        }
    }

    fn take_rewinding(&mut self) -> Option<StreamRewindTarget> {
        match std::mem::take(self) {
            Self::Rewinding(target) => Some(target),
            state => {
                *self = state;
                None
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamRewindTarget {
    Tree {
        selected_entry_id: String,
        from: SessionLeafTarget,
        prompt: String,
    },
    PromptOnly {
        prompt: String,
    },
}

impl StreamRewindTarget {
    fn from_active_leaf(active_leaf: SessionLeafTarget, prompt: String) -> Self {
        match active_leaf {
            SessionLeafTarget::Entry(id) => Self::Tree {
                selected_entry_id: id.clone(),
                from: SessionLeafTarget::Entry(id),
                prompt,
            },
            SessionLeafTarget::Default | SessionLeafTarget::Root => Self::PromptOnly { prompt },
        }
    }

    fn prompt(&self) -> &str {
        match self {
            Self::Tree { prompt, .. } | Self::PromptOnly { prompt } => prompt,
        }
    }
}

impl App {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::new_with_events(EventHandler::new_for_test())
    }

    #[cfg(test)]
    pub(crate) fn config_store(&self) -> &crate::config::ConfigStore {
        self.config_store.config_store()
    }

    #[cfg(test)]
    pub(crate) fn set_subagent_widget_mode_for_test(
        &mut self,
        mode: crate::config::AgentWidgetMode,
    ) {
        self.session.config.subagents.widget_mode = mode;
    }

    #[cfg(test)]
    pub(crate) fn replace_subagents_for_test(
        &mut self,
        subagents: crate::subagents::runs::SubagentRuns,
    ) {
        self.subagents = subagents;
    }

    #[cfg(test)]
    pub(crate) fn set_compressing_context_for_test(&mut self) {
        self.pending_compression = Some(PendingCompression {
            completion: self
                .controller()
                .observe_request_completion("compression-test"),
            session_id: self.session.config.id.clone(),
            cancellation: CancellationToken::new(),
            started_at: Instant::now(),
        });
    }

    pub(crate) fn new_with_session(
        events: EventHandler,
        attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
        tui_broker: mimir_plugin::TuiBrokerService,
        runtime: crate::runtime::RuntimeHost,
        mut warnings: Vec<String>,
    ) -> Self {
        let (provider_credentials, auth_warnings) = runtime.config_store().load_auth();
        warnings.extend(auth_warnings);
        let controller = &attachment.controller;
        let updates = controller.subscribe();
        let session = controller.presentation().as_ref().clone();
        let startup_splash = startup_splash_info(&session, &controller.mcp, &runtime);
        let subagents = controller.subagents();
        let memory = controller.memory().clone();
        let plan_store = crate::plan::PlanStore::for_cwd(&session.config.cwd);
        let mut app = Self {
            state: AppState::for_session(&session.config.id),
            attachment,
            session,
            updates,
            subagents,
            tui_broker,
            memory,
            plan_store,
            startup_splash,
            config_store: runtime,
            plan_watcher: PlanArtifactWatcher::default(),
            provider_credentials,
            git_branch: None,
            git_branch_refresh_in_flight: false,
            last_git_branch_refresh: None,
            retained_terminals: retained_terminals::RetainedTerminals::default(),
            mention_file_search: None,

            pending_follow_up_submissions: HashMap::new(),
            failed_follow_ups: std::collections::VecDeque::new(),
            pending_turn_input_echo: None,
            subagent_wait_eligible: false,
            subagent_animation_active: false,
            goal_view: None,
            resize_redraw: frame_schedule::ResizeRedraw::default(),
            wheel: wheel::WheelScroll::default(),
            stream_control: StreamControl::Idle,
            rewind_escape_at: None,
            events,
            next_background_request_id: 0,
            pending_sessions_request: None,
            sessions_tasks: HashMap::new(),
            pending_stats_request: None,
            stats_refresh_dirty: false,
            stats_tasks: HashMap::new(),
            extension_tasks: HashMap::new(),
            pending_transition: None,
            prepared_transcript_cache: None,
            pending_shell_command: None,
            pending_human_commands: std::collections::HashMap::new(),
            pending_compression: None,
            pending_clipboard_paste: None,
            pending_composer_completion: None,
            pending_chatgpt_oauth: None,
            pending_tree_fork: None,
            catalog_refresh: None,
            model_work: model_flow::ModelWork::default(),
        };
        app.sync_tui_composer();
        for warning in warnings {
            app.state.add_warning(warning);
        }
        app
    }

    #[cfg(test)]
    pub(crate) fn new_with_host(
        events: EventHandler,
        host: crate::runtime::SessionHost,
        runtime: crate::runtime::RuntimeHost,
        warnings: Vec<String>,
    ) -> Self {
        let broker = host.tui_broker().unwrap().clone();
        let opening = runtime.sessions.reserve(&host.config().id).unwrap();
        let controller = std::sync::Arc::new(crate::runtime::controller::SessionController::new(
            runtime.clone(),
            host,
            std::sync::Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        Self::new_with_session(
            events,
            opening.attach(controller),
            broker,
            runtime,
            warnings,
        )
    }
    fn controller(&self) -> &std::sync::Arc<crate::runtime::controller::SessionController> {
        &self.attachment.controller
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let mut session_config = SessionConfig::with_id(cwd, mimir_memory::new_session_id());
        session_config.dir = crate::config::ConfigStore::for_test()
            .agent_dir()
            .join("sessions");
        Self::new_with_session_config(events, session_config)
    }

    #[cfg(test)]
    pub(crate) fn new_with_session_config(
        events: EventHandler,
        mut session_config: SessionConfig,
    ) -> Self {
        let _ = Self::apply_configured_theme(&mut session_config);
        let host = crate::runtime::SessionHost::for_test(session_config);
        Self::new_with_host(
            events,
            host,
            crate::runtime::RuntimeHost::new(
                crate::config::ConfigStore::for_test(),
                crate::runtime::SessionFrontend::Tui,
            ),
            Vec::new(),
        )
    }

    #[cfg(test)]
    fn apply_configured_theme(session_config: &mut SessionConfig) -> Option<String> {
        theme::set_active_theme_or_default(&session_config.theme_name)
            .err()
            .map(|error| {
                session_config.theme_name = theme::active_theme_name();
                format!("Ignoring configured UI theme: {error}")
            })
    }

    fn refresh_startup_splash_integrations(&mut self) {
        self.startup_splash.mcp_server_names = self
            .controller()
            .mcp
            .standalone_names()
            .into_iter()
            .collect();
        self.startup_splash.plugin_names = self
            .session
            .plugin_names
            .iter()
            .cloned()
            .chain(self.config_store.process_plugin_names())
            .collect();
        self.startup_splash.plugin_names.sort_unstable();
        self.startup_splash.plugin_names.dedup();
    }

    pub(crate) fn startup_splash_info(&self) -> &StartupSplashInfo {
        &self.startup_splash
    }

    pub(crate) fn session_id(&self) -> &str {
        &self.session.config.id
    }

    pub(crate) fn subagents(&self) -> &crate::subagents::runs::SubagentRuns {
        &self.subagents
    }

    pub(crate) fn tui_broker(&self) -> &mimir_plugin::TuiBrokerService {
        &self.tui_broker
    }

    pub(crate) fn footer_model_name(&self) -> Option<&str> {
        self.session.connection.as_ref().map(Connection::model)
    }

    pub(crate) fn footer_thinking_effort_label(&self) -> &'static str {
        self.session
            .connection
            .as_ref()
            .and_then(|connection| {
                self.session.config.thinking_effort.clamp_to(
                    &crate::session::ThinkingEffort::supported_for_model(
                        connection.thinking_toggle(),
                        connection.thinking_level_map(),
                    ),
                )
            })
            .map_or("default", |effort| effort.as_str())
    }

    pub(crate) fn footer_git_branch(&self) -> Option<&str> {
        self.git_branch.as_deref()
    }

    pub(crate) fn subagent_widget_mode(&self) -> crate::config::AgentWidgetMode {
        self.session.config.subagents.widget_mode
    }

    #[cfg(test)]
    pub(crate) fn set_footer_model_for_test(&mut self, connection: Connection) {
        self.set_connected_provider(connection);
    }

    #[cfg(test)]
    pub(crate) fn set_footer_git_branch_for_test(&mut self, branch: Option<String>) {
        self.git_branch = branch;
    }

    fn parent_request_is_active(&self) -> bool {
        self.controller().is_busy()
            && self.pending_shell_command.is_none()
            && self.pending_compression.is_none()
            && self.controller().presentation().stream_kind
                != Some(crate::session::ActiveStreamKind::TreeNavigation)
    }

    pub(super) fn stream_escape_is_available(&self) -> bool {
        (self.stream_control.accepts_rewind_escape()
            && (self.rewind_escape_at.is_some()
                || !matches!(self.stream_control, StreamControl::Cancelled(_))))
            || self.parent_request_is_active()
    }

    fn stream_control_blocks_idle_work(&self) -> bool {
        self.stream_control.blocks_idle_work()
    }

    fn clear_stream_control(&mut self) {
        self.stream_control = StreamControl::Idle;
        self.rewind_escape_at = None;
    }

    async fn capture_stream_rewind_target(&mut self) -> StreamRewindTarget {
        let prompt = self
            .controller()
            .presentation()
            .last_prompt
            .clone()
            .or_else(|| {
                self.pending_turn_input_echo
                    .as_ref()
                    .map(|text| text.content().to_string())
            })
            .unwrap_or_default();
        self.controller()
            .active_leaf_target()
            .await
            .map(|leaf| StreamRewindTarget::from_active_leaf(leaf, prompt.clone()))
            .unwrap_or(StreamRewindTarget::PromptOnly { prompt })
    }

    pub(super) async fn handle_stream_escape(
        &mut self,
        received_at: Instant,
    ) -> color_eyre::Result<()> {
        self.disarm_quit();
        match std::mem::take(&mut self.stream_control) {
            StreamControl::Idle => {
                if self.parent_request_is_active() {
                    self.rewind_escape_at = Some(received_at);
                    self.begin_agent_turn_cancel().await;
                } else {
                    self.stream_control = StreamControl::Idle;
                    return Ok(());
                }
            }
            state @ (StreamControl::Cancelling(_) | StreamControl::Cancelled(_))
                if self.rewind_escape_at.is_none() =>
            {
                self.stream_control = state;
            }
            StreamControl::Cancelling(target) | StreamControl::Cancelled(target) => {
                self.rewind_escape_at = None;
                self.request_stream_rewind(target).await;
            }
            StreamControl::RewindPending(target) => {
                self.stream_control = StreamControl::RewindPending(target);
            }
            StreamControl::Rewinding(target) => {
                self.stream_control = StreamControl::Rewinding(target);
            }
        }
        Ok(())
    }

    async fn begin_agent_turn_cancel(&mut self) {
        let target = self.capture_stream_rewind_target().await;
        self.stream_control = StreamControl::Cancelling(target);
        self.cancel_pending_follow_ups().await;

        if let Err(error) = self.controller().cancel_from_user().await {
            self.state.push_system(error);
        }
        self.state.end_parent_agent_execution();
        self.state.cancel_stream();
    }

    async fn request_stream_rewind(&mut self, target: StreamRewindTarget) {
        self.cancel_pending_follow_ups().await;
        self.stream_control = StreamControl::RewindPending(target);
        if self.controller().is_busy() {
            self.state.end_parent_agent_execution();

            self.controller().cancel();
            self.state.cancel_stream();
        } else {
            self.continue_stream_rewind_after_cancel();
        }
    }

    pub(super) fn continue_stream_rewind_after_cancel(&mut self) -> bool {
        if self.controller().is_busy() {
            return false;
        }
        let Some(target) = self.stream_control.take_rewind_pending() else {
            return false;
        };
        match target {
            StreamRewindTarget::Tree {
                selected_entry_id,
                from,
                prompt,
            } => {
                let request = TreeNavigationRequest {
                    target: TreeNavigationTarget::ActiveRun(selected_entry_id.clone()),
                    from: Some(from.clone()),
                    summary: TreeSummaryMode::None,
                };
                if let Err(error) = self.controller().navigate_tree(request) {
                    self.stream_control = StreamControl::Idle;
                    self.state.fail_stream(error.clone());
                    return true;
                }
                self.state.view.overlay = Overlay::None;
                self.stream_control = StreamControl::Rewinding(StreamRewindTarget::Tree {
                    selected_entry_id,
                    from,
                    prompt,
                });
                self.state.begin_tree_navigation();
            }
            StreamRewindTarget::PromptOnly { prompt } => {
                self.stream_control = StreamControl::Idle;
                self.state.finish_prompt_only_stream_rewind(&prompt);
                self.state.restore_prompt_text(&prompt);
            }
        }
        true
    }

    pub(super) fn finish_agent_turn_cancel(&mut self) -> bool {
        if !matches!(self.stream_control, StreamControl::Cancelling(_)) {
            return false;
        }
        self.state.abort_stream();
        self.mark_agent_turn_cancelled();
        true
    }

    pub(super) fn mark_agent_turn_cancelled(&mut self) {
        self.stream_control.mark_cancelled_if_cancelling();
    }

    pub(super) fn take_stream_rewind_prompt(&mut self) -> Option<String> {
        self.stream_control
            .take_rewinding()
            .map(|target| target.prompt().to_string())
    }

    pub(crate) async fn run(mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        self.controller().mcp.start_connecting();
        let result = tokio::select! {
            biased;
            signal = tokio::signal::ctrl_c() => signal.map_err(Into::into),
            result = async {
                // The initial controller is opened with its resolved model before terminal entry.
                self.run_loop(terminal).await
            } => result,
        };
        // Restore the user's terminal before cleanup, but still join accepted work so plan
        // persistence and newly opened attachments settle under their existing owners.
        let restore = terminal.restore().map_err(color_eyre::eyre::Error::from);
        if let Some(pending) = self.pending_transition.take() {
            let _ = pending.task.await;
        }
        if let Some(task) = self.catalog_refresh.take() {
            task.cancellation.cancel();
            let _ = task.handle.await;
        }
        self.model_work.drain().await;
        self.drain_stats_tasks().await;
        self.drain_sessions_tasks().await;
        self.drain_extension_tasks().await;
        self.drain_follow_up_submissions().await;
        self.controller().detach_tui().await;
        let shutdown = self
            .attachment
            .release()
            .await
            .map_err(color_eyre::eyre::Error::msg);
        match (result, restore, shutdown) {
            (Err(error), _, _) | (Ok(()), Err(error), _) => Err(error),
            (Ok(()), Ok(()), result) => result,
        }
    }

    async fn run_loop(&mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        let mut schedule = frame_schedule::FrameSchedule::default();
        let mut tui_changes = self.tui_broker().subscribe();
        let mut last_render_at = None;
        self.refresh_git_branch_if_due();
        while !self.state.view.should_quit {
            self.cancel_closed_overlay_queries();
            rebind_tui_changes(self.tui_broker(), &mut tui_changes);
            self.refresh_command_availability();
            let now = Instant::now();
            if schedule.take_due(now) {
                self.refresh_scheduled_state();
            }
            if self.resize_redraw.take_due(now) {
                self.state.request_redraw();
            }
            if self.state.view.dirty && !self.resize_redraw.blocks_draw() {
                if self.render_allowed(last_render_at) {
                    terminal.draw(self)?;
                    self.state.mark_clean();
                    let rendered_at = Instant::now();
                    last_render_at = Some(rendered_at);
                    self.resize_redraw.mark_rendered(rendered_at);
                } else if let Some(last) = last_render_at {
                    schedule.request(last + VISUAL_FRAME_INTERVAL);
                }
            }
            self.schedule_visual_deadline(&mut schedule);

            tokio::select! {
                biased;
                event = self.events.next() => self.handle_event(event?).await?,
                changed = tui_changes.changed() => {
                    if changed.is_ok() {
                        self.sync_tui_composer();
                        self.state.request_redraw();
                    }
                }
                () = frame_schedule::wait_until(schedule.deadline()) => {},
                update = self.updates.recv() => self.handle_session_update(update).await,
            }
        }
        Ok(())
    }

    fn schedule_visual_deadline(&self, schedule: &mut frame_schedule::FrameSchedule) {
        let now = Instant::now();
        if let Some(deadline) = self.retained_terminals.next_refresh(now) {
            schedule.request(deadline);
        }
        if self
            .state
            .view
            .text_selection
            .autoscroll_direction()
            .is_some()
            || self.state.active_thinking_animation_tick().is_some()
            || self.subagent_animation_active
            || self.tui_broker().has_visible_progress()
            || self.state.view.pending_tool_animation_visible
        {
            schedule.request(now + VISUAL_FRAME_INTERVAL);
        } else if self.state.view.is_streaming || self.is_compressing_context() {
            schedule.request(now + STREAMING_STATUS_INTERVAL);
        } else if self.subagents.has_active_work() {
            schedule.request(now + HIDDEN_SUBAGENT_POLL_INTERVAL);
        }
        if let Some(deadline) = self.resize_redraw.deadline() {
            schedule.request(deadline);
        }

        if !self.git_branch_refresh_in_flight {
            schedule.request(
                self.last_git_branch_refresh
                    .map_or(now, |last| last + GIT_BRANCH_REFRESH_INTERVAL),
            );
        }
    }

    fn render_allowed(&self, last_render_at: Option<Instant>) -> bool {
        if !self.controller().is_busy() && !self.state.view.is_streaming {
            return true;
        }
        last_render_at.is_none_or(|last| last.elapsed() >= VISUAL_FRAME_INTERVAL)
    }

    async fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            // Input and app events redraw by default: a handler never has to
            // remember to, and an unchanged frame costs little.
            Event::Terminal(event, received_at) => match event {
                ratatui::termina::Event::Key(key_event) if should_handle_key_event(key_event) => {
                    self.handle_key_events_at(key_event, received_at).await?;
                    self.state.request_redraw();
                }
                ratatui::termina::Event::Paste(text) => {
                    self.handle_paste(&text).await;
                    self.state.request_redraw();
                }
                ratatui::termina::Event::Mouse(mouse_event) => {
                    let moved = matches!(
                        mouse_event.kind,
                        ratatui::termina::event::MouseEventKind::Moved
                    );
                    self.handle_mouse_event(mouse_event, received_at).await;
                    if !moved {
                        self.state.request_redraw();
                    }
                }
                ratatui::termina::Event::WindowResized(_)
                    if self.resize_redraw.request(Instant::now()) =>
                {
                    self.state.request_redraw();
                }
                _ => {}
            },
            Event::App(app_event) => {
                self.handle_app_event(app_event).await?;
                self.state.request_redraw();
            }
        }
        self.restore_failed_follow_up();
        self.sync_tui_composer();
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "central app event dispatcher is clearer as one exhaustive match"
    )]
    async fn handle_app_event(&mut self, app_event: AppEvent) -> color_eyre::Result<()> {
        match app_event {
            AppEvent::TransitionFinished { id, result } => self.finish_transition(id, *result),
            AppEvent::SessionCleanupFailed(error) => self
                .state
                .push_system(format!("Session cleanup failed: {error}")),

            AppEvent::HumanCommandFinished {
                id,
                session,
                result,
            } => {
                self.finish_human_command(&id, &session, result);
            }
            AppEvent::FollowUpSubmissionFinished { id, result } => {
                self.finish_follow_up_submission(&id, result).await;
            }
            AppEvent::SubmitInput(prompt) => {
                self.disarm_quit();
                self.submit_prompt(prompt).await;
            }

            AppEvent::ClipboardPasteFinished { request_id, result } => {
                self.handle_clipboard_paste_finished(request_id, result);
            }
            AppEvent::PlanArtifactChanged { generation, path } => {
                self.handle_plan_artifact_changed(generation, &path);
            }
            AppEvent::PlanArtifactWatchFailed {
                generation,
                path,
                message,
            } => {
                self.handle_plan_artifact_watch_failed(generation, &path, &message);
            }
            AppEvent::GitBranchResolved { branch } => {
                self.git_branch_refresh_in_flight = false;
                if self.git_branch != branch {
                    self.git_branch = branch;
                    self.state.request_redraw();
                }
            }

            AppEvent::MentionSearchUpdated => {
                if let Some(snapshot) = self
                    .mention_file_search
                    .as_ref()
                    .and_then(FileReferenceSearchSession::drain_latest)
                {
                    self.state.mentions.update_snapshot(snapshot);
                    self.state.request_redraw();
                }
            }
            AppEvent::ComposerCompletionsFinished {
                request_id,
                session_id,
                revision,
                result,
            } => {
                self.handle_composer_completions_finished(
                    request_id,
                    &session_id,
                    revision,
                    result,
                );
            }

            AppEvent::SessionsLoaded { request_id, result } => {
                self.handle_sessions_loaded(request_id, result).await;
            }

            AppEvent::ExtensionsFinished {
                request_id,
                session_id,
                result,
            } => {
                self.handle_extensions_finished(request_id, &session_id, *result)
                    .await;
            }
            AppEvent::StatsLoaded {
                request_id,
                session_id,
                result,
            } => {
                self.handle_stats_loaded(request_id, &session_id, *result)
                    .await;
            }
            AppEvent::ChatGptOAuthDeviceCodeStarted { request_id, info } => {
                self.handle_chatgpt_oauth_device_code_started(request_id, info);
            }
            AppEvent::ChatGptOAuthFinished { request_id, result } => {
                self.handle_chatgpt_oauth_finished(request_id, result);
            }

            AppEvent::LoginModelsFetched { request_id, result } => {
                self.handle_login_models_fetched(request_id, result);
            }
            AppEvent::ProviderRefreshPlanned {
                request_id,
                forced,
                drafts,
            } => {
                self.handle_provider_refresh_planned(request_id, forced, drafts);
            }
            AppEvent::ProviderModelsRefreshed {
                request_id,
                results,
            } => {
                self.handle_provider_models_refreshed(request_id, results);
            }

            AppEvent::ModelsDevCatalogRefreshed { result } => {
                self.handle_models_dev_catalog_refreshed(result);
            }
            AppEvent::ProviderReachabilityResolved {
                generation,
                provider,
                reachable,
            } => {
                self.handle_provider_reachability_resolved(generation, &provider, reachable);
            }
            AppEvent::TreeSnapshotLoaded {
                request_id,
                session_id,
                result,
            } => {
                self.handle_tree_snapshot_loaded(request_id, &session_id, result);
            }
            AppEvent::TreeForkFinished {
                request_id,
                source_session_id,
                result,
            } => {
                self.handle_tree_fork_finished(request_id, &source_session_id, *result)
                    .await?;
            }
            AppEvent::NewSession => {
                self.disarm_quit();
                self.start_new_session();
            }
            AppEvent::OpenTree => {
                self.disarm_quit();
                self.open_tree();
            }
            AppEvent::Cancel => {
                self.handle_cancel_app_event().await?;
            }
            AppEvent::Quit => {
                self.cancel_pending_compression();
                self.cancel_pending_tree_fork_for_transition();
                self.state.quit();
            }
        }
        Ok(())
    }

    async fn handle_cancel_app_event(&mut self) -> color_eyre::Result<()> {
        if !self.pending_human_commands.is_empty() {
            for pending in self.pending_human_commands.values() {
                pending.cancellation.cancel();
            }
            return Ok(());
        }
        self.disarm_quit();
        if self.pending_compression.is_some() {
            self.cancel_pending_compression();
        } else if self.parent_request_is_active() {
            self.handle_agent_turn_cancel_app_event().await;
        } else {
            self.controller().cancel();
            self.state.cancel_stream();
        }
        Ok(())
    }

    async fn handle_agent_turn_cancel_app_event(&mut self) {
        self.clear_stream_control();
        self.cancel_pending_follow_ups().await;

        let _ = self.controller().cancel_from_user().await;
        self.state.end_parent_agent_execution();
        self.state.cancel_stream();
    }

    pub(super) fn cancel_pending_compression(&mut self) {
        if let Some(pending) = self.pending_compression.take() {
            pending.cancellation.cancel();
        }
    }

    pub(crate) fn is_compressing_context(&self) -> bool {
        self.pending_compression.is_some()
    }

    pub(crate) fn compression_elapsed(&self) -> Option<Duration> {
        self.pending_compression
            .as_ref()
            .map(|pending| pending.started_at.elapsed())
    }

    pub(crate) fn has_active_goal(&self) -> bool {
        self.goal_record()
            .is_some_and(|record| !record.phase.is_terminal())
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.session
            .goal
            .as_ref()
            .and_then(|goal| goal.controller.snapshot())
    }

    pub(crate) fn goal_timing(&self) -> Option<crate::goal::GoalTiming> {
        let record = self.goal_record()?;
        if record.phase != mimir_types::GoalPhase::Active {
            return None;
        }
        self.session
            .goal_window
            .as_ref()
            .map(mimir_agent::ExecutionWindow::remaining)
            .map(crate::goal::GoalTiming::Remaining)
            .or_else(|| {
                (self.session.stream_goal.as_ref() == Some(&record.id)
                    && self.state.view.is_streaming)
                    .then(|| self.state.stream_elapsed())
                    .flatten()
                    .map(crate::goal::GoalTiming::Elapsed)
            })
    }

    pub(crate) const fn goal_view(&self) -> Option<&crate::goal::GoalViewState> {
        self.goal_view.as_ref()
    }

    pub(crate) fn goal_view_mut(&mut self) -> Option<&mut crate::goal::GoalViewState> {
        self.goal_view.as_mut()
    }

    pub(crate) fn open_goal_view(&mut self, record: mimir_types::GoalRecord) {
        self.goal_view = Some(crate::goal::GoalViewState::new(record));
    }

    pub(crate) fn close_goal_view(&mut self) {
        self.goal_view = None;
        self.state.request_redraw();
    }

    fn cancel_closed_overlay_queries(&mut self) {
        if !matches!(self.state.view.overlay, Overlay::Stats(_)) {
            self.cancel_stats();
        }
        if !matches!(self.state.view.overlay, Overlay::Sessions(_)) {
            self.cancel_sessions();
        }
        if !matches!(self.state.view.overlay, Overlay::Model(_)) {
            self.model_work.close_dialog();
        }
    }

    pub(super) fn next_background_request_id(&mut self) -> u64 {
        self.next_background_request_id = self.next_background_request_id.saturating_add(1);
        self.next_background_request_id
    }

    fn tui_commands_busy(&self) -> bool {
        self.controller().is_busy() || self.state.view.is_streaming
    }

    fn refresh_command_availability(&mut self) {
        let busy = self.tui_commands_busy();
        let mut changed = false;
        if let Overlay::Commands(menu) | Overlay::CommandMenu(menu) = &mut self.state.view.overlay {
            changed |= menu.set_busy(busy);
        }
        if let Some(menu) = &mut self.state.view.command_palette_return {
            changed |= menu.set_busy(busy);
        }
        if changed {
            self.state.request_redraw();
        }
    }

    fn open_commands(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay =
            Overlay::Commands(Box::new(crate::commands::CommandPalette::dialog(
                self.controller()
                    .command_snapshot()
                    .expect("attached TUI session is active"),
            )));
        self.refresh_command_availability();
    }

    /// F2 and `/warnings` open the warnings view in place of the composer; F2
    /// closes it again.
    fn toggle_warnings(&mut self) {
        self.state.view.overlay = if matches!(self.state.view.overlay, Overlay::Warnings(_)) {
            Overlay::None
        } else {
            Overlay::Warnings(Box::new(crate::state::WarningsOverlay::new(
                self.state.view.warnings.clone(),
            )))
        };
    }

    fn open_command_menu(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay =
            Overlay::CommandMenu(Box::new(crate::commands::CommandPalette::inline(
                self.controller()
                    .command_snapshot()
                    .expect("attached TUI session is active"),
            )));
        self.refresh_command_availability();
    }

    fn refresh_scheduled_state(&mut self) {
        self.refresh_retained_terminals(false);
        self.refresh_git_branch_if_due();
        self.subagent_animation_active = self.refresh_inline_subagents();
        self.refresh_agents_overlay();
        self.tick_streaming_status();
        self.tick_selection_autoscroll();
        if self.state.view.pending_tool_animation_visible
            || self.tui_broker().has_visible_progress()
        {
            self.state.request_redraw();
        }
    }

    fn refresh_inline_subagents(&mut self) -> bool {
        self.refresh_subagent_waiting();
        let (snapshots, widget_visibility) =
            crate::ui::subagents::tick_snapshots(self, self.state.view.root_area);
        for snapshot in snapshots {
            let shown_in_widget = widget_visibility.shows(&snapshot.id);
            let outcome = (snapshot.status.is_terminal() && !snapshot.background)
                .then(|| self.subagents.outcome(&snapshot.id).ok().flatten())
                .flatten();
            let terminal_output = outcome
                .as_ref()
                .and_then(|outcome| outcome.result.as_deref().or(outcome.error.as_deref()));
            let output = crate::ui::subagents::inline_progress(&snapshot, terminal_output);
            let animation_owner =
                if snapshot.status == crate::subagents::runs::SubagentRunStatus::Running {
                    if shown_in_widget {
                        crate::state::SubagentAnimationOwner::Widget
                    } else {
                        crate::state::SubagentAnimationOwner::Inline
                    }
                } else {
                    crate::state::SubagentAnimationOwner::None
                };
            self.state.update_live_subagent(
                snapshot.parent_invocation_id.as_deref(),
                &output,
                &snapshot.presentation(),
                animation_owner,
            );
        }
        if widget_visibility.animation_active {
            self.state.request_redraw();
        }
        widget_visibility.animation_active
    }

    fn tick_streaming_status(&mut self) {
        if self.state.view.is_streaming || self.is_compressing_context() {
            self.state.request_redraw();
        }
    }

    fn refresh_git_branch_if_due(&mut self) {
        if self.git_branch_refresh_in_flight {
            return;
        }

        let now = Instant::now();
        if self
            .last_git_branch_refresh
            .is_some_and(|last| now.duration_since(last) < GIT_BRANCH_REFRESH_INTERVAL)
        {
            return;
        }

        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        self.git_branch_refresh_in_flight = true;
        self.last_git_branch_refresh = Some(now);
        let cwd = self.session.config.cwd.clone();
        let sender = self.events.sender();
        handle.spawn(async move {
            let branch = mimir_tools::tool_primitives::git::current_branch(&cwd).await;
            let _ = sender.send(Event::App(AppEvent::GitBranchResolved { branch }));
        });
    }
}

fn should_handle_key_event(key_event: KeyEvent) -> bool {
    match key_event.kind {
        KeyEventKind::Press => true,
        KeyEventKind::Repeat => repeated_key_edits_text(key_event),
        KeyEventKind::Release => false,
    }
}

fn repeated_key_edits_text(key_event: KeyEvent) -> bool {
    if key_event.modifiers.contains(KeyModifiers::CONTROL) {
        return false;
    }

    matches!(
        key_event.code,
        KeyCode::Char(_)
            | KeyCode::Backspace
            | KeyCode::Delete
            | KeyCode::Left
            | KeyCode::Right
            | KeyCode::Up
            | KeyCode::Down
            | KeyCode::Home
            | KeyCode::End
    )
}
fn rebind_tui_changes(
    broker: &mimir_plugin::TuiBrokerService,
    receiver: &mut tokio::sync::watch::Receiver<u64>,
) {
    let current = broker.subscribe();
    if !receiver.same_channel(&current) {
        *receiver = current;
    }
}

#[cfg(test)]
impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}
