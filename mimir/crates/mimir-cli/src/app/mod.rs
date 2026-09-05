mod agent_event;
pub mod events;

mod frame_schedule;
mod input;
mod model_flow;
mod plan_flow;
mod plan_watcher;
mod prompt_flow;
mod session_flow;

mod shell_flow;
mod stats_flow;
#[cfg(test)]
mod tests;
mod ui_action;

use crate::app::events::{AppEvent, Event, EventHandler, RebuiltAgent};
use crate::app::plan_watcher::PlanArtifactWatcher;
use crate::file_reference::FileReferenceSearchSession;
use crate::llm::connection::Connection;
#[cfg(test)]
use crate::session::SessionConfig;
use crate::state::{AppState, Overlay};
#[cfg(test)]
use crate::ui::theme;

use crate::ui::terminal::TerminalHost;

use mimir_agent::{
    TreeNavigationRequest, TreeNavigationTarget, TreeSummaryMode, events::SessionEvent,
};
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

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// Visual redraws are capped at 60 FPS.
pub(crate) const VISUAL_FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

const STREAMING_STATUS_INTERVAL: Duration = Duration::from_millis(100);

const HIDDEN_SUBAGENT_POLL_INTERVAL: Duration = Duration::from_secs(1);
const GIT_BRANCH_REFRESH_INTERVAL: Duration = Duration::from_secs(2);
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";
const PLAN_FORMAT_STATUS: &str = "Plan needs submit";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StartupSplashInfo {
    cwd: PathBuf,
    context_labels: Vec<String>,
    skill_names: Vec<String>,
    mcp_server_names: Vec<String>,
}

impl StartupSplashInfo {
    pub(crate) fn new(
        cwd: PathBuf,
        context_labels: Vec<String>,
        skill_names: Vec<String>,
        mut mcp_server_names: Vec<String>,
    ) -> Self {
        mcp_server_names.sort_unstable();
        mcp_server_names.dedup();
        Self {
            cwd,
            context_labels,
            skill_names,
            mcp_server_names,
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

    fn set_mcp_server_names(&mut self, names: impl IntoIterator<Item = String>) {
        self.mcp_server_names = names.into_iter().collect();
        self.mcp_server_names.sort_unstable();
        self.mcp_server_names.dedup();
    }
}

fn startup_splash_info(host: &crate::runtime::SessionHost) -> StartupSplashInfo {
    let mut skill_names = crate::skills::skill_metas(&host.prompt_context_snapshot())
        .into_iter()
        .map(|skill| skill.name)
        .collect::<Vec<_>>();
    skill_names.sort_unstable();
    skill_names.dedup();
    StartupSplashInfo::new(
        host.session_config.cwd.clone(),
        startup_context_labels(&host.session_config.cwd),
        skill_names,
        host.mcp.configured_names().into_iter().collect(),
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

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub(crate) struct App {
    pub state: AppState,
    host: crate::runtime::SessionHost,
    startup_splash: StartupSplashInfo,
    config_store: crate::runtime::RuntimeHost,
    plan_watcher: PlanArtifactWatcher,
    provider_credentials: HashMap<String, mimir_provider::registry::ProviderCredential>,
    git_branch: Option<String>,
    git_branch_refresh_in_flight: bool,
    last_git_branch_refresh: Option<Instant>,
    mention_file_search: Option<FileReferenceSearchSession>,
    active_agent_turn_interruption: AgentTurnInterruption,

    pending_turn_input_echo: Option<crate::state::TextPart>,
    pending_subagent_completions: Vec<String>,
    subagent_wait_eligible: bool,
    pending_retired_follow_up_cancellations:
        HashMap<(String, String), crate::session::QueuedFollowUp>,
    subagent_animation_active: bool,

    goal_view: Option<crate::goal::GoalViewState>,

    resize_redraw: frame_schedule::ResizeRedraw,

    stream_control: StreamControl,
    pub events: EventHandler,
    quit_armed: bool,
    next_background_request_id: u64,
    pending_sessions_request: Option<u64>,

    pending_stats_request: Option<u64>,
    pending_agent_rebuild: Option<AgentRebuildState>,
    pending_session_resume: Option<PendingSessionResume>,
    pending_shell_command: Option<PendingShellCommand>,
    pending_mcp_command: Option<PendingMcpCommand>,

    pending_compression: Option<PendingCompression>,

    pending_clipboard_paste: Option<u64>,

    pending_chatgpt_oauth: Option<ChatGptOAuthRequest>,

    pending_tree_fork: Option<PendingTreeFork>,

    catalog_refresh: Option<CatalogRefreshTask>,
}

#[derive(Debug)]
enum AgentRebuildState {
    Scheduled(u64),
    Running(u64),
    Ready(Box<Result<RebuiltAgent, String>>),
}

#[derive(Debug)]
struct PendingShellCommand {
    request_id: u64,
    command: String,
}
#[derive(Debug)]
struct PendingMcpCommand {
    request_id: u64,
    session_id: String,
}
#[derive(Debug)]
struct PendingCompression {
    request_id: u64,
    session_id: String,
    cancellation: CancellationToken,
    started_at: Instant,
}

#[derive(Debug)]
struct PendingSessionResume {
    request_id: u64,
    target_session_id: String,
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
        if let Self::Cancelling(target) = std::mem::take(self) {
            *self = Self::Cancelled(target);
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AgentTurnInterruption {
    None,
    LiveSteering,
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
        self.host.session_config.subagents.widget_mode = mode;
    }

    #[cfg(test)]
    pub(crate) fn replace_subagents_for_test(
        &mut self,
        subagents: crate::subagents::runs::SubagentRuns,
    ) {
        self.host.subagents = subagents;
    }

    #[cfg(test)]
    pub(crate) fn set_compressing_context_for_test(&mut self) {
        self.pending_compression = Some(PendingCompression {
            request_id: 1,
            session_id: self.host.session_config.id.clone(),
            cancellation: CancellationToken::new(),
            started_at: Instant::now(),
        });
    }

    pub(crate) fn new_with_host(
        events: EventHandler,
        host: crate::runtime::SessionHost,
        runtime: crate::runtime::RuntimeHost,
        mut warnings: Vec<String>,
    ) -> Self {
        let (provider_credentials, auth_warnings) = runtime.config_store().load_auth();
        warnings.extend(auth_warnings);
        let startup_splash = startup_splash_info(&host);
        let mut app = Self {
            state: AppState::for_session(&host.session_config.id),
            host,
            startup_splash,
            config_store: runtime,
            plan_watcher: PlanArtifactWatcher::default(),
            provider_credentials,
            git_branch: None,
            git_branch_refresh_in_flight: false,
            last_git_branch_refresh: None,
            mention_file_search: None,
            active_agent_turn_interruption: AgentTurnInterruption::None,

            pending_turn_input_echo: None,
            pending_subagent_completions: Vec::new(),
            subagent_wait_eligible: false,
            pending_retired_follow_up_cancellations: HashMap::new(),
            subagent_animation_active: false,
            goal_view: None,
            resize_redraw: frame_schedule::ResizeRedraw::default(),
            stream_control: StreamControl::Idle,
            events,
            quit_armed: false,
            next_background_request_id: 0,
            pending_sessions_request: None,
            pending_stats_request: None,
            pending_agent_rebuild: None,
            pending_session_resume: None,
            pending_shell_command: None,
            pending_mcp_command: None,
            pending_compression: None,
            pending_clipboard_paste: None,
            pending_chatgpt_oauth: None,
            pending_tree_fork: None,
            catalog_refresh: None,
        };
        app.show_startup_warnings(warnings);
        app
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let session_config = SessionConfig::with_id(cwd, mimir_memory::new_session_id());
        Self::new_with_session_config(events, session_config)
    }

    #[cfg(test)]
    pub(crate) fn new_with_session_config(
        events: EventHandler,
        mut session_config: SessionConfig,
    ) -> Self {
        let _ = Self::apply_configured_theme(&mut session_config);
        let event_sender = events.sender();
        let host = crate::runtime::SessionHost::for_test(session_config, move |completion| {
            let _ = event_sender.send(crate::app::events::Event::App(
                AppEvent::SubagentCompleted {
                    session_id: completion.session_id,
                    run_id: completion.run_id,
                },
            ));
        });
        Self::new_with_host(
            events,
            host,
            crate::runtime::RuntimeHost::new(crate::config::ConfigStore::for_test()),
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

    pub(super) fn trusted_project_overrides_default_model(
        &self,
        provider_id: &str,
        model: &str,
    ) -> bool {
        if !self.host.session_config.project_trusted {
            return false;
        }
        let (settings, _) = self.config_store.config_store().load_settings_with_project(
            &self.host.session_config.cwd,
            self.host.session_config.project_trusted,
        );
        settings.default_provider.as_deref() != Some(provider_id)
            || settings.default_model.as_deref() != Some(model)
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "startup consumes the collected warning batch after presenting it"
    )]
    fn show_startup_warnings(&mut self, warnings: Vec<String>) {
        if warnings.is_empty() {
            return;
        }
        self.state
            .push_system(format!("Startup diagnostics:\n• {}", warnings.join("\n• ")));
        self.state
            .set_status(format!("{} startup diagnostic(s)", warnings.len()));
    }

    pub(super) fn refresh_plan_status(&mut self) {
        if self.state.plan.review_is_pending() {
            self.state.set_status("Plan review");
        } else if self.state.plan.is_view_open() {
            self.state.set_status("Plan view");
        } else {
            self.state.set_status("Ready");
        }
    }

    pub(crate) fn startup_splash_info(&self) -> &StartupSplashInfo {
        &self.startup_splash
    }

    pub(crate) fn session_id(&self) -> &str {
        &self.host.session_config.id
    }

    pub(crate) fn subagents(&self) -> &crate::subagents::runs::SubagentRuns {
        &self.host.subagents
    }

    pub(crate) fn tui_broker(&self) -> &mimir_plugin::TuiBrokerService {
        self.host
            .tui_broker()
            .expect("the TUI application has a TUI Broker")
    }

    pub(crate) fn footer_model_name(&self) -> Option<&str> {
        self.host.connected_provider.as_ref().map(Connection::model)
    }

    pub(crate) fn footer_thinking_effort_label(&self) -> &'static str {
        if self.host.connected_model_supports_thinking {
            self.host.session_config.thinking_effort.as_str()
        } else {
            "off"
        }
    }

    pub(crate) fn footer_git_branch(&self) -> Option<&str> {
        self.git_branch.as_deref()
    }

    pub(crate) fn subagent_widget_mode(&self) -> crate::config::AgentWidgetMode {
        self.host.session_config.subagents.widget_mode
    }

    #[cfg(test)]
    pub(crate) fn set_footer_model_for_test(
        &mut self,
        connection: Connection,
        supports_thinking: bool,
    ) {
        self.set_connected_provider(connection, supports_thinking);
    }

    #[cfg(test)]
    pub(crate) fn set_footer_git_branch_for_test(&mut self, branch: Option<String>) {
        self.git_branch = branch;
    }

    pub(super) fn stream_escape_is_available(&self) -> bool {
        self.stream_control.accepts_rewind_escape()
            || self.host.session.active_stream_kind()
                == Some(crate::session::ActiveStreamKind::AgentTurn)
    }

    fn stream_control_blocks_idle_work(&self) -> bool {
        self.stream_control.blocks_idle_work()
    }

    fn clear_stream_control(&mut self) {
        self.stream_control = StreamControl::Idle;
    }

    async fn capture_stream_rewind_target(&mut self) -> StreamRewindTarget {
        let prompt = self
            .host
            .session
            .last_prompt()
            .unwrap_or_default()
            .to_string();
        self.host
            .session
            .active_leaf_target()
            .await
            .map(|active_leaf| StreamRewindTarget::from_active_leaf(active_leaf, prompt.clone()))
            .unwrap_or(StreamRewindTarget::PromptOnly { prompt })
    }

    pub(super) async fn handle_stream_escape(&mut self) -> color_eyre::Result<()> {
        self.disarm_quit();
        match std::mem::take(&mut self.stream_control) {
            StreamControl::Idle => {
                if self.host.session.active_stream_kind()
                    == Some(crate::session::ActiveStreamKind::AgentTurn)
                {
                    self.begin_agent_turn_cancel().await;
                } else {
                    self.stream_control = StreamControl::Idle;
                    return Ok(());
                }
            }
            StreamControl::Cancelling(target) | StreamControl::Cancelled(target) => {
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

        if let Some(goal_id) = self.host.session.active_goal_id().cloned() {
            self.host.subagents.settle_goal(&goal_id);
        } else {
            self.host.subagents.stop_all();
        }
        self.state.end_parent_agent_execution();

        self.host.session.cancel();
        self.state.cancel_stream();
    }

    async fn request_stream_rewind(&mut self, target: StreamRewindTarget) {
        self.cancel_pending_follow_ups().await;
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        self.stream_control = StreamControl::RewindPending(target);
        if self.host.session.is_streaming() {
            self.state.end_parent_agent_execution();

            self.host.session.hard_cancel_active_stream();
            self.state.cancel_stream();
            self.state.set_status("Rewinding stream");
        } else {
            self.continue_stream_rewind_after_cancel();
        }
    }

    pub(super) fn continue_stream_rewind_after_cancel(&mut self) -> bool {
        let Some(target) = self.stream_control.take_rewind_pending() else {
            return false;
        };
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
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
                if let Err(error) = self.host.session.navigate_tree(request) {
                    self.stream_control = StreamControl::Idle;
                    self.state.fail_stream(error.to_string());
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
                self.state.set_status("Stream rewound");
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
        self.host.mcp.start_connecting();
        let result = self.run_loop(terminal).await;
        if let Some(task) = self.catalog_refresh.take() {
            task.cancellation.cancel();
            let _ = task.handle.await;
        }
        let shutdown = self.config_store.close_session(&mut self.host).await;
        if shutdown.completed() {
            result
        } else {
            let cleanup_error = color_eyre::eyre::eyre!(
                "TUI runtime cleanup did not settle: parent={:?}, subagents_settled={}, mcp_settled={}",
                shutdown.parent,
                shutdown.subagents_settled,
                shutdown.mcp_settled
            );
            match result {
                Ok(()) => Err(cleanup_error),
                Err(error) => Err(error.wrap_err(cleanup_error.to_string())),
            }
        }
    }

    async fn run_loop(&mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        let mut schedule = frame_schedule::FrameSchedule::default();
        let mut tui_changes = self.tui_broker().subscribe();
        let mut last_render_at = None;
        self.refresh_git_branch_if_due();
        while !self.state.view.should_quit {
            rebind_tui_changes(self.tui_broker(), &mut tui_changes);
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

            if self.host.session.is_streaming() {
                match self
                    .next_streaming_action(schedule.deadline(), &mut tui_changes)
                    .await?
                {
                    StreamingAction::Deadline => {}
                    StreamingAction::TuiChanged => self.state.request_redraw(),
                    StreamingAction::Event(event) => self.handle_event(*event).await?,
                    StreamingAction::Agent { kind, events } => {
                        for event in events {
                            self.handle_agent_event_for_stream(kind, event.map(|event| *event))
                                .await;
                        }
                        self.finish_stream_action();
                    }
                }
            } else {
                tokio::select! {
                    event = self.events.next() => self.handle_event(event?).await?,
                    changed = tui_changes.changed() => {
                        if changed.is_ok() {
                            self.state.request_redraw();
                        }
                    }
                    () = frame_schedule::wait_until(schedule.deadline()) => {}
                }
            }
        }
        Ok(())
    }

    fn finish_stream_action(&mut self) {
        if !self.state.view.is_streaming {
            self.flush_pending_agent_rebuild_if_idle();
        }
        if !self.state.view.is_streaming
            && !self.stream_control_blocks_idle_work()
            && self.pending_agent_rebuild.is_none()
        {
            self.start_next_follow_up_if_idle();
        }
    }

    fn schedule_visual_deadline(&self, schedule: &mut frame_schedule::FrameSchedule) {
        let now = Instant::now();
        if self
            .state
            .view
            .text_selection
            .autoscroll_direction()
            .is_some()
            || self.state.active_thinking_animation_tick().is_some()
            || self.subagent_animation_active
            || self.state.view.inline_subagent_animation_visible
        {
            schedule.request(now + VISUAL_FRAME_INTERVAL);
        } else if self.state.view.is_streaming || self.is_compressing_context() {
            schedule.request(now + STREAMING_STATUS_INTERVAL);
        } else if self.host.subagents.has_active_work() {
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
        if !self.host.session.is_streaming() && !self.state.view.is_streaming {
            return true;
        }
        last_render_at.is_none_or(|last| last.elapsed() >= VISUAL_FRAME_INTERVAL)
    }

    async fn next_streaming_action(
        &mut self,
        deadline: Option<Instant>,
        tui_changes: &mut tokio::sync::watch::Receiver<u64>,
    ) -> color_eyre::Result<StreamingAction> {
        let stream_kind = self.host.session.active_stream_kind();
        let events = &mut self.events;
        let session = &mut self.host.session;
        tokio::select! {
            biased;
            event = events.next() => Ok(StreamingAction::Event(Box::new(event?))),
            changed = tui_changes.changed() => Ok(if changed.is_ok() {
                StreamingAction::TuiChanged
            } else {
                StreamingAction::Deadline
            }),
            () = frame_schedule::wait_until(deadline) => Ok(StreamingAction::Deadline),
            agent_event = session.next_event() => {
                let mut events = vec![agent_event.map(Box::new)];
                if events[0].as_deref().is_some_and(is_coalescible_stream_event) {
                    let started = Instant::now();
                    while events.len() < 64 && started.elapsed() < Duration::from_millis(2) {
                        match session.try_next_event() {
                            Ok(event) if is_coalescible_stream_event(&event) => {
                                events.push(Some(Box::new(event)));
                            }
                            Ok(event) => {
                                events.push(Some(Box::new(event)));
                                break;
                            }
                            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                                events.push(None);
                                break;
                            }
                        }
                    }
                }
                Ok(StreamingAction::Agent {
                    kind: stream_kind,
                    events: coalesce_shell_output_deltas(events),
                })
            },
        }
    }

    async fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            Event::Terminal(event) => match event {
                ratatui::termina::Event::Key(key_event) if should_handle_key_event(key_event) => {
                    self.handle_key_events(key_event).await?;
                }
                ratatui::termina::Event::Paste(text) => {
                    self.handle_paste(&text).await;
                }
                ratatui::termina::Event::Mouse(mouse_event) => {
                    self.handle_mouse_event(mouse_event).await;
                }
                ratatui::termina::Event::WindowResized(_)
                    if self.resize_redraw.request(Instant::now()) =>
                {
                    self.state.request_redraw();
                }
                _ => {}
            },
            Event::App(app_event) => self.handle_app_event(app_event).await?,
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "central app event dispatcher is clearer as one exhaustive match"
    )]
    async fn handle_app_event(&mut self, app_event: AppEvent) -> color_eyre::Result<()> {
        match app_event {
            AppEvent::SubmitInput(prompt) => {
                self.disarm_quit();
                self.submit_prompt(prompt).await;
            }

            AppEvent::ClipboardPasteFinished { request_id, result } => {
                self.handle_clipboard_paste_finished(request_id, result);
            }
            AppEvent::ShellCommandOutput { request_id, buffer } => {
                let bytes = buffer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .drain();
                if self
                    .pending_shell_command
                    .as_ref()
                    .is_some_and(|pending| pending.request_id == request_id)
                    && !bytes.is_empty()
                {
                    self.state.transcript.append_live_shell_output(&bytes);
                    self.state.request_redraw();
                }
            }

            AppEvent::ShellCommandFinished { request_id, result } => {
                self.handle_shell_command_finished(request_id, *result)
                    .await;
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
            AppEvent::SessionsLoaded { request_id, result } => {
                self.handle_sessions_loaded(request_id, result);
            }

            AppEvent::StatsLoaded { request_id, result } => {
                self.handle_stats_loaded(request_id, result);
            }
            AppEvent::FollowUpPromptPersisted {
                session_id,
                command_id,
                agent,
                result,
            } => {
                self.handle_follow_up_prompt_persisted(&session_id, &command_id, agent.0, result);
            }
            AppEvent::CompressionFinished {
                request_id,
                session_id,
                result,
            } => {
                self.handle_compression_finished(request_id, &session_id, result);
            }
            AppEvent::FollowUpPromptStatusPersisted {
                session_id,
                command_id,
                result,
            } => {
                self.handle_follow_up_status_persisted(&session_id, &command_id, result);
            }
            AppEvent::SessionResumed {
                request_id,
                session,
                result,
            } => {
                self.handle_session_resumed(request_id, &session, *result)
                    .await?;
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
            AppEvent::ProviderModelsRefreshed {
                request_id,
                results,
            } => {
                self.handle_provider_models_refreshed(request_id, results);
            }

            AppEvent::ModelsDevCatalogRefreshed { result } => {
                self.handle_models_dev_catalog_refreshed(result);
            }
            AppEvent::McpCommandFinished {
                request_id,
                session_id,
                action,
                reload_catalog,
                warnings,
                result,
            } => {
                self.handle_mcp_command_finished(
                    request_id,
                    &session_id,
                    action,
                    reload_catalog,
                    warnings,
                    result,
                );
            }
            AppEvent::ProviderReachabilityResolved {
                provider_id,
                reachable,
            } => {
                self.handle_provider_reachability_resolved(&provider_id, reachable);
            }
            AppEvent::AgentRebuildRequested { request_id } => {
                self.handle_agent_rebuild_requested(request_id);
            }
            AppEvent::AgentRebuilt { request_id, result } => {
                self.handle_agent_rebuilt(request_id, *result);
                if !self.host.session.is_streaming()
                    && !self.stream_control_blocks_idle_work()
                    && self.pending_agent_rebuild.is_none()
                {
                    self.start_next_follow_up_if_idle();
                }
            }

            AppEvent::SubagentCompleted { session_id, run_id } => {
                self.handle_subagent_completed(&session_id, &run_id);
            }
            AppEvent::StartSubagentFollowUp => self.start_next_follow_up_if_idle(),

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
                self.start_new_session().await?;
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
                self.host
                    .subagents
                    .reset(self.host.session_config.id.clone());
                self.state.quit();
            }
        }
        Ok(())
    }

    async fn handle_cancel_app_event(&mut self) -> color_eyre::Result<()> {
        self.disarm_quit();
        if self.pending_compression.is_some() {
            self.cancel_pending_compression();
            self.state.set_status("Compression cancelled");
        } else if self.host.session.active_stream_kind()
            == Some(crate::session::ActiveStreamKind::AgentTurn)
        {
            self.handle_agent_turn_cancel_app_event().await;
        } else if self.host.session.is_cancelling_stream() {
            self.clear_stream_control();
            self.cancel_pending_follow_ups().await;
            self.host.session.hard_cancel();
            self.active_agent_turn_interruption = AgentTurnInterruption::None;

            self.state.end_parent_agent_execution();
            self.state.abort_stream();
        } else {
            self.host.session.cancel();
            self.state.cancel_stream();
        }
        if !self.stream_control_blocks_idle_work() {
            self.flush_pending_agent_rebuild_if_idle();
        }
        Ok(())
    }

    async fn handle_agent_turn_cancel_app_event(&mut self) {
        self.clear_stream_control();
        self.cancel_pending_follow_ups().await;

        let stream_goal = self.host.session.active_stream_goal_id().cloned();
        let pause_error = if stream_goal.is_some() {
            self.host.session.pause_goal_for_manual_cancel().await.err()
        } else {
            None
        };

        if let Some(goal_id) = stream_goal {
            self.host.subagents.settle_goal(&goal_id);
        } else {
            self.host.subagents.stop_all();
        }
        self.host.session.hard_cancel();
        self.active_agent_turn_interruption = AgentTurnInterruption::None;

        self.state.end_parent_agent_execution();
        self.state.abort_stream();

        if let Some(error) = pause_error {
            self.state
                .set_status(format!("Goal pause could not be persisted: {error}"));
        }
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
        self.host.session.has_active_goal()
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.host.session.goal_record()
    }

    pub(crate) fn goal_timing(&self) -> Option<crate::goal::GoalTiming> {
        let record = self.host.session.goal_record()?;
        if !record.phase.is_running() {
            return None;
        }
        self.host
            .session
            .goal_remaining()
            .map(crate::goal::GoalTiming::Remaining)
            .or_else(|| {
                (self.host.session.active_stream_goal_id() == Some(&record.id)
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
        self.state.set_status("Goal view");
    }

    pub(crate) fn close_goal_view(&mut self) {
        self.goal_view = None;
        self.state.request_redraw();
    }

    pub(super) fn next_background_request_id(&mut self) -> u64 {
        self.next_background_request_id = self.next_background_request_id.saturating_add(1);
        self.next_background_request_id
    }

    fn open_commands(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay = Overlay::Commands(Box::new(
            crate::commands::CommandPalette::dialog(self.host.command_snapshot()),
        ));
        self.state.set_status("Commands");
    }

    fn open_command_menu(&mut self) {
        self.state.view.command_palette_return = None;
        self.state.view.overlay = Overlay::CommandMenu(Box::new(
            crate::commands::CommandPalette::inline(self.host.command_snapshot()),
        ));
        self.state.set_status("Commands");
    }

    fn refresh_scheduled_state(&mut self) {
        self.refresh_git_branch_if_due();
        self.subagent_animation_active = self.refresh_inline_subagents();
        self.refresh_agents_overlay();
        self.tick_streaming_status();
        self.tick_selection_autoscroll();
    }

    fn refresh_inline_subagents(&mut self) -> bool {
        self.refresh_subagent_waiting();
        let (snapshots, widget_visibility) =
            crate::ui::subagents::tick_snapshots(self, self.state.view.root_area);
        for snapshot in snapshots {
            let shown_in_widget = widget_visibility.shows(&snapshot.id);
            let outcome = (snapshot.status.is_terminal() && !snapshot.background)
                .then(|| self.host.subagents.outcome(&snapshot.id).ok().flatten())
                .flatten();
            let terminal_output = outcome
                .as_ref()
                .and_then(|outcome| outcome.result.as_deref().or(outcome.error.as_deref()));
            let output = crate::ui::subagents::inline_progress_with_terminal_output(
                &snapshot,
                shown_in_widget,
                terminal_output,
            );
            let animation_owner =
                if snapshot.status == crate::subagents::runs::SubagentStatus::Running {
                    if shown_in_widget {
                        crate::state::SubagentAnimationOwner::Widget
                    } else {
                        crate::state::SubagentAnimationOwner::Inline
                    }
                } else {
                    crate::state::SubagentAnimationOwner::None
                };
            self.state.update_live_subagent(
                snapshot.parent_tool_call_id.as_deref(),
                &output,
                &snapshot.presentation(),
                animation_owner,
            );
        }
        if widget_visibility.animation_active || self.state.view.inline_subagent_animation_visible {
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
        let cwd = self.host.session_config.cwd.clone();
        let sender = self.events.sender();
        handle.spawn(async move {
            let branch = mimir_tools::tool_primitives::git::current_branch(&cwd).await;
            let _ = sender.send(Event::App(AppEvent::GitBranchResolved { branch }));
        });
    }
}

fn coalesce_shell_output_deltas(
    events: Vec<Option<Box<SessionEvent>>>,
) -> Vec<Option<Box<SessionEvent>>> {
    let mut coalesced: Vec<Option<Box<SessionEvent>>> = Vec::with_capacity(events.len());
    for mut event in events {
        let mut merged = false;
        if let (
            Some(Some(previous)),
            Some(SessionEvent::Tool(mimir_agent::events::ToolEvent::OutputDelta(next))),
        ) = (coalesced.last_mut(), event.as_deref_mut())
            && let SessionEvent::Tool(mimir_agent::events::ToolEvent::OutputDelta(previous)) =
                previous.as_mut()
            && previous.tool_call_id == next.tool_call_id
            && previous.stream == next.stream
        {
            previous.bytes.append(&mut next.bytes);
            merged = true;
        }
        if !merged {
            coalesced.push(event);
        }
    }
    coalesced
}

fn is_coalescible_stream_event(event: &SessionEvent) -> bool {
    matches!(
        event,
        SessionEvent::Stream(
            mimir_agent::events::StreamEvent::TextDelta { .. }
                | mimir_agent::events::StreamEvent::ThinkingDelta { .. }
        ) | SessionEvent::Tool(
            mimir_agent::events::ToolEvent::OutputDelta(_)
                | mimir_agent::events::ToolEvent::Progress { .. }
        )
    )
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

enum StreamingAction {
    Deadline,

    TuiChanged,
    Event(Box<Event>),
    Agent {
        kind: Option<crate::session::ActiveStreamKind>,
        events: Vec<Option<Box<SessionEvent>>>,
    },
}
