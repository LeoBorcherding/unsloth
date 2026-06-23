mod agent_event;
mod bash_flow;
pub mod events;
mod input;
mod model_flow;
mod plan_flow;
mod plan_watcher;
mod prompt_flow;
mod session_flow;
#[cfg(test)]
mod tests;
mod ui_action;

use crate::agent;
use crate::app::events::{AppEvent, Event, EventHandler};
use crate::app::plan_watcher::PlanArtifactWatcher;
use crate::config::ConfigStore;
use crate::file_reference::FileReferenceSearchSession;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::plan::PlanStore;
use crate::session::{CerseiSession, SessionConfig};
use crate::state::{AppState, Overlay};
use crate::ui::terminal::TerminalHost;
use cersei::events::SessionEvent;
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// The event loop ticks at 30 FPS, so 15 ticks gives a steady 500 ms cursor blink.
const CURSOR_BLINK_TICKS: u8 = 15;
const GIT_BRANCH_REFRESH_INTERVAL: Duration = Duration::from_secs(2);
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";
const PLAN_FORMAT_STATUS: &str = "Plan needs submit_plan";

#[derive(Debug)]
pub struct App {
    pub state: AppState,
    pub session: CerseiSession,
    session_config: SessionConfig,
    config_store: ConfigStore,
    plan_store: PlanStore,
    plan_watcher: PlanArtifactWatcher,
    connected_provider: Option<Connection>,
    connected_model_supports_thinking: bool,
    provider_api_keys: HashMap<String, String>,
    git_branch: Option<String>,
    git_branch_refresh_in_flight: bool,
    last_git_branch_refresh: Option<Instant>,
    file_reference_search: Option<FileReferenceSearchSession>,
    trace_recorder: Option<AgentTraceRecorder>,
    pub events: EventHandler,
    cursor_blink_ticks: u8,
    quit_armed: bool,
}

impl App {
    pub fn new() -> Self {
        Self::new_with_yolo(false)
    }

    pub fn new_with_yolo(yolo: bool) -> Self {
        #[cfg(test)]
        {
            let mut app = Self::new_with_events(EventHandler::new());
            app.session_config.yolo = yolo;
            app
        }
        #[cfg(not(test))]
        {
            let (mut session_config, mut warnings) = SessionConfig::new_with_config_warnings();
            session_config.yolo = yolo;
            let config_store = ConfigStore::from_env();
            let (provider_api_keys, auth_warnings) = config_store.load_auth();
            warnings.extend(auth_warnings);
            let mut app = Self::from_session_config_with_store(
                EventHandler::new(),
                session_config,
                config_store,
            );
            app.provider_api_keys = provider_api_keys;
            app.show_startup_warning(warnings);
            app
        }
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let session_config = SessionConfig::with_id(cwd, cersei::memory::new_session_id());
        Self::from_session_config_with_store(events, session_config, ConfigStore::for_test())
    }

    #[cfg(test)]
    fn new_with_session_config(events: EventHandler, session_config: SessionConfig) -> Self {
        Self::from_session_config_with_store(events, session_config, ConfigStore::for_test())
    }

    fn from_session_config_with_store(
        events: EventHandler,
        session_config: SessionConfig,
        config_store: ConfigStore,
    ) -> Self {
        Self {
            state: AppState::for_session(&session_config.id),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            plan_watcher: PlanArtifactWatcher::default(),
            session_config,
            config_store,
            connected_provider: None,
            connected_model_supports_thinking: false,
            provider_api_keys: HashMap::new(),
            git_branch: None,
            git_branch_refresh_in_flight: false,
            last_git_branch_refresh: None,
            file_reference_search: None,
            trace_recorder: None,
            events,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[cfg(not(test))]
    fn show_startup_warning(&mut self, warnings: Vec<String>) {
        if let Some(warning) = warnings.into_iter().next() {
            self.state.set_status(format!("Config warning: {warning}"));
        }
    }

    pub(super) fn refresh_plan_status(&mut self) {
        if self.state.plan.review_is_pending() {
            self.state.set_status("Plan review");
        } else if self.state.plan.is_view_open() {
            self.state.set_status("Plan view");
        } else if self.state.is_plan_mode() {
            self.state.set_status("Plan Mode");
        } else {
            self.state.set_status("Ready");
        }
    }

    pub(crate) fn footer_cwd(&self) -> &Path {
        &self.session_config.cwd
    }

    pub(crate) fn footer_model_label(&self) -> Option<String> {
        self.connected_provider
            .as_ref()
            .map(Connection::display_label)
    }

    pub(crate) fn footer_model_name(&self) -> Option<&str> {
        self.connected_provider.as_ref().map(Connection::model)
    }

    pub(crate) fn footer_thinking_effort_label(&self) -> &'static str {
        if self.connected_model_supports_thinking {
            self.session_config.model.thinking_effort.as_str()
        } else {
            "off"
        }
    }

    pub(crate) fn footer_git_branch(&self) -> Option<&str> {
        self.git_branch.as_deref()
    }

    pub(super) async fn build_agent_for_connection(
        &mut self,
        connection: &Connection,
    ) -> color_eyre::Result<cersei::Agent> {
        let trace_recorder = self.trace_recorder_for_current_session()?;
        let mode = if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Build
        };
        agent::build_agent(
            connection,
            &self.session_config,
            mode,
            trace_recorder,
            Some(self.events.sender()),
            &self.provider_api_keys,
        )
        .await
    }

    fn trace_recorder_for_current_session(
        &mut self,
    ) -> color_eyre::Result<Option<AgentTraceRecorder>> {
        if !self.session_config.trace.enabled {
            self.trace_recorder = None;
            return Ok(None);
        }

        let session_id = self.session_config.id.as_str();
        if self
            .trace_recorder
            .as_ref()
            .is_some_and(|recorder| recorder.session_id() != session_id)
        {
            self.trace_recorder = None;
        }

        if self.trace_recorder.is_none() {
            self.trace_recorder = AgentTraceRecorder::start(&self.session_config)?;
        }

        Ok(self.trace_recorder.clone())
    }

    #[cfg(test)]
    pub(crate) fn set_footer_model_for_test(
        &mut self,
        connection: Connection,
        supports_thinking: bool,
    ) {
        self.connected_provider = Some(connection);
        self.connected_model_supports_thinking = supports_thinking;
    }

    #[cfg(test)]
    pub(crate) fn set_footer_git_branch_for_test(&mut self, branch: Option<String>) {
        self.git_branch = branch;
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI loop is awaited on the main task and owns non-Send Ratatui state"
    )]
    pub(crate) async fn run(mut self, terminal: &mut TerminalHost) -> color_eyre::Result<()> {
        let mut render_due = true;
        while !self.state.view.should_quit {
            if render_due {
                terminal.draw(&mut self)?;
                self.state.mark_clean();
            }

            if self.session.is_streaming() {
                match self.next_streaming_action().await? {
                    StreamingAction::Event(event) => {
                        let is_tick = matches!(event, Event::Tick);
                        self.handle_event(event).await?;
                        render_due = if is_tick && self.state.view.is_streaming {
                            true
                        } else {
                            self.state.view.dirty
                        };
                    }
                    StreamingAction::Agent { kind, event } => {
                        self.handle_agent_event_for_stream(kind, event.map(|event| *event));
                        render_due = !self.state.view.is_streaming && self.state.view.dirty;
                    }
                }
            } else {
                let event = self.events.next().await?;
                self.handle_event(event).await?;
                render_due = self.state.view.dirty;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI loop is awaited on the main task and owns non-Send Ratatui state"
    )]
    async fn next_streaming_action(&mut self) -> color_eyre::Result<StreamingAction> {
        let stream_kind = self.session.active_stream_kind();
        tokio::select! {
            biased;
            event = self.events.next() => Ok(StreamingAction::Event(event?)),
            agent_event = self.session.next_event() => {
                Ok(StreamingAction::Agent {
                    kind: stream_kind,
                    event: agent_event.map(Box::new),
                })
            },
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "the TUI event handler owns non-Send Ratatui state on the main task"
    )]
    async fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            Event::Tick => self.tick(),
            Event::Crossterm(event) => match event {
                crossterm::event::Event::Key(key_event)
                    if key_event.kind == crossterm::event::KeyEventKind::Press =>
                {
                    self.handle_key_events(key_event).await?;
                }
                crossterm::event::Event::Paste(text) if !self.state.view.is_streaming => {
                    self.handle_paste(&text);
                }
                crossterm::event::Event::Mouse(mouse_event) => {
                    self.handle_mouse_event(mouse_event);
                }
                crossterm::event::Event::Resize(_, _) => {
                    self.state.request_redraw();
                }
                _ => {}
            },
            Event::App(app_event) => self.handle_app_event(app_event),
        }
        Ok(())
    }

    fn handle_app_event(&mut self, app_event: AppEvent) {
        match app_event {
            AppEvent::SubmitInput(prompt) => {
                self.disarm_quit();
                self.submit_prompt(prompt);
            }
            AppEvent::PermissionRequested {
                request,
                respond_to,
            } => {
                self.disarm_quit();
                self.state.enqueue_permission_request(*request, respond_to);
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
            AppEvent::Cancel => {
                self.disarm_quit();
                self.state.deny_pending_permissions("Operation aborted");
                self.session.cancel();
                self.state.cancel_stream();
            }
            AppEvent::Quit => self.state.quit(),
        }
    }

    fn open_commands(&mut self) {
        self.state.view.overlay =
            Overlay::Commands(Box::new(crate::commands::CommandPalette::dialog()));
        self.state.set_status("Commands");
    }

    fn open_command_menu(&mut self) {
        self.state.view.overlay =
            Overlay::CommandMenu(Box::new(crate::commands::CommandPalette::inline()));
        self.state.set_status("Commands");
    }

    pub fn tick(&mut self) {
        self.cursor_blink_ticks = self.cursor_blink_ticks.saturating_add(1);
        self.refresh_git_branch_if_due();
        if self.cursor_blink_ticks >= CURSOR_BLINK_TICKS {
            self.cursor_blink_ticks = 0;
            self.state.toggle_cursor();
        }
        if let Some(search) = &self.file_reference_search
            && let Some(snapshot) = search.drain_latest()
        {
            self.state.file_references.update_snapshot(snapshot);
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
        let cwd = self.session_config.cwd.clone();
        let sender = self.events.sender();
        handle.spawn(async move {
            let branch = cersei::tools::tool_primitives::git::current_branch(&cwd).await;
            let _ = sender.send(Event::App(AppEvent::GitBranchResolved { branch }));
        });
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

enum StreamingAction {
    Event(Event),
    Agent {
        kind: Option<crate::session::ActiveStreamKind>,
        event: Option<Box<SessionEvent>>,
    },
}
