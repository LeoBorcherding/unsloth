mod agent_event;
mod bash_flow;
mod codebase_flow;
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

use crate::app::events::{AppEvent, Event, EventHandler};
use crate::app::plan_watcher::PlanArtifactWatcher;
use crate::codebase::CodebaseStatus;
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

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// The event loop ticks at 30 FPS, so 15 ticks gives a steady 500 ms cursor blink.
const CURSOR_BLINK_TICKS: u8 = 15;
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";
const PLAN_FORMAT_STATUS: &str = "Plan needs SubmitPlan";

#[derive(Debug)]
pub struct App {
    pub state: AppState,
    pub session: CerseiSession,
    session_config: SessionConfig,
    plan_store: PlanStore,
    plan_watcher: PlanArtifactWatcher,
    connected_provider: Option<Connection>,
    provider_api_keys: HashMap<String, String>,
    codebase_status: CodebaseStatus,
    file_reference_search: Option<FileReferenceSearchSession>,
    trace_recorder: Option<AgentTraceRecorder>,
    pub events: EventHandler,
    next_login_request_id: u64,
    cursor_blink_ticks: u8,
    quit_armed: bool,
}

impl App {
    pub fn new() -> Self {
        let session_config = SessionConfig::new();
        Self {
            state: AppState::for_session(&session_config.id),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            plan_watcher: PlanArtifactWatcher::default(),
            session_config,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
            file_reference_search: None,
            trace_recorder: None,
            events: EventHandler::new(),
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        let session_config = SessionConfig::new();
        Self {
            state: AppState::for_session(&session_config.id),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            plan_watcher: PlanArtifactWatcher::default(),
            session_config,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
            file_reference_search: None,
            trace_recorder: None,
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    #[cfg(test)]
    fn new_with_session_config(events: EventHandler, session_config: SessionConfig) -> Self {
        Self {
            state: AppState::for_session(&session_config.id),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            plan_watcher: PlanArtifactWatcher::default(),
            session_config,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
            file_reference_search: None,
            trace_recorder: None,
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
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

    pub(crate) fn codebase_footer_state(&self) -> CodebaseFooterState {
        if self.codebase_status.has_error() {
            CodebaseFooterState::Error
        } else if self.session_config.codebase.enabled {
            CodebaseFooterState::On
        } else {
            CodebaseFooterState::Off
        }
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
                    StreamingAction::Agent(event) => {
                        self.handle_agent_event(event.map(|event| *event));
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
        tokio::select! {
            biased;
            event = self.events.next() => Ok(StreamingAction::Event(event?)),
            agent_event = self.session.next_event() => {
                Ok(StreamingAction::Agent(agent_event.map(Box::new)))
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
            AppEvent::ModelsFetched { request_id, result } => {
                self.handle_models_fetched(request_id, result);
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CodebaseFooterState {
    On,
    Off,
    Error,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

enum StreamingAction {
    Event(Event),
    Agent(Option<Box<SessionEvent>>),
}
