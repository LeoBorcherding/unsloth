// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

mod bash_flow;
mod codebase_flow;
pub mod events;
mod input;
mod plan_flow;
mod prompt_flow;
mod session_flow;
#[cfg(test)]
mod tests;

use crate::app::events::{AppEvent, Event, EventHandler};
use crate::codebase::CodebaseStatus;
use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::plan::PlanStore;
use crate::session::{CerseiSession, SessionConfig};
use crate::state::{AppState, Overlay};
use crate::ui::terminal::TerminalHost;
use std::collections::HashMap;
use std::path::Path;

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// The event loop ticks at 30 FPS, so 15 ticks gives a steady 500 ms cursor blink.
const CURSOR_BLINK_TICKS: u8 = 15;
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";
const PLAN_FORMAT_STATUS: &str = "Plan needs SubmitPlan";
const CLEAR_CONTEXT_PLAN_PREFIX: &str = concat!(
    "A previous agent produced the plan below to accomplish the user's task. ",
    "Implement the plan in a fresh context. Treat the plan as the source of ",
    "user intent, re-read files as needed, and carry the work through ",
    "implementation and verification."
);

#[derive(Debug)]
pub struct App {
    pub state: AppState,
    pub session: CerseiSession,
    session_config: SessionConfig,
    plan_store: PlanStore,
    current_plan_slug: Option<String>,
    structured_plan_submitted_this_turn: bool,
    connected_provider: Option<Connection>,
    provider_api_keys: HashMap<String, String>,
    codebase_status: CodebaseStatus,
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
            state: AppState::new(),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            session_config,
            current_plan_slug: None,
            structured_plan_submitted_this_turn: false,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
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
            state: AppState::new(),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            session_config,
            current_plan_slug: None,
            structured_plan_submitted_this_turn: false,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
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
            state: AppState::new(),
            session: CerseiSession::new(),
            plan_store: PlanStore::for_cwd(&session_config.cwd),
            session_config,
            current_plan_slug: None,
            structured_plan_submitted_this_turn: false,
            connected_provider: None,
            provider_api_keys: HashMap::new(),
            codebase_status: CodebaseStatus::default(),
            trace_recorder: None,
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
        }
    }

    pub(super) fn refresh_plan_status(&mut self) {
        if self.state.plan.action.is_some() {
            self.state.set_status("Plan review");
        } else if self.state.plan.view_open {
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
                self.submit_prompt(&prompt);
            }
            AppEvent::ModelsFetched { request_id, result } => {
                self.handle_models_fetched(request_id, result);
            }
            AppEvent::Cancel => {
                self.disarm_quit();
                self.session.cancel();
                self.state.cancel_stream();
            }
            AppEvent::Quit => self.state.quit(),
        }
    }

    fn handle_agent_event(&mut self, event: Option<cersei::events::AgentEvent>) {
        if let Some(event) = event {
            let completed = matches!(event, cersei::events::AgentEvent::Complete(_));
            let todo_updated = matches!(
                &event,
                cersei::events::AgentEvent::ToolEnd { name, .. }
                    if name == cersei::tools::tool_names::TODO_WRITE
            );
            let submitted_plan = match &event {
                cersei::events::AgentEvent::PlanSubmitted {
                    session_id, plan, ..
                }
                | cersei::events::AgentEvent::PlanUpdated {
                    session_id, plan, ..
                } => Some((session_id.clone(), plan.clone())),
                _ => None,
            };
            self.state.apply_agent_event(event);
            if let Some((session_id, plan)) = submitted_plan {
                self.handle_plan_proposal(&session_id, &plan);
            }
            if todo_updated {
                self.refresh_todos_from_session();
            }
            if completed {
                self.handle_assistant_completion();
            }
        } else if self.state.view.is_streaming {
            self.state.commit_assistant();
            self.handle_assistant_completion();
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

    pub const fn tick(&mut self) {
        self.cursor_blink_ticks = self.cursor_blink_ticks.saturating_add(1);
        if self.cursor_blink_ticks >= CURSOR_BLINK_TICKS {
            self.cursor_blink_ticks = 0;
            self.state.toggle_cursor();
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
    Agent(Option<Box<cersei::events::AgentEvent>>),
}
