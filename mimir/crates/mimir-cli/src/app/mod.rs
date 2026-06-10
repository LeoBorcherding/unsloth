// Mimir adapted part of the plan handoff text under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::sync::Arc;

pub mod events;
mod input;

use crate::agent;
use crate::app::events::{AppEvent, Event, EventHandler};
use crate::llm::openai_compatible;
use crate::plan::{PlanStore, extract_plan_markdown, extract_printed_submit_plan, slug_for_prompt};
use crate::session::{CerseiSession, SessionConfig, SessionListItem, load_messages};
use crate::state::{AppState, LoginOverlay, Overlay, PlanAction, PromptMode, SessionsOverlay};
use crate::ui::terminal::TerminalHost;
use cersei::prelude::{Message, Role};
use cersei::tools::submit_plan::{SubmittedPlan, plan_from_details};
use serde_json::json;

// Mouse wheels tend to emit many events; six rows keeps scrolling responsive without jumping.
const MOUSE_SCROLL_ROWS: u16 = 6;
// The event loop ticks at 30 FPS, so 15 ticks gives a steady 500 ms cursor blink.
const CURSOR_BLINK_TICKS: u8 = 15;
const QUIT_CONFIRM_STATUS: &str = "Press Ctrl-C again to quit";
const PLAN_FORMAT_STATUS: &str = "Plan needs <proposed_plan> block";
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
    connected_provider: Option<ConnectedProvider>,
    pub events: EventHandler,
    next_login_request_id: u64,
    cursor_blink_ticks: u8,
    quit_armed: bool,
}

#[derive(Debug, Clone)]
struct ConnectedProvider {
    credentials: openai_compatible::Credentials,
    model: String,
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
            events,
            next_login_request_id: 1,
            cursor_blink_ticks: 0,
            quit_armed: false,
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
                cersei::events::AgentEvent::ToolEnd {
                    name,
                    is_error,
                    details,
                    ..
                } if name == cersei::tools::tool_names::SUBMIT_PLAN && !*is_error => {
                    Some(details.clone())
                }
                _ => None,
            };
            self.state.apply_agent_event(event);
            if let Some(details) = submitted_plan {
                self.handle_submit_plan_details(&details);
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

    fn submit_prompt(&mut self, prompt: &str) {
        if self.handle_inline_command(prompt) {
            return;
        }

        self.start_agent_prompt(prompt);
    }

    fn start_agent_prompt(&mut self, prompt: &str) {
        if self.state.is_plan_mode() && self.current_plan_slug.is_none() {
            self.current_plan_slug = Some(slug_for_prompt(prompt));
        }
        self.structured_plan_submitted_this_turn = false;

        self.state.push_user(prompt);
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /login.");
            self.state.set_status("No agent attached");
            return;
        }

        let agent_prompt = self.agent_prompt_for_current_mode(prompt);
        self.state.begin_stream();
        if let Err(error) = self.session.start(&agent_prompt) {
            self.state.fail_stream(error.to_string());
        }
    }

    fn agent_prompt_for_current_mode(&self, prompt: &str) -> String {
        let Some(plan) = self.state.plan.document.as_ref() else {
            return prompt.to_string();
        };
        if !self.state.is_plan_mode() {
            return prompt.to_string();
        }

        format!(
            concat!(
                "The user is giving feedback on the current saved plan. ",
                "Revise the plan in place: preserve valid decisions, apply the feedback, ",
                "and call SubmitPlan with one complete replacement plan. ",
                "Use <proposed_plan> tags only if SubmitPlan is unavailable.\n\n",
                "Current saved plan:\n{plan}\n\n",
                "User feedback:\n{prompt}"
            ),
            plan = plan.markdown,
            prompt = prompt
        )
    }

    fn handle_inline_command(&mut self, prompt: &str) -> bool {
        let trimmed = prompt.trim();
        let Some(rest) = trimmed.strip_prefix("/plan") else {
            return false;
        };
        if !rest.is_empty() && !rest.chars().next().is_some_and(char::is_whitespace) {
            return false;
        }

        let plan_prompt = rest.trim();
        if plan_prompt.is_empty() {
            self.toggle_plan_mode();
        } else {
            self.set_prompt_mode(PromptMode::Plan);
            self.current_plan_slug = Some(slug_for_prompt(plan_prompt));
            self.start_agent_prompt(plan_prompt);
        }
        true
    }

    fn toggle_plan_mode(&mut self) {
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.sync_agent_mode();
        match mode {
            PromptMode::Plan => self.state.set_status("Plan Mode"),
            PromptMode::Chat | PromptMode::Bash => {
                self.state.plan.close_actions();
                self.state.set_status("Chat Mode");
            }
        }
    }

    fn set_prompt_mode(&mut self, mode: PromptMode) {
        self.state.set_prompt_mode(mode);
        self.sync_agent_mode();
        match mode {
            PromptMode::Chat => self.state.set_status("Chat Mode"),
            PromptMode::Plan => self.state.set_status("Plan Mode"),
            PromptMode::Bash => self.state.set_status("Bash Mode"),
        }
    }

    fn sync_agent_mode(&self) {
        let mode = if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Default
        };
        self.session.set_mode(mode);
    }

    async fn run_user_bash(&mut self, command: &str) {
        let command = command.trim();
        self.state.exit_bash_mode();
        self.sync_agent_mode();
        if command.is_empty() {
            self.state.set_status("Ready");
            return;
        }

        if !self.session.has_agent() {
            self.state.push_bash_transcript(
                command,
                "No agent is connected yet. Type / and choose /login.",
                true,
                None,
            );
            self.state.set_status("No agent attached");
            return;
        }

        self.state.set_status("Running Bash");
        let result = self
            .session
            .execute_tool_once(
                cersei::tools::tool_names::BASH,
                json!({
                    "command": command,
                }),
            )
            .await;

        match result {
            Ok(record) => {
                let duration_ms = u64::try_from(record.duration.as_millis()).unwrap_or(u64::MAX);
                self.state.push_bash_transcript(
                    command,
                    &record.result,
                    record.is_error,
                    Some(duration_ms),
                );
                let context = bash_context_message(command, &record.result, record.is_error);
                if let Err(error) = self.session.append_message(Message::user(context)).await {
                    self.state
                        .push_system(format!("Error adding Bash context: {error}"));
                    self.state.set_status("Bash context failed");
                } else if record.is_error {
                    self.state.set_status("Bash failed");
                } else {
                    self.state.set_status("Bash completed");
                }
            }
            Err(error) => {
                self.state
                    .push_bash_transcript(command, error.to_string(), true, None);
                self.state.set_status("Bash failed");
            }
        }
    }

    async fn handle_plan_action(&mut self, action: PlanAction) -> color_eyre::Result<()> {
        match action {
            PlanAction::Implement => self.implement_current_plan(false).await,
            PlanAction::ClearContextAndImplement => self.implement_current_plan(true).await,
            PlanAction::StayInPlan => {
                self.state.plan.close_actions();
                self.state.plan.close_view();
                self.set_prompt_mode(PromptMode::Plan);
                self.state.set_status("Plan Mode");
                Ok(())
            }
        }
    }

    async fn implement_current_plan(&mut self, clear_context: bool) -> color_eyre::Result<()> {
        let Some(plan) = self
            .state
            .plan
            .document
            .as_ref()
            .map(|plan| plan.markdown.clone())
        else {
            self.state.set_status("No plan available");
            return Ok(());
        };

        self.state.plan.close_actions();
        self.state.plan.close_view();
        self.set_prompt_mode(PromptMode::Chat);

        if clear_context {
            self.start_fresh_session().await?;
        }

        let prompt = if clear_context {
            format!("{CLEAR_CONTEXT_PLAN_PREFIX}\n\n{plan}")
        } else {
            format!("Implement the accepted plan below.\n\n{plan}")
        };
        self.start_agent_prompt(&prompt);
        Ok(())
    }

    async fn start_fresh_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.state.replace_history(&[]);

        if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
            self.session.attach_agent(Arc::new(agent));
        } else {
            self.session.detach_agent();
        }

        self.sync_agent_mode();
        Ok(())
    }

    fn handle_assistant_completion(&mut self) {
        if !self.state.is_plan_mode() {
            return;
        }

        if self.structured_plan_submitted_this_turn {
            self.structured_plan_submitted_this_turn = false;
            self.state.plan.open_view();
            self.state.plan.show_actions();
            if let Some(path) = self
                .state
                .plan
                .document
                .as_ref()
                .map(|plan| plan.path.display().to_string())
            {
                self.state.set_status(format!("Plan saved · {path}"));
            }
            return;
        }

        let Some(plan_text) = self.latest_assistant_text() else {
            return;
        };
        if let Some(plan) = extract_printed_submit_plan(&plan_text) {
            self.save_submitted_plan(&plan);
            return;
        }
        let Some(plan_markdown) = extract_plan_markdown(&plan_text) else {
            self.state.plan.close_actions();
            self.state.set_status(PLAN_FORMAT_STATUS);
            return;
        };
        let slug = self
            .current_plan_slug
            .clone()
            .unwrap_or_else(|| slug_for_prompt("plan"));

        match self
            .plan_store
            .save(&self.session_config.id, &slug, &plan_markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.current_plan_slug = Some(document.slug.clone());
                self.state.plan.set_document(document);
                self.state.plan.open_view();
                self.state.plan.show_actions();
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    fn handle_submit_plan_details(&mut self, details: &serde_json::Value) {
        let Some(plan) = plan_from_details(details) else {
            self.state
                .push_system("SubmitPlan completed without structured plan details");
            self.state.set_status("Plan save failed");
            return;
        };
        self.save_submitted_plan(&plan);
    }

    fn save_submitted_plan(&mut self, plan: &SubmittedPlan) {
        match self
            .plan_store
            .save_submitted(&self.session_config.id, plan)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.current_plan_slug = Some(document.slug.clone());
                self.structured_plan_submitted_this_turn = true;
                self.state.plan.set_document(document);
                self.state.plan.open_view();
                self.state.plan.show_actions();
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    fn latest_assistant_text(&self) -> Option<String> {
        self.state
            .transcript
            .turns
            .iter()
            .rev()
            .find(|turn| turn.role == crate::state::TurnRole::Assistant)
            .map(crate::state::Turn::text_content)
            .filter(|text| !text.trim().is_empty())
    }

    fn restore_plan_from_messages(&mut self, messages: &[Message]) -> color_eyre::Result<()> {
        if let Some(plan) = cersei::tools::submit_plan::latest_plan_from_messages(messages) {
            let document = self
                .plan_store
                .save_submitted(&self.session_config.id, &plan)?;
            self.current_plan_slug = Some(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.close_actions();
            return Ok(());
        }

        if let Some(plan) = latest_printed_submit_plan_from_messages(messages) {
            let document = self
                .plan_store
                .save_submitted(&self.session_config.id, &plan)?;
            self.current_plan_slug = Some(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.close_actions();
            return Ok(());
        }

        let Some(plan_markdown) = latest_proposed_plan_markdown(messages) else {
            self.current_plan_slug = None;
            self.state.plan.clear_document();
            return Ok(());
        };
        let slug = slug_for_first_user_message(messages);
        let document = self
            .plan_store
            .save(&self.session_config.id, &slug, &plan_markdown)?;
        self.current_plan_slug = Some(document.slug.clone());
        self.state.plan.set_document(document);
        self.state.plan.close_view();
        self.state.plan.close_actions();
        Ok(())
    }

    fn show_plan_path(&mut self) {
        if let Some(plan) = &self.state.plan.document {
            self.state
                .set_status(format!("Plan · {}", plan.path.display()));
        } else {
            self.state.set_status("No plan yet");
        }
    }

    fn save_current_plan(&mut self) {
        let Some(plan) = self.state.plan.document.as_ref() else {
            self.state.set_status("No plan yet");
            return;
        };

        match self
            .plan_store
            .save(&self.session_config.id, &plan.slug, &plan.markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.state.plan.set_document(document);
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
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

    fn open_login(&mut self) {
        let request_id = self.allocate_login_request_id();
        self.state.view.overlay = Overlay::Login(Box::new(LoginOverlay::new(request_id)));
        self.state.set_status("Login");
    }

    fn open_sessions(&mut self, sessions: color_eyre::Result<Vec<SessionListItem>>) {
        self.state.view.overlay = match sessions {
            Ok(sessions) => Overlay::Sessions(Box::new(SessionsOverlay::new(sessions))),
            Err(error) => {
                Overlay::Sessions(Box::new(SessionsOverlay::with_error(error.to_string())))
            }
        };
        self.state.set_status("Sessions");
    }

    fn close_overlay(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.set_status("Ready");
    }

    fn show_help(&mut self) {
        self.state.view.overlay = Overlay::None;
        self.state.push_system("Shortcuts: / command menu · /plan plan mode · Shift-Tab toggle Chat/Plan · ! bash mode · Ctrl-P plan view · Ctrl-T full tool output · Enter submit · Alt/Shift+Enter newline · Ctrl-U clear prompt · Esc/Ctrl-C cancel stream · Ctrl-C twice quit.");
        self.state.set_status("Help");
    }

    fn arm_quit(&mut self) {
        if self.quit_armed {
            self.events.send(AppEvent::Quit);
            return;
        }

        self.quit_armed = true;
        self.state.set_status(QUIT_CONFIRM_STATUS);
    }

    fn disarm_quit(&mut self) {
        if self.quit_armed {
            self.quit_armed = false;
            if self.state.view.status == QUIT_CONFIRM_STATUS {
                self.state.set_status("Ready");
            }
        }
    }

    fn submit_login(&mut self) {
        let credentials = match &self.state.view.overlay {
            Overlay::Login(login) => match login.credentials() {
                Ok(credentials) => credentials,
                Err(error) => {
                    if let Overlay::Login(login) = &mut self.state.view.overlay {
                        login.show_error(error);
                    }
                    self.state.set_status("Login error");
                    return;
                }
            },
            _ => return,
        };

        let request_id = self.allocate_login_request_id();
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_validating(request_id);
        }
        self.state.set_status("Validating provider");

        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = openai_compatible::fetch_models(credentials).await;
            let _ = sender.send(Event::App(AppEvent::ModelsFetched { request_id, result }));
        });
    }

    fn handle_models_fetched(&mut self, request_id: u64, result: Result<Vec<String>, String>) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        if login.request_id != request_id {
            return;
        }

        match result {
            Ok(models) => {
                login.show_models(models);
                self.state.set_status("Select model");
            }
            Err(error) => {
                login.show_error(error);
                self.state.set_status("Login error");
            }
        }
    }

    async fn connect_model(&mut self, model: &str) -> color_eyre::Result<()> {
        let credentials = match &self.state.view.overlay {
            Overlay::Login(login) => login
                .credentials()
                .map_err(|error| color_eyre::eyre::eyre!(error))?,
            _ => return Ok(()),
        };

        let agent = agent::build_agent(&credentials, model, &self.session_config).await?;

        self.session.attach_agent(Arc::new(agent));
        self.sync_agent_mode();
        self.connected_provider = Some(ConnectedProvider {
            credentials,
            model: model.to_string(),
        });
        self.state.view.overlay = Overlay::None;
        self.state
            .set_status(format!("Connected · openai-compatible/{model}"));
        Ok(())
    }

    #[expect(
        clippy::future_not_send,
        reason = "session resume mutates non-Send TUI state on the main task"
    )]
    async fn resume_session(&mut self, session: SessionListItem) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session_config.id = session.id;
        let messages = load_messages(&self.session_config).await?;
        self.state.replace_history(&messages);
        self.restore_plan_from_messages(&messages)?;

        let status = if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
            agent.restore_todo_state(&messages);
            self.session.attach_agent(Arc::new(agent));
            self.sync_agent_mode();
            "Session resumed"
        } else {
            "Session selected · connect a model"
        };

        self.state.view.overlay = Overlay::None;
        self.state.set_status(status);
        Ok(())
    }

    fn refresh_todos_from_session(&mut self) {
        self.state.set_todos(self.session.todos());
    }

    const fn allocate_login_request_id(&mut self) -> u64 {
        let request_id = self.next_login_request_id;
        self.next_login_request_id = self.next_login_request_id.saturating_add(1);
        request_id
    }

    pub const fn tick(&mut self) {
        self.cursor_blink_ticks = self.cursor_blink_ticks.saturating_add(1);
        if self.cursor_blink_ticks >= CURSOR_BLINK_TICKS {
            self.cursor_blink_ticks = 0;
            self.state.toggle_cursor();
        }
    }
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

fn bash_context_message(command: &str, output: &str, is_error: bool) -> String {
    const MAX_OUTPUT_CHARS: usize = 8_000;
    let status = if is_error { "failed" } else { "succeeded" };
    let output = truncate_chars(output.trim_end(), MAX_OUTPUT_CHARS);
    format!(
        "<user_bash_command status=\"{status}\">\n$ {command}\n\n{output}\n</user_bash_command>"
    )
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }

    let mut truncated = value.chars().take(max_chars).collect::<String>();
    truncated.push_str("\n[output truncated]");
    truncated
}

fn latest_proposed_plan_markdown(messages: &[Message]) -> Option<String> {
    messages
        .iter()
        .rev()
        .filter(|message| message.role() == Role::Assistant)
        .find_map(|message| extract_plan_markdown(&message.get_all_text()))
}

fn latest_printed_submit_plan_from_messages(messages: &[Message]) -> Option<SubmittedPlan> {
    messages
        .iter()
        .rev()
        .filter(|message| message.role() == Role::Assistant)
        .find_map(|message| extract_printed_submit_plan(&message.get_all_text()))
}

fn slug_for_first_user_message(messages: &[Message]) -> String {
    messages
        .iter()
        .filter(|message| message.role() == Role::User)
        .map(Message::get_all_text)
        .find(|text| !text.trim().is_empty())
        .map_or_else(|| slug_for_prompt("plan"), |text| slug_for_prompt(&text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::PlanDocument;
    use crate::session::load_sessions;
    use cersei::prelude::Message;
    use cersei::types::ToolResultContent;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind};
    use serde_json::json;
    use std::path::PathBuf;
    use std::time::Duration;

    fn submitted_plan_details(name: &str) -> serde_json::Value {
        json!({
            "tool": cersei::tools::tool_names::SUBMIT_PLAN,
            "plan": {
                "name": name,
                "proposal": [
                    {
                        "title": "Requirements",
                        "body": "Ship the structured plan."
                    },
                    {
                        "title": "Technical Design",
                        "body": "Wire `SubmitPlanTool` through crates/mimir-cli/src/app/mod.rs."
                    },
                    {
                        "title": "Testing",
                        "body": "Cover live save and resume."
                    }
                ],
                "delivery_plan": [
                    {
                        "title": "Tool metadata",
                        "body": "Persist the submitted plan in tool-result details."
                    },
                    {
                        "title": "Mimir save",
                        "body": "Render and save the plan from ToolEnd details."
                    }
                ]
            },
            "proposal_tabs": 3,
            "delivery_stages": 2
        })
    }

    fn printed_submit_plan_text() -> String {
        r#"Here is the plan.

<SubmitPlan
  name="Printed Submit Plan"
  proposal="[
    {
      \"title\": \"Requirements\",
      \"body\": \"Recover a printed SubmitPlan payload.\"
    },
    {
      \"title\": \"Technical Design\",
      \"body\": \"Update `crates/mimir-cli/src/plan.rs` and `crates/mimir-cli/src/app/mod.rs`.\"
    },
    {
      \"title\": \"Testing\",
      \"body\": \"Cover live completion and resume restore.\"
    }
  ]"
  delivery_plan="[
    {
      \"title\": \"Recover\",
      \"body\": \"Parse the printed payload into a structured plan.\"
    },
    {
      \"title\": \"Verify\",
      \"body\": \"Run focused tests.\"
    }
  ]"
/>
"#
        .to_string()
    }

    #[tokio::test]
    async fn ctrl_c_while_streaming_queues_cancel() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Cancel) => {}
            event => panic!("expected cancel app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn escape_while_streaming_queues_cancel() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Cancel) => {}
            event => panic!("expected cancel app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn resize_event_requests_redraw() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.mark_clean();

        app.handle_event(Event::Crossterm(crossterm::event::Event::Resize(120, 40)))
            .await
            .unwrap();

        assert!(app.state.view.dirty);
    }

    #[tokio::test]
    async fn ctrl_c_empty_prompt_requires_second_press_to_quit() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.quit_armed);
        assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Quit) => {}
            event => panic!("expected quit app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn q_inserts_text_instead_of_quitting() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "q");
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn escape_idle_does_not_quit() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(!app.state.view.should_quit);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), app.events.next())
                .await
                .is_err()
        );
    }

    #[test]
    fn cancel_app_event_adds_operation_aborted_message() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_app_event(AppEvent::Cancel);

        assert!(!app.state.view.is_streaming);
        assert_eq!(app.state.view.status, "Operation aborted");
        let turn = app
            .state
            .transcript
            .turns
            .last()
            .expect("abort message should be added");
        assert_eq!(turn.role, crate::state::TurnRole::System);
        assert_eq!(turn.text_content(), "Operation aborted");
    }

    #[tokio::test]
    async fn enter_submits_buffered_input() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("hello agent");

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt, "hello agent"),
            event => panic!("expected submit app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn slash_opens_inline_command_menu() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();

        let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
            panic!("expected inline command menu");
        };
        assert_eq!(commands.filter.text(), "/");
        assert!(app.state.prompt.is_empty());
    }

    #[tokio::test]
    async fn ctrl_p_toggles_plan_view_without_clearing_draft_when_plan_active() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft prompt");

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();

        assert!(app.state.is_plan_mode());
        assert!(!app.state.plan.view_open);
        assert_eq!(app.state.prompt.text(), "draft prompt");

        app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.state.plan.view_open);
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert_eq!(app.state.prompt.text(), "draft prompt");

        app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(!app.state.plan.view_open);
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert_eq!(app.state.prompt.text(), "draft prompt");
    }

    #[tokio::test]
    async fn ctrl_p_without_plan_reports_no_plan() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(!app.state.plan.view_open);
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert_eq!(app.state.view.status, "No plan yet");
    }

    #[tokio::test]
    async fn shift_tab_toggles_chat_and_plan_modes() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Plan);
        assert!(!app.state.plan.view_open);

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Chat);
        assert!(app.state.plan.action.is_none());
    }

    #[test]
    fn slash_plan_toggles_plan_mode() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.submit_prompt("/plan");

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Plan);
        assert!(!app.state.plan.view_open);
        assert_eq!(app.state.view.status, "Plan Mode");
    }

    #[test]
    fn plan_progress_update_does_not_open_actions_or_save_plan() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);
        app.current_plan_slug = Some("progress".to_string());
        app.state.transcript.turns.push(crate::state::Turn {
            role: crate::state::TurnRole::Assistant,
            parts: vec![crate::state::TurnPart::Text(
                "I am still investigating the codebase.".to_string(),
            )],
        });

        app.handle_assistant_completion();

        assert!(app.state.plan.document.is_none());
        assert!(!app.state.plan.view_open);
        assert!(app.state.plan.action.is_none());
        assert_eq!(app.state.view.status, PLAN_FORMAT_STATUS);
        assert!(!tmp.path().join(".mimir/plans/progress.md").exists());
    }

    #[test]
    fn proposed_plan_saves_and_opens_actions() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);
        app.current_plan_slug = Some("ship-feature".to_string());
        app.state.transcript.turns.push(crate::state::Turn {
            role: crate::state::TurnRole::Assistant,
            parts: vec![crate::state::TurnPart::Text(
                "<proposed_plan>\n# Requirements\nNeed it\n# Testing\nRun tests\n</proposed_plan>"
                    .to_string(),
            )],
        });

        app.handle_assistant_completion();

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("proposal should become saved plan");
        assert_eq!(document.slug, "ship-feature");
        assert_eq!(document.sections.len(), 2);
        assert!(app.state.plan.view_open);
        assert!(app.state.plan.action.is_some());
        assert!(tmp.path().join(".mimir/plans/ship-feature.md").exists());
    }

    #[tokio::test]
    async fn submit_plan_tool_end_saves_and_ctrl_p_opens_during_streaming() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);

        app.handle_agent_event(Some(cersei::events::AgentEvent::ToolEnd {
            name: cersei::tools::tool_names::SUBMIT_PLAN.to_string(),
            id: "plan-1".to_string(),
            result: "Plan submitted".to_string(),
            is_error: false,
            details: submitted_plan_details("Structured plan"),
            duration: Duration::from_millis(25),
        }));

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("submitted plan should save immediately");
        assert_eq!(document.slug, "structured-plan");
        assert!(document.markdown.contains("# Delivery Plan"));
        assert!(app.state.plan.view_open);
        assert!(app.state.plan.action.is_some());
        assert!(app.state.view.is_streaming);
        assert!(tmp.path().join(".mimir/plans/structured-plan.md").exists());

        app.state.plan.close_view();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.state.plan.view_open);
    }

    #[test]
    fn printed_submit_plan_text_saves_and_opens_actions() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);
        app.state.transcript.turns.push(crate::state::Turn {
            role: crate::state::TurnRole::Assistant,
            parts: vec![crate::state::TurnPart::Text(printed_submit_plan_text())],
        });

        app.handle_assistant_completion();

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("printed SubmitPlan should become saved plan");
        assert_eq!(document.slug, "printed-submit-plan");
        assert!(document.markdown.contains("# Technical Design"));
        assert!(document.markdown.contains("# Delivery Plan"));
        assert!(app.state.plan.view_open);
        assert!(app.state.plan.action.is_some());
        assert!(
            tmp.path()
                .join(".mimir/plans/printed-submit-plan.md")
                .exists()
        );
    }

    #[test]
    fn restore_plan_from_history_uses_latest_tagged_proposal() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let messages = vec![
            Message::user("Add Perplexity search"),
            Message::assistant("<proposed_plan>\n# Requirements\nOld plan\n</proposed_plan>"),
            Message::assistant(
                "<proposed_plan>\n# Requirements\nLatest plan\n# Testing\nRun tests\n</proposed_plan>",
            ),
        ];

        app.state.replace_history(&messages);
        app.restore_plan_from_messages(&messages)
            .expect("plan should restore");

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("latest proposal should restore");
        assert_eq!(document.slug, "add-perplexity-search");
        assert!(document.markdown.contains("Latest plan"));
        assert!(!document.markdown.contains("Old plan"));
        assert_eq!(document.sections.len(), 2);
        assert!(!app.state.plan.view_open);
        assert!(app.state.plan.action.is_none());
        assert!(
            tmp.path()
                .join(".mimir/plans/add-perplexity-search.md")
                .exists()
        );
    }

    #[test]
    fn restore_plan_from_history_uses_printed_submit_plan_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let messages = vec![
            Message::user("Add Perplexity search"),
            Message::assistant(printed_submit_plan_text()),
        ];

        app.state.replace_history(&messages);
        app.restore_plan_from_messages(&messages)
            .expect("printed SubmitPlan should restore");

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("printed SubmitPlan should restore");
        assert_eq!(document.slug, "printed-submit-plan");
        assert!(
            document
                .markdown
                .contains("Update `crates/mimir-cli/src/plan.rs`")
        );
        assert!(!app.state.plan.view_open);
        assert!(app.state.plan.action.is_none());
        assert!(
            tmp.path()
                .join(".mimir/plans/printed-submit-plan.md")
                .exists()
        );
    }

    #[test]
    fn restore_plan_from_history_prefers_latest_structured_submit_plan() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let messages = vec![
            Message::user("Add structured plan submission"),
            Message::assistant(
                "<proposed_plan>\n# Requirements\nTagged fallback\n</proposed_plan>",
            ),
            Message::tool_result_with_details(
                "plan-1",
                cersei::tools::tool_names::SUBMIT_PLAN,
                ToolResultContent::Text("Plan submitted".to_string()),
                false,
                submitted_plan_details("Structured restored plan"),
            ),
        ];

        app.state.replace_history(&messages);
        app.restore_plan_from_messages(&messages)
            .expect("structured plan should restore");

        let document = app
            .state
            .plan
            .document
            .as_ref()
            .expect("structured plan should restore");
        assert_eq!(document.slug, "structured-restored-plan");
        assert!(document.markdown.contains("Ship the structured plan."));
        assert!(!document.markdown.contains("Tagged fallback"));
        assert!(!app.state.plan.view_open);
        assert!(app.state.plan.action.is_none());
        assert!(
            tmp.path()
                .join(".mimir/plans/structured-restored-plan.md")
                .exists()
        );
    }

    #[test]
    fn restore_plan_from_history_ignores_untagged_markdown() {
        let tmp = tempfile::tempdir().unwrap();
        let session_config = SessionConfig::with_id(tmp.path(), "session-a");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let messages = vec![
            Message::user("Add Perplexity search"),
            Message::assistant("# Requirements\nPlain markdown plan"),
        ];

        app.state.replace_history(&messages);
        app.restore_plan_from_messages(&messages)
            .expect("untagged history should not fail");

        assert!(app.state.plan.document.is_none());
        assert!(!app.state.plan.view_open);
        assert!(
            !tmp.path()
                .join(".mimir/plans/add-perplexity-search.md")
                .exists()
        );
    }

    #[tokio::test]
    async fn plan_view_tabs_keep_focus_when_action_chooser_is_open() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
        ));
        app.state.plan.open_view();
        app.state.plan.show_actions();

        app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.plan.selected_tab, 1);
        assert_eq!(
            app.state
                .plan
                .action
                .as_ref()
                .expect("action chooser should remain open")
                .selected,
            0
        );

        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.plan.selected_tab, 1);
        assert_eq!(
            app.state
                .plan
                .action
                .as_ref()
                .expect("action chooser should remain open")
                .selected,
            1
        );
    }

    #[tokio::test]
    async fn streaming_plan_view_keeps_tab_navigation_enabled() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.set_prompt_mode(crate::state::PromptMode::Plan);
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
        ));
        app.state.plan.open_view();
        app.state.plan.show_actions();
        app.state.view.is_streaming = true;

        app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.plan.selected_tab, 1);
        assert_eq!(
            app.state
                .plan
                .action
                .as_ref()
                .expect("action chooser should remain open")
                .selected,
            0
        );

        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(
            app.state
                .plan
                .action
                .as_ref()
                .expect("action chooser should remain open")
                .selected,
            0
        );

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(app.state.plan.view_open);
    }

    #[tokio::test]
    async fn plan_action_chooser_blocks_prompt_editing() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.plan.show_actions();

        app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(app.state.prompt.is_empty());
        assert!(app.state.plan.action.is_some());
    }

    #[tokio::test]
    async fn declining_plan_stays_in_plan_mode_and_closes_plan_view() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.set_prompt_mode(crate::state::PromptMode::Plan);
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
        ));
        app.state.plan.open_view();
        app.state.plan.show_actions();

        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Plan);
        assert!(!app.state.plan.view_open);
        assert!(app.state.plan.action.is_none());
        assert_eq!(app.state.view.status, "Plan Mode");
    }

    #[test]
    fn mouse_click_selects_visible_plan_tab() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
        ));
        app.state.plan.open_view();
        app.state.view.messages_area = Some(ratatui::layout::Rect::new(1, 0, 80, 12));

        app.handle_mouse_event(crossterm::event::MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 16,
            row: 1,
            modifiers: KeyModifiers::NONE,
        });

        assert_eq!(app.state.plan.selected_tab, 1);
    }

    #[test]
    fn slash_plan_with_prompt_enters_plan_mode_and_submits_seed() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.submit_prompt("/plan add shell context");

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Plan);
        assert_eq!(app.current_plan_slug.as_deref(), Some("add-shell-context"));
        assert_eq!(
            app.state
                .transcript
                .turns
                .first()
                .map(crate::state::Turn::text_content)
                .as_deref(),
            Some("add shell context")
        );
        assert_eq!(app.state.view.status, "No agent attached");
    }

    #[tokio::test]
    async fn empty_bang_enters_bash_and_empty_enter_returns_to_chat() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Bash);

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Chat);
        assert_eq!(app.state.view.status, "Ready");
    }

    #[tokio::test]
    async fn bash_mode_returns_to_previous_plan_mode() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Bash);

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt_mode, crate::state::PromptMode::Plan);
    }

    #[tokio::test]
    async fn inline_command_menu_filters_live() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
            .await
            .unwrap();

        let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
            panic!("expected inline command menu");
        };
        let filtered = commands.filtered_commands();
        assert_eq!(commands.filter.text(), "/se");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, crate::commands::CommandId::Sessions);
    }

    #[tokio::test]
    async fn inline_sessions_command_opens_sessions_overlay() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let session_config = SessionConfig {
            id: "fresh-session".to_string(),
            dir: tempdir.path().to_path_buf(),
            cwd: PathBuf::from("/workspace/app"),
        };
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        for character in ['s', 'e', 's', 's'] {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
    }

    #[tokio::test]
    async fn backspace_on_bare_slash_closes_inline_command_menu() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::None));
    }

    #[tokio::test]
    async fn escape_closes_open_overlay() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.open_commands();

        app.handle_key_events(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))
            .await
            .unwrap();

        assert!(matches!(app.state.view.overlay, Overlay::None));
    }

    #[tokio::test]
    async fn modified_enter_inserts_prompt_newline() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("first");

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT))
            .await
            .unwrap();
        app.state.insert_str("second");

        assert_eq!(app.state.prompt.text(), "first\nsecond");
    }

    #[tokio::test]
    async fn ctrl_u_clears_prompt() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft");

        app.handle_key_events(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL))
            .await
            .unwrap();

        assert!(app.state.prompt.is_empty());
    }

    #[tokio::test]
    async fn up_keeps_non_empty_multiline_prompt_in_editor() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("history");
        app.state.submit_input();
        app.state.insert_str("draft");

        app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "draft");
    }

    #[tokio::test]
    async fn page_up_scrolls_chat_with_non_empty_prompt() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("draft");
        app.state.update_transcript_scroll_dimensions(20, 5);

        app.handle_key_events(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.prompt.text(), "draft");
        assert!(!app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 5);
    }

    #[test]
    fn mouse_wheel_scrolls_chat() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.update_transcript_scroll_dimensions(20, 5);

        app.handle_mouse_event(crossterm::event::MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });

        assert!(!app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 9);
    }

    #[test]
    fn mouse_wheel_does_not_scroll_behind_overlay() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.update_transcript_scroll_dimensions(20, 5);
        app.open_commands();

        app.handle_mouse_event(crossterm::event::MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });

        assert!(app.state.is_sticky_bottom());
        assert_eq!(app.state.transcript.transcript_scroll_offset(), 15);
    }

    #[test]
    fn tick_toggles_cursor_after_blink_interval() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        for _ in 0..CURSOR_BLINK_TICKS.saturating_sub(1) {
            app.tick();
        }
        assert!(app.state.view.cursor_visible);

        app.tick();

        assert!(!app.state.view.cursor_visible);
    }

    #[tokio::test]
    async fn paste_inserts_multiline_prompt_text() {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_event(Event::Crossterm(crossterm::event::Event::Paste(
            "first\nsecond".to_string(),
        )))
        .await
        .unwrap();

        assert_eq!(app.state.prompt.text(), "first\nsecond");
    }

    #[tokio::test]
    async fn enter_on_session_resumes_full_transcript() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let session_config = SessionConfig {
            id: "fresh-session".to_string(),
            dir: tempdir.path().to_path_buf(),
            cwd: PathBuf::from("/workspace/app"),
        };
        let content = [
            json!({
                "type": "session",
                "version": 3,
                "id": "session-a",
                "timestamp": "2026-06-08T10:00:00Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message",
                "id": "root",
                "parentId": null,
                "timestamp": "2026-06-08T10:01:00Z",
                "message": Message::user("root prompt")
            }),
            json!({
                "type": "message",
                "id": "old-leaf",
                "parentId": "root",
                "timestamp": "2026-06-08T10:02:00Z",
                "message": Message::assistant("old answer")
            }),
            json!({
                "type": "message",
                "id": "new-leaf",
                "parentId": "root",
                "timestamp": "2026-06-08T10:03:00Z",
                "message": Message::assistant("new answer")
            }),
        ]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");
        std::fs::write(
            tempdir.path().join("session-a.jsonl"),
            format!("{content}\n"),
        )
        .expect("session file should be written");

        let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
        let sessions = load_sessions(&app.session_config.dir).await;
        app.open_sessions(sessions);

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.session_config.id, "session-a");
        assert!(matches!(app.state.view.overlay, Overlay::None));
        let contents = app
            .state
            .transcript
            .turns
            .iter()
            .map(crate::state::Turn::text_content)
            .collect::<Vec<_>>();
        assert_eq!(contents, ["root prompt", "new answer"]);
        assert_eq!(app.state.view.status, "Session selected · connect a model");
    }
}
