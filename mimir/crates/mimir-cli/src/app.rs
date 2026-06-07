use crate::cersei_session::CerseiSession;
use crate::event::{AppEvent, Event, EventHandler};
use crate::state::AppState;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::DefaultTerminal;

#[derive(Debug)]
pub struct App {
    pub state: AppState,
    pub session: CerseiSession,
    pub events: EventHandler,
}

impl App {
    pub fn new() -> Self {
        Self {
            state: AppState::new(),
            session: CerseiSession::new(),
            events: EventHandler::new(),
        }
    }

    #[cfg(test)]
    fn new_with_events(events: EventHandler) -> Self {
        Self {
            state: AppState::new(),
            session: CerseiSession::new(),
            events,
        }
    }

    pub async fn run(mut self, mut terminal: DefaultTerminal) -> color_eyre::Result<()> {
        while !self.state.should_quit {
            terminal.draw(|frame| frame.render_widget(&self, frame.area()))?;

            if self.session.is_streaming() {
                match self.next_streaming_action().await? {
                    StreamingAction::Event(event) => self.handle_event(event)?,
                    StreamingAction::Agent(event) => self.handle_agent_event(event),
                }
            } else {
                let event = self.events.next().await?;
                self.handle_event(event)?;
            }
        }
        Ok(())
    }

    async fn next_streaming_action(&mut self) -> color_eyre::Result<StreamingAction> {
        tokio::select! {
            event = self.events.next() => Ok(StreamingAction::Event(event?)),
            agent_event = self.session.next_event() => Ok(StreamingAction::Agent(agent_event)),
        }
    }

    fn handle_event(&mut self, event: Event) -> color_eyre::Result<()> {
        match event {
            Event::Tick => self.tick(),
            Event::Crossterm(event) => match event {
                crossterm::event::Event::Key(key_event)
                    if key_event.kind == crossterm::event::KeyEventKind::Press =>
                {
                    self.handle_key_events(key_event)?;
                }
                _ => {}
            },
            Event::App(app_event) => self.handle_app_event(app_event)?,
        }
        Ok(())
    }

    fn handle_app_event(&mut self, app_event: AppEvent) -> color_eyre::Result<()> {
        match app_event {
            AppEvent::SubmitInput(prompt) => self.submit_prompt(prompt)?,
            AppEvent::Cancel => {
                self.session.cancel();
                self.state.cancel_stream();
            }
            AppEvent::Quit => self.state.quit(),
        }
        Ok(())
    }

    fn handle_agent_event(&mut self, event: Option<cersei::events::AgentEvent>) {
        if let Some(event) = event {
            self.state.apply_agent_event(event);
        } else if self.state.is_streaming {
            self.state.commit_assistant();
        }
    }

    fn submit_prompt(&mut self, prompt: String) -> color_eyre::Result<()> {
        self.state.push_user(prompt.clone());
        if !self.session.has_agent() {
            self.state.push_system(
                "No Cersei agent is attached yet. Provider/auth/model wiring is deferred for this foundation slice.",
            );
            self.state.set_status("No agent attached");
            return Ok(());
        }

        self.state.begin_stream();
        if let Err(error) = self.session.start(&prompt) {
            self.state.fail_stream(error.to_string());
        }
        Ok(())
    }

    pub fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        match (key_event.modifiers, key_event.code) {
            (KeyModifiers::CONTROL, KeyCode::Char('c')) if self.state.is_streaming => {
                self.events.send(AppEvent::Cancel);
            }
            (KeyModifiers::CONTROL, KeyCode::Char('c')) if self.state.input.is_empty() => {
                self.events.send(AppEvent::Quit);
            }
            (KeyModifiers::CONTROL, KeyCode::Char('c')) => self.state.clear_input(),
            (_, KeyCode::Esc) => self.events.send(AppEvent::Quit),
            (_, KeyCode::Char('q')) if self.state.input.is_empty() && !self.state.is_streaming => {
                self.events.send(AppEvent::Quit);
            }
            (_, KeyCode::Enter) if !self.state.is_streaming => {
                if let Some(prompt) = self.state.submit_input() {
                    self.events.send(AppEvent::SubmitInput(prompt));
                }
            }
            (_, KeyCode::Backspace) if !self.state.is_streaming => self.state.backspace(),
            (_, KeyCode::Delete) if !self.state.is_streaming => self.state.delete(),
            (_, KeyCode::Left) if !self.state.is_streaming => self.state.move_left(),
            (_, KeyCode::Right) if !self.state.is_streaming => self.state.move_right(),
            (_, KeyCode::Up)
                if !self.state.is_streaming && !self.state.input_history.is_empty() =>
            {
                self.state.history_previous();
            }
            (_, KeyCode::Down) if !self.state.is_streaming => self.state.history_next(),
            (_, KeyCode::Up) => self.state.scroll_up(1),
            (_, KeyCode::Down) => self.state.scroll_down(1),
            (_, KeyCode::PageUp) => self.state.scroll_up(10),
            (_, KeyCode::PageDown) => self.state.scroll_down(10),
            (_, KeyCode::Home) => self.state.scroll_to_top(),
            (_, KeyCode::End) => self.state.scroll_to_bottom(),
            (_, KeyCode::Char(character)) if !self.state.is_streaming => {
                self.state.insert_char(character);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn tick(&mut self) {
        self.state.dirty = true;
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

enum StreamingAction {
    Event(Event),
    Agent(Option<cersei::events::AgentEvent>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ctrl_c_while_streaming_queues_cancel() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();

        app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::Cancel) => {}
            event => panic!("expected cancel app event, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn enter_submits_buffered_input() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.insert_str("hello agent");

        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .unwrap();

        match app.events.next().await.unwrap() {
            Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt, "hello agent"),
            event => panic!("expected submit app event, got {event:?}"),
        }
    }
}
