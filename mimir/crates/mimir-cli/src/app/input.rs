mod broker;

mod overlay;
mod plan;
mod prompt;
mod transcript;
mod user_request;

use crate::state::{
    InputMode, InputSurface, SelectionPoint, SelectionScrollDirection, TranscriptPoint,
    normalize_paste_newlines,
};
use crate::ui::{clipboard, plan_tab_at};
use ratatui::termina::event::{
    KeyCode, KeyEvent, Modifiers as KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};

use super::ui_action::{GlobalAction, UiAction};
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    pub(crate) fn prompt_argument_hint(&self) -> Option<String> {
        if self.state.view.overlay.is_open()
            || !self.state.transcript.active_requests().is_empty()
            || self.state.input_mode() != InputMode::Chat
        {
            return None;
        }
        let text = self.state.prompt.text();
        if !text.starts_with('/') {
            return None;
        }
        self.controller()
            .command_snapshot()
            .ok()?
            .argument_hint(&text)
            .map(str::to_owned)
    }

    #[cfg(test)]
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        self.handle_key_events_at(key_event, std::time::Instant::now())
            .await
    }

    pub(super) async fn handle_key_events_at(
        &mut self,
        key_event: KeyEvent,
        received_at: std::time::Instant,
    ) -> color_eyre::Result<()> {
        self.refresh_command_availability();
        if key_event.code != KeyCode::Escape
            || self.rewind_escape_at.is_some_and(|first| {
                received_at.saturating_duration_since(first) > std::time::Duration::from_millis(300)
            })
        {
            self.rewind_escape_at = None;
        }
        let Some(input) = broker::key_input(key_event) else {
            return Ok(());
        };

        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('c' | 'C'))
        {
            if self.copy_active_selection() {
                return Ok(());
            }
            let target = self.tui_broker().host_focus();
            let input_surface = self.state.view.native_input_surface(
                target,
                &self.state.plan,
                self.state.input_is_empty(),
            );
            return self
                .handle_ui_action(UiAction::from_key(input_surface, key_event))
                .await;
        }
        let shortcut = self.tui_broker().shortcut_command(&input);
        let Some(target) = self.route_tui_input(input).await else {
            self.rewind_escape_at = None;
            return Ok(());
        };
        if target == mimir_plugin::HostFocus::Composer
            && let Some(command_name) = shortcut
        {
            let command_text = format!("/{command_name}");
            if let Some(Ok(command)) = self
                .controller()
                .command_snapshot()
                .expect("attached TUI session is active")
                .accept(&command_text)
            {
                self.execute_accepted_command(command, None).await;
            }
            return Ok(());
        }
        if target == mimir_plugin::HostFocus::Goal && self.handle_goal_view_key(key_event).await {
            self.rewind_escape_at = None;
            return Ok(());
        }

        let input_surface = self.state.view.native_input_surface(
            target,
            &self.state.plan,
            self.state.input_is_empty(),
        );
        let local_escape = key_event.code == KeyCode::Escape
            && match input_surface {
                InputSurface::TranscriptExpansion => true,
                InputSurface::Overlay => {
                    matches!(
                        self.state.view.overlay,
                        crate::state::Overlay::Commands(_)
                            | crate::state::Overlay::CommandMenu(_)
                            | crate::state::Overlay::Stats(_)
                            | crate::state::Overlay::Extensions(_)
                            | crate::state::Overlay::Warnings(_)
                    )
                }
                InputSurface::UserRequest => self
                    .state
                    .transcript
                    .active_user_request()
                    .is_some_and(crate::state::ActiveRequest::notes_visible),
                _ => false,
            };

        if local_escape {
            self.rewind_escape_at = None;
        }
        if key_event.code == KeyCode::Escape && !local_escape && self.stream_escape_is_available() {
            self.handle_stream_escape(received_at).await?;
            return Ok(());
        }
        if key_event.code == KeyCode::Escape && self.state.view.text_selection.clear() {
            self.state.request_redraw();
            return Ok(());
        }

        let action = UiAction::from_key(input_surface, key_event);
        self.handle_ui_action(action).await
    }

    async fn handle_goal_view_key(&mut self, key_event: KeyEvent) -> bool {
        if self.goal_view().is_none()
            || self.state.view.is_streaming
            || self.state.view.overlay.is_open()
        {
            return false;
        }

        let mut activate = None;
        match key_event.code {
            KeyCode::Escape => self.close_goal_view(),
            KeyCode::Up => self
                .goal_view_mut()
                .expect("goal view is open")
                .select_previous_action(),
            KeyCode::Down => self
                .goal_view_mut()
                .expect("goal view is open")
                .select_next_action(),
            KeyCode::PageUp => self
                .goal_view_mut()
                .expect("goal view is open")
                .scroll_up(usize::from(MOUSE_SCROLL_ROWS)),
            KeyCode::PageDown => self
                .goal_view_mut()
                .expect("goal view is open")
                .scroll_down(usize::from(MOUSE_SCROLL_ROWS)),
            KeyCode::Enter if key_event.modifiers.is_empty() => {
                activate = self
                    .goal_view()
                    .expect("goal view is open")
                    .selected_action_value();
            }
            _ => return false,
        }

        if let Some(action) = activate {
            self.close_goal_view();
            match action {
                crate::goal::GoalViewAction::Resume => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(
                            crate::commands::GoalCommand::Resume { duration: None },
                        ),
                        None,
                    )
                    .await;
                }
                crate::goal::GoalViewAction::Edit => {
                    self.state.restore_prompt_text("/goal edit ");
                }
                crate::goal::GoalViewAction::Pause => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(crate::commands::GoalCommand::Pause),
                        None,
                    )
                    .await;
                }
                crate::goal::GoalViewAction::Clear => {
                    self.execute_session_command(
                        crate::commands::SessionCommand::Goal(crate::commands::GoalCommand::Clear),
                        None,
                    )
                    .await;
                }
            }
        } else {
            self.state.request_redraw();
        }
        true
    }

    async fn handle_ui_action(&mut self, action: UiAction) -> color_eyre::Result<()> {
        match action {
            UiAction::Global(GlobalAction::OpenCommands) => self.open_commands(),
            UiAction::Global(GlobalAction::InterruptOrQuit) => self.interrupt_or_quit(),
            UiAction::Global(GlobalAction::TogglePlanView) => self.toggle_plan_view(),
            UiAction::Global(GlobalAction::ToggleDetails) => self.state.toggle_details(),
            UiAction::Global(GlobalAction::ToggleWarnings) => self.toggle_warnings(),
            UiAction::Overlay(action) => {
                self.handle_overlay_key_events(action).await?;
            }
            UiAction::UserRequest(action) => {
                self.handle_user_request_action(action);
            }
            UiAction::PlanReview(action) => {
                self.handle_plan_review_action(action).await;
            }
            UiAction::PlanView(action) => {
                self.handle_plan_view_action(action);
            }
            UiAction::TranscriptExpansion(action) => {
                if let Some(action) = self.handle_transcript_expansion_action(action) {
                    self.handle_prompt_action(action).await;
                }
            }
            UiAction::Prompt(action) => {
                if self.state.plan.review_is_pending() || self.state.plan.is_view_open() {
                    self.state.plan.focus_control_prompt();
                }
                self.handle_prompt_action(action).await;
            }
            UiAction::Ignore => {}
        }
        self.cancel_closed_overlay_queries();
        Ok(())
    }

    pub(super) async fn handle_mouse_event(&mut self, mouse_event: MouseEvent) {
        if matches!(
            mouse_event.kind,
            MouseEventKind::Down(_)
                | MouseEventKind::Drag(_)
                | MouseEventKind::ScrollUp
                | MouseEventKind::ScrollDown
        ) {
            self.rewind_escape_at = None;
        }
        if self
            .route_tui_input(broker::pointer_input(mouse_event))
            .await
            .is_none()
        {
            return;
        }
        if self.handle_selection_mouse_event(mouse_event) {
            return;
        }

        if self.state.view.overlay.is_open() {
            return;
        }

        match mouse_event.kind {
            MouseEventKind::Down(MouseButton::Left)
                if self.state.view.warnings_notice_area.is_some_and(|area| {
                    area.contains(SelectionPoint::new(mouse_event.column, mouse_event.row).into())
                }) =>
            {
                self.toggle_warnings();
            }
            MouseEventKind::Down(_) if self.state.plan.is_view_open() => {
                if let Some(area) = self.state.view.messages_area
                    && let Some(tab) =
                        plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                {
                    self.state.plan.select_tab(tab);
                    self.state.request_redraw();
                }
            }
            MouseEventKind::ScrollUp if self.state.plan.is_view_open() => {
                self.state.plan.scroll_up(MOUSE_SCROLL_ROWS);
                self.state.request_redraw();
            }
            MouseEventKind::ScrollDown if self.state.plan.is_view_open() => {
                self.state.plan.scroll_down(MOUSE_SCROLL_ROWS);
                self.state.request_redraw();
            }
            MouseEventKind::ScrollUp => self.state.scroll_up(MOUSE_SCROLL_ROWS),
            MouseEventKind::ScrollDown => self.state.scroll_down(MOUSE_SCROLL_ROWS),
            _ => {}
        }
    }

    fn handle_selection_mouse_event(&mut self, mouse_event: MouseEvent) -> bool {
        let point = SelectionPoint::new(mouse_event.column, mouse_event.row);
        let overlay_is_open = self.state.view.overlay.is_open();
        match mouse_event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                if overlay_is_open {
                    if self
                        .state
                        .view
                        .root_area
                        .is_some_and(|area| area.contains(point.into()))
                    {
                        self.state.view.text_selection.begin(point);
                        self.state.request_redraw();
                        return true;
                    }
                    return false;
                }

                if self.state.plan.is_view_open()
                    && let Some(area) = self.state.view.messages_area
                    && plan_tab_at(&self.state.plan, area, mouse_event.column, mouse_event.row)
                        .is_some()
                {
                    return false;
                }
                if self
                    .state
                    .view
                    .messages_area
                    .is_some_and(|area| area.contains(point.into()))
                {
                    if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                        self.state
                            .view
                            .text_selection
                            .begin_transcript(transcript_point);
                    } else {
                        self.state.view.text_selection.begin(point);
                    }
                    self.state.request_redraw();
                    return true;
                }
                false
            }
            MouseEventKind::Drag(MouseButton::Left)
                if self.state.view.text_selection.is_active() =>
            {
                if overlay_is_open {
                    self.state.view.text_selection.drag_to(point);
                } else if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                    self.state
                        .view
                        .text_selection
                        .drag_transcript_to(transcript_point);
                } else {
                    self.state.view.text_selection.drag_to(point);
                }
                if !overlay_is_open {
                    self.update_selection_autoscroll(point);
                }
                self.state.request_redraw();
                true
            }
            MouseEventKind::Up(MouseButton::Left) if self.state.view.text_selection.is_active() => {
                let text = if overlay_is_open {
                    self.state.view.text_selection.finish_at(point)
                } else if let Some(transcript_point) = self.transcript_point_for_selection(point) {
                    self.state
                        .view
                        .text_selection
                        .finish_transcript_at(transcript_point)
                } else {
                    self.state.view.text_selection.finish_at(point)
                };
                self.state.view.text_selection.set_autoscroll(None);
                let Some(text) = text else {
                    self.state.request_redraw();
                    return true;
                };
                let _ = clipboard::copy_text(&text);
                self.state.request_redraw();
                true
            }
            MouseEventKind::ScrollUp if self.state.view.text_selection.is_active() => {
                self.scroll_active_view_up();
                true
            }
            MouseEventKind::ScrollDown if self.state.view.text_selection.is_active() => {
                self.scroll_active_view_down();
                true
            }
            _ => false,
        }
    }

    fn copy_active_selection(&mut self) -> bool {
        let Some(text) = self.state.view.text_selection.selected_text() else {
            return false;
        };
        let _ = clipboard::copy_text(&text);
        self.state.view.text_selection.clear();
        self.state.request_redraw();
        true
    }

    fn update_selection_autoscroll(&mut self, point: SelectionPoint) {
        let Some(area) = self.state.view.messages_area else {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        };
        let direction = if point.row <= area.top() {
            Some(SelectionScrollDirection::Up)
        } else if point.row >= area.bottom().saturating_sub(1) {
            Some(SelectionScrollDirection::Down)
        } else {
            None
        };
        self.state.view.text_selection.set_autoscroll(direction);
        if let Some(direction) = direction {
            self.scroll_selection(direction);
        }
    }

    pub(super) fn tick_selection_autoscroll(&mut self) {
        let Some(direction) = self.state.view.text_selection.autoscroll_direction() else {
            return;
        };
        if !self.state.view.text_selection.is_active() {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        }
        let Some(area) = self.state.view.messages_area else {
            self.state.view.text_selection.set_autoscroll(None);
            return;
        };

        self.scroll_selection(direction);
        let edge_point = match direction {
            SelectionScrollDirection::Up => SelectionPoint::new(area.left(), area.top()),
            SelectionScrollDirection::Down => SelectionPoint::new(
                area.right().saturating_sub(1),
                area.bottom().saturating_sub(1),
            ),
        };
        if let Some(transcript_point) = self.transcript_point_for_selection(edge_point) {
            self.state
                .view
                .text_selection
                .drag_transcript_to(transcript_point);
        } else {
            self.state.view.text_selection.drag_to(edge_point);
        }
    }

    fn scroll_selection(&mut self, direction: SelectionScrollDirection) {
        match direction {
            SelectionScrollDirection::Up => self.scroll_active_view_up(),
            SelectionScrollDirection::Down => self.scroll_active_view_down(),
        }
    }

    fn transcript_point_for_selection(&self, point: SelectionPoint) -> Option<TranscriptPoint> {
        if self.state.plan.is_view_open() {
            return None;
        }
        let area = self.state.view.messages_area?;
        if !area.contains(point.into()) {
            return None;
        }
        let row_offset = usize::from(point.row.saturating_sub(area.top()));
        Some(TranscriptPoint::new(
            point.column,
            self.state
                .transcript_scroll_offset()
                .saturating_add(row_offset),
        ))
    }

    fn scroll_active_view_up(&mut self) {
        if self.state.plan.is_view_open() {
            self.state.plan.scroll_up(MOUSE_SCROLL_ROWS);
            self.state.request_redraw();
        } else {
            self.state.scroll_up(MOUSE_SCROLL_ROWS);
        }
    }

    fn scroll_active_view_down(&mut self) {
        if self.state.plan.is_view_open() {
            self.state.plan.scroll_down(MOUSE_SCROLL_ROWS);
            self.state.request_redraw();
        } else {
            self.state.scroll_down(MOUSE_SCROLL_ROWS);
        }
    }

    async fn continue_inline_command(&mut self, text: &str, cursor: usize) {
        if self.state.is_shell_mode() {
            self.set_input_mode(InputMode::Chat).await;
        }
        self.close_overlay();
        self.state.restore_prompt_text(text);
        self.state.prompt.move_cursor_to_byte_offset(cursor);
    }
    pub(super) async fn handle_paste(&mut self, text: &str) {
        self.rewind_escape_at = None;
        if self
            .route_tui_input(mimir_plugin::TuiInput::Paste(text.to_string()))
            .await
            .is_none()
        {
            return;
        }
        self.disarm_quit();
        if self.state.transcript.transcript_expansion_is_open() {
            return;
        }

        if self.state.view.overlay.is_open() {
            let text = normalize_paste_newlines(text);
            if self.state.view.overlay.insert_paste_text(text.as_ref()) {
                if let crate::state::Overlay::CommandMenu(commands) = &self.state.view.overlay
                    && let Some((text, cursor)) = commands.prompt_handoff()
                {
                    self.continue_inline_command(&text, cursor).await;
                } else {
                    self.state.view.dirty = true;
                }
            }
            return;
        }

        if self.insert_pasted_image_path(text) {
            return;
        }

        if self.state.transcript.active_user_request().is_some() {
            self.state.transcript.show_user_request_notes();
        }
        self.state.insert_paste(text);
    }

    fn insert_pasted_image_path(&mut self, text: &str) -> bool {
        let Some(path) = clipboard::normalize_pasted_path(text) else {
            return false;
        };

        match clipboard::read_image_path(&path) {
            Ok(image) => {
                self.pending_clipboard_paste = None;
                self.insert_clipboard_image(image);
                true
            }
            Err(clipboard::ImageReadError::NoImage(_)) => false,
            Err(_) => true,
        }
    }
}
