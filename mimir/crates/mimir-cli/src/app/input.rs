mod overlay;
mod plan;
mod prompt;
mod transcript;
mod tree_action;
mod user_request;

use crate::state::SelectionPoint;
use crate::state::normalize_paste_newlines;
use crate::ui::{clipboard, plan_tab_at};
use ratatui::termina::event::{
    KeyCode, KeyEvent, Modifiers as KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};

use super::ui_action::{GlobalAction, UiAction};
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        if key_event.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key_event.code, KeyCode::Char('c' | 'C'))
            && self.copy_active_selection()
        {
            return Ok(());
        }
        if key_event.code == KeyCode::Escape && self.state.view.text_selection.clear() {
            self.state.request_redraw();
            return Ok(());
        }

        let action = UiAction::from_key(self.state.input_surface(), key_event);
        self.handle_ui_action(action).await
    }

    async fn handle_ui_action(&mut self, action: UiAction) -> color_eyre::Result<()> {
        match action {
            UiAction::Global(GlobalAction::InterruptOrQuit) => self.interrupt_or_quit(),
            UiAction::Global(GlobalAction::TogglePlanView) => self.toggle_plan_view(),
            UiAction::Overlay(action) => {
                self.handle_overlay_key_events(action).await?;
            }
            UiAction::UserRequest(action) => {
                self.handle_user_request_action(action);
            }
            UiAction::TreeAction(action) => {
                self.handle_tree_action(action).await?;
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
        Ok(())
    }

    fn note_text_input_activity(&mut self) {
        self.cursor_blink_ticks = 0;
        self.state.show_cursor();
    }

    pub(super) fn handle_mouse_event(&mut self, mouse_event: MouseEvent) {
        if self.handle_selection_mouse_event(mouse_event) {
            return;
        }

        if self.state.view.overlay.is_open() {
            return;
        }

        match mouse_event.kind {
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
        match mouse_event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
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
                    self.state.view.text_selection.begin(point);
                    self.state.request_redraw();
                    return true;
                }
                false
            }
            MouseEventKind::Drag(MouseButton::Left)
                if self.state.view.text_selection.is_active() =>
            {
                self.state.view.text_selection.drag_to(point);
                self.scroll_selection_at_viewport_edge(point);
                self.state.request_redraw();
                true
            }
            MouseEventKind::Up(MouseButton::Left) if self.state.view.text_selection.is_active() => {
                let Some(text) = self.state.view.text_selection.finish_at(point) else {
                    self.state.request_redraw();
                    return true;
                };
                self.copy_selection_text(&text);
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
        self.copy_selection_text(&text);
        self.state.view.text_selection.clear();
        self.state.request_redraw();
        true
    }

    fn copy_selection_text(&mut self, text: &str) {
        match clipboard::copy_text(text) {
            Ok(clipboard::CopyMethod::NativeCommand) => self.state.set_status("Copied selection"),
            Ok(clipboard::CopyMethod::TerminalAndNative) => {
                self.state.set_status("Copied selection");
            }
            Ok(clipboard::CopyMethod::TerminalSequence) => {
                self.state
                    .set_status("Sent selection to terminal clipboard");
            }
            Err(_) => self.state.set_status("Copy failed"),
        }
    }

    fn scroll_selection_at_viewport_edge(&mut self, point: SelectionPoint) {
        let Some(area) = self.state.view.messages_area else {
            return;
        };
        if point.row <= area.top() {
            self.scroll_active_view_up();
        } else if point.row >= area.bottom().saturating_sub(1) {
            self.scroll_active_view_down();
        }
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

    pub(super) fn handle_paste(&mut self, text: &str) {
        self.disarm_quit();
        if self.state.transcript.transcript_expansion_is_open() {
            return;
        }

        if self.state.view.overlay.is_open() {
            let text = normalize_paste_newlines(text);
            if self.state.view.overlay.insert_paste_text(text.as_ref()) {
                self.state.view.dirty = true;

                self.note_text_input_activity();
            }
            return;
        }

        if self.state.transcript.active_user_request().is_some() {
            self.state.transcript.show_user_request_notes();
        }
        self.state.insert_paste(text);

        self.note_text_input_activity();
    }
}
