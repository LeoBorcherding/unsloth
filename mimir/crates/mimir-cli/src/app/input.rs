mod overlay;
mod permission;
mod plan;
mod prompt;
mod transcript;
mod user_request;

use crate::state::prompt::normalize_paste_newlines;
use crate::ui::plan_tab_at;
use crossterm::event::{KeyEvent, MouseEvent, MouseEventKind};

use super::ui_action::{GlobalAction, UiAction};
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        let action = UiAction::from_key(self.state.input_surface(), key_event);
        self.handle_ui_action(action).await
    }

    #[expect(
        clippy::future_not_send,
        reason = "input dispatch may await overlay, plan, or prompt effects while owning TUI state"
    )]
    async fn handle_ui_action(&mut self, action: UiAction) -> color_eyre::Result<()> {
        match action {
            UiAction::Global(GlobalAction::InterruptOrQuit) => self.interrupt_or_quit(),
            UiAction::Global(GlobalAction::TogglePlanView) => self.toggle_plan_view(),
            UiAction::Overlay(action) => {
                self.handle_overlay_key_events(action).await?;
            }
            UiAction::Permission(action) => {
                self.handle_permission_request_action(action);
            }
            UiAction::UserRequest(action) => {
                self.handle_user_request_action(action);
            }
            UiAction::PlanReview(action) => {
                self.handle_plan_review_action(action);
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

    pub(super) fn handle_mouse_event(&mut self, mouse_event: MouseEvent) {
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

    pub(super) fn handle_paste(&mut self, text: &str) {
        self.disarm_quit();
        if self.state.transcript.transcript_expansion_is_open() {
            return;
        }

        if self.state.view.overlay.is_open() {
            let text = normalize_paste_newlines(text);
            if self.state.view.overlay.insert_paste_text(text.as_ref()) {
                self.state.view.dirty = true;
            }
            return;
        }

        if self.state.transcript.active_user_request().is_some() {
            self.state.transcript.show_user_request_notes();
        }
        self.state.insert_paste(text);
    }
}
