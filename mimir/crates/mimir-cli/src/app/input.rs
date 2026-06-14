mod overlay;
mod plan;
mod prompt;
mod transcript;

use crate::state::{LoginStage, Overlay, prompt::normalize_paste_newlines};
use crate::ui::plan_tab_at;
use crossterm::event::{KeyEvent, MouseEvent, MouseEventKind};

use super::ui_action::{UiAction, UiSurface};
use super::{App, MOUSE_SCROLL_ROWS};

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "keyboard handling owns non-Send TUI state on the main task"
    )]
    pub async fn handle_key_events(&mut self, key_event: KeyEvent) -> color_eyre::Result<()> {
        let surface = self.input_surface();
        let action = UiAction::from_key(surface, key_event);

        if self.handle_global_action(action) {
            return Ok(());
        }

        if self.handle_surface_action(surface, action).await? {
            return Ok(());
        }

        self.handle_prompt_action(action).await;
        Ok(())
    }

    fn input_surface(&self) -> UiSurface {
        if self.state.view.overlay.is_open() {
            return UiSurface::Overlay;
        }
        if !self.state.view.is_streaming && self.state.plan.review_is_pending() {
            return UiSurface::PlanReview;
        }
        if self.state.plan.is_view_open() {
            return UiSurface::PlanView {
                allow_actions: !self.state.view.is_streaming,
            };
        }
        if self.state.transcript.transcript_expansion_is_open() {
            return UiSurface::TranscriptExpansion;
        }
        UiSurface::Prompt
    }

    fn handle_global_action(&mut self, action: UiAction) -> bool {
        if action == UiAction::TogglePlanView {
            self.toggle_plan_view();
            return true;
        }
        false
    }

    #[expect(
        clippy::future_not_send,
        reason = "input dispatch may await overlay or plan effects while owning TUI state"
    )]
    async fn handle_surface_action(
        &mut self,
        surface: UiSurface,
        action: UiAction,
    ) -> color_eyre::Result<bool> {
        match surface {
            UiSurface::Overlay => {
                self.handle_overlay_key_events(action).await?;
                Ok(true)
            }
            UiSurface::PlanReview => self.handle_plan_review_action(action).await,
            UiSurface::PlanView { allow_actions } => {
                Ok(self.handle_plan_view_action(action, allow_actions))
            }
            UiSurface::TranscriptExpansion => Ok(self.handle_transcript_expansion_action(action)),
            UiSurface::Prompt => Ok(false),
        }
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
                    self.state.view.dirty = true;
                }
            }
            MouseEventKind::ScrollUp if self.state.plan.is_view_open() => {
                self.state.plan_scroll_up(MOUSE_SCROLL_ROWS);
            }
            MouseEventKind::ScrollDown if self.state.plan.is_view_open() => {
                self.state.plan_scroll_down(MOUSE_SCROLL_ROWS);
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
        let text = normalize_paste_newlines(text);
        let text = text.as_ref();
        match &mut self.state.view.overlay {
            Overlay::CommandMenu(commands) | Overlay::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
            }
            Overlay::Codebase(_) | Overlay::Model(_) => {}
            Overlay::Login(login) => match login.stage {
                LoginStage::ProviderApiKey => {
                    login.api_key.insert_str(text);
                }
                LoginStage::CustomCredentials => {
                    login.active_editor_mut().insert_str(text);
                }
                LoginStage::ModelPicker => {
                    login.model_filter.insert_str(text);
                    login.clamp_model_selection();
                }
                LoginStage::ConnectionMenu | LoginStage::ProviderList | LoginStage::Validating => {}
            },
            Overlay::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
            }
            Overlay::None => self.state.insert_paste(text),
        }
        self.state.view.dirty = true;
    }
}
