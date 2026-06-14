use std::time::Instant;

use ratatui::layout::Rect;

use super::overlay::Overlay;
use super::{PlanState, TranscriptState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputSurface {
    Overlay,
    PlanReview,
    PlanView { allow_actions: bool },
    TranscriptExpansion,
    Prompt,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI view state keeps independent render, cursor, and lifecycle flags"
)]
pub struct ViewState {
    pub overlay: Overlay,
    pub is_streaming: bool,
    pub status: String,
    pub cursor_visible: bool,
    pub should_quit: bool,
    pub dirty: bool,
    pub messages_area: Option<Rect>,
    pub compacting_context: bool,
    pub(crate) stream_started_at: Option<Instant>,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            overlay: Overlay::None,
            is_streaming: false,
            status: "Ready".to_string(),
            cursor_visible: true,
            should_quit: false,
            dirty: true,
            messages_area: None,
            compacting_context: false,
            stream_started_at: None,
        }
    }
}

impl ViewState {
    pub(crate) fn input_surface(
        &self,
        plan: &PlanState,
        transcript: &TranscriptState,
    ) -> InputSurface {
        if self.overlay.is_open() {
            return InputSurface::Overlay;
        }
        if !self.is_streaming && plan.review_is_pending() {
            return InputSurface::PlanReview;
        }
        if plan.is_view_open() {
            return InputSurface::PlanView {
                allow_actions: !self.is_streaming,
            };
        }
        if transcript.transcript_expansion_is_open() {
            return InputSurface::TranscriptExpansion;
        }
        InputSurface::Prompt
    }
}

#[cfg(test)]
mod tests {
    use crate::commands::CommandPalette;
    use crate::plan::PlanDocument;

    use super::{InputSurface, Overlay, PlanState, TranscriptState, ViewState};

    fn plan_document() -> PlanDocument {
        PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            "plan.md".into(),
            "# Plan\nDo it".to_string(),
        )
    }

    #[test]
    fn input_surface_defaults_to_prompt() {
        let view = ViewState::default();
        let plan = PlanState::new();
        let transcript = TranscriptState::default();

        assert_eq!(view.input_surface(&plan, &transcript), InputSurface::Prompt);
    }

    #[test]
    fn input_surface_prioritizes_overlay_over_plan_review() {
        let mut view = ViewState {
            overlay: Overlay::CommandMenu(Box::new(CommandPalette::inline())),
            ..ViewState::default()
        };
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::Overlay
        );

        view.overlay = Overlay::None;
        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::PlanReview
        );
    }

    #[test]
    fn input_surface_keeps_streaming_plan_review_on_plan_view_surface() {
        let mut view = ViewState {
            is_streaming: true,
            ..ViewState::default()
        };
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::PlanView {
                allow_actions: false
            }
        );

        view.is_streaming = false;
        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::PlanReview
        );
    }

    #[test]
    fn input_surface_uses_transcript_expansion_after_plan_view() {
        let view = ViewState::default();
        let mut plan = PlanState::new();
        let mut transcript = TranscriptState::default();
        transcript.open_latest_assistant();

        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::TranscriptExpansion
        );

        plan.open_view();
        assert_eq!(
            view.input_surface(&plan, &transcript),
            InputSurface::PlanView {
                allow_actions: true
            }
        );
    }
}
