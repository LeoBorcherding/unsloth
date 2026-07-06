use std::time::{Duration, Instant};

use ratatui::layout::Rect;

use super::overlay::Overlay;
use super::{PlanControlFocus, PlanState, TextSelection, TranscriptState, TreeActionChooser};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputSurface {
    Overlay,
    UserRequest,
    TreeAction {
        prompt_empty: bool,
        custom_selected: bool,
    },
    PlanReview {
        plan_view_open: bool,
        prompt_empty: bool,
        focus: PlanControlFocus,
    },
    PlanView {
        prompt_empty: bool,
        focus: PlanControlFocus,
        controls_visible: bool,
    },
    TranscriptExpansion,
    Prompt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProviderRetryView {
    pub(crate) attempt: u32,
    pub(crate) max_attempts: u32,
    pub(crate) delay: Duration,
    pub(crate) scheduled_at: Instant,
}

impl ProviderRetryView {
    pub(crate) fn remaining_delay(&self, now: Instant) -> Duration {
        self.delay
            .saturating_sub(now.saturating_duration_since(self.scheduled_at))
    }
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI view state keeps independent render and lifecycle flags"
)]
pub struct ViewState {
    pub overlay: Overlay,
    pub is_streaming: bool,
    pub status: String,
    pub should_quit: bool,
    pub dirty: bool,
    pub messages_area: Option<Rect>,
    pub(crate) root_area: Option<Rect>,
    pub(crate) text_selection: TextSelection,
    pub compacting_context: bool,
    pub(crate) cancelling_stream: bool,
    pub(crate) stream_started_at: Option<Instant>,
    pub(crate) provider_retry: Option<ProviderRetryView>,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            overlay: Overlay::None,
            is_streaming: false,
            status: "Ready".to_string(),
            should_quit: false,
            dirty: true,
            messages_area: None,
            root_area: None,
            text_selection: TextSelection::default(),
            compacting_context: false,
            cancelling_stream: false,
            stream_started_at: None,
            provider_retry: None,
        }
    }
}

impl ViewState {
    pub(crate) fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        self.dirty = true;
    }

    pub(crate) fn begin_stream(&mut self) {
        self.is_streaming = true;
        self.compacting_context = false;
        self.cancelling_stream = false;
        self.stream_started_at = Some(Instant::now());
        self.status = "Streaming".to_string();
        self.provider_retry = None;
        self.dirty = true;
    }

    pub(crate) fn begin_context_compaction(&mut self) {
        self.is_streaming = true;
        self.compacting_context = true;
        if self.stream_started_at.is_none() {
            self.stream_started_at = Some(Instant::now());
        }
        self.status = "Compacting context".to_string();
        self.provider_retry = None;
        self.dirty = true;
    }

    pub(crate) fn begin_tree_navigation(&mut self) {
        self.is_streaming = true;
        self.compacting_context = false;
        self.cancelling_stream = false;
        self.stream_started_at = Some(Instant::now());
        self.status = "Navigating tree".to_string();
        self.provider_retry = None;
        self.dirty = true;
    }

    pub(crate) fn resume_stream_after_context_compaction(
        &mut self,
        stream_started_at: Option<Instant>,
    ) {
        self.is_streaming = true;
        self.compacting_context = false;
        self.stream_started_at = stream_started_at.or_else(|| Some(Instant::now()));
        self.status = "Streaming".to_string();
        self.provider_retry = None;
        self.dirty = true;
    }

    pub(crate) fn mark_cancelling_stream(&mut self) {
        self.cancelling_stream = true;
        self.status = "Cancelling".to_string();
        self.provider_retry = None;
        self.dirty = true;
    }

    pub(crate) const fn is_cancelling_stream(&self) -> bool {
        self.is_streaming && self.cancelling_stream
    }

    pub(crate) fn finish_stream(&mut self, status: impl Into<String>) {
        self.is_streaming = false;
        self.compacting_context = false;
        self.cancelling_stream = false;
        self.stream_started_at = None;
        self.provider_retry = None;
        self.status = status.into();
        self.dirty = true;
    }

    pub(crate) fn set_provider_retry(&mut self, attempt: u32, max_attempts: u32, delay: Duration) {
        self.provider_retry = Some(ProviderRetryView {
            attempt,
            max_attempts,
            delay,
            scheduled_at: Instant::now(),
        });
        self.status = "Provider retry".to_string();
        self.dirty = true;
    }

    pub(crate) fn clear_provider_retry(&mut self) {
        if self.provider_retry.is_some() {
            self.provider_retry = None;
            self.dirty = true;
        }
    }

    pub(crate) fn input_surface(
        &self,
        plan: &PlanState,
        transcript: &TranscriptState,
        prompt_empty: bool,
        tree_action: Option<&TreeActionChooser>,
    ) -> InputSurface {
        if self.overlay.is_open() {
            return InputSurface::Overlay;
        }
        if transcript.active_user_request().is_some() {
            return InputSurface::UserRequest;
        }
        if let Some(action) = tree_action
            && !self.is_streaming
        {
            return InputSurface::TreeAction {
                prompt_empty,
                custom_selected: action.selected_is_custom_summary(),
            };
        }
        if !self.is_streaming && plan.review_is_pending() {
            return InputSurface::PlanReview {
                plan_view_open: plan.is_view_open(),
                prompt_empty,
                focus: plan.control_focus(),
            };
        }
        if plan.is_view_open() {
            return InputSurface::PlanView {
                prompt_empty,
                focus: plan.control_focus(),
                controls_visible: !self.is_streaming,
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

    use crate::state::TreeActionTarget;

    use super::{
        InputSurface, Overlay, PlanControlFocus, PlanState, TranscriptState, TreeActionChooser,
        ViewState,
    };

    fn plan_document() -> PlanDocument {
        PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            "plan.md".into(),
            None,
            "# Plan\nDo it".to_string(),
        )
    }

    #[test]
    fn input_surface_defaults_to_prompt() {
        let view = ViewState::default();
        let plan = PlanState::new();
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::Prompt
        );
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
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::Overlay
        );

        view.overlay = Overlay::None;
        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::PlanReview {
                plan_view_open: false,
                prompt_empty: true,
                focus: PlanControlFocus::Actions
            }
        );
    }

    #[test]
    fn input_surface_prioritizes_user_request_over_plan_review() {
        let view = ViewState::default();
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let mut transcript = TranscriptState::default();
        transcript.start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "target_file",
                    "prompt": "Which file should I edit?",
                    "options": [
                        {"label": "Current file", "description": "Use the file already under discussion."},
                        {"label": "Nearest match", "description": "Use the closest codebase match."}
                    ]
                }]
            }),
            cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
        ));

        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::UserRequest
        );
    }

    #[test]
    fn input_surface_prioritizes_tree_action_over_plan_review() {
        let view = ViewState::default();
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let transcript = TranscriptState::default();
        let tree_action = TreeActionChooser::new(TreeActionTarget {
            selected_entry_id: "user-1".to_string(),
        });

        assert_eq!(
            view.input_surface(&plan, &transcript, true, Some(&tree_action)),
            InputSurface::TreeAction {
                prompt_empty: true,
                custom_selected: false
            }
        );
    }

    #[test]
    fn input_surface_keeps_streaming_plan_review_on_plan_view_surface() {
        let mut view = ViewState::default();
        view.begin_stream();
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        plan.open_view();
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::PlanView {
                prompt_empty: true,
                focus: PlanControlFocus::Actions,
                controls_visible: false
            }
        );

        view.finish_stream("Ready");
        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::PlanReview {
                plan_view_open: true,
                prompt_empty: true,
                focus: PlanControlFocus::Actions
            }
        );
    }

    #[test]
    fn input_surface_uses_transcript_expansion_after_plan_view() {
        let view = ViewState::default();
        let mut plan = PlanState::new();
        let mut transcript = TranscriptState::default();
        transcript.open_latest_assistant();

        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::TranscriptExpansion
        );

        plan.open_view();
        assert_eq!(
            view.input_surface(&plan, &transcript, true, None),
            InputSurface::PlanView {
                prompt_empty: true,
                focus: PlanControlFocus::Actions,
                controls_visible: true
            }
        );
    }

    #[test]
    fn stream_lifecycle_keeps_flags_consistent() {
        let mut view = ViewState::default();

        view.begin_stream();
        let started_at = view.stream_started_at;

        assert!(view.is_streaming);
        assert!(!view.compacting_context);
        assert!(!view.is_cancelling_stream());
        assert_eq!(view.status, "Streaming");
        assert!(started_at.is_some());

        view.mark_cancelling_stream();

        assert!(view.is_cancelling_stream());
        assert_eq!(view.status, "Cancelling");

        view.begin_context_compaction();

        assert!(view.is_streaming);
        assert!(view.compacting_context);
        assert!(view.is_cancelling_stream());
        assert_eq!(view.stream_started_at, started_at);
        assert_eq!(view.status, "Compacting context");

        view.resume_stream_after_context_compaction(started_at);

        assert!(view.is_streaming);
        assert!(!view.compacting_context);
        assert!(view.is_cancelling_stream());
        assert_eq!(view.stream_started_at, started_at);
        assert_eq!(view.status, "Streaming");

        view.finish_stream("Ready");

        assert!(!view.is_streaming);
        assert!(!view.compacting_context);
        assert!(!view.is_cancelling_stream());
        assert_eq!(view.stream_started_at, None);
        assert_eq!(view.status, "Ready");
    }
}
