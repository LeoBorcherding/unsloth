use std::time::Instant;

use ratatui::layout::Rect;

use super::overlay::Overlay;
use super::{PermissionState, PlanControlFocus, PlanState, TextSelection, TranscriptState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputSurface {
    Overlay,
    PermissionRequest,
    UserRequest,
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
    pub(crate) text_selection: TextSelection,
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
            text_selection: TextSelection::default(),
            compacting_context: false,
            stream_started_at: None,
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
        self.stream_started_at = Some(Instant::now());
        self.status = "Streaming".to_string();
        self.dirty = true;
    }

    pub(crate) fn begin_context_compaction(&mut self) {
        self.is_streaming = true;
        self.compacting_context = true;
        if self.stream_started_at.is_none() {
            self.stream_started_at = Some(Instant::now());
        }
        self.status = "Compacting context".to_string();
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
        self.dirty = true;
    }

    pub(crate) fn finish_stream(&mut self, status: impl Into<String>) {
        self.is_streaming = false;
        self.compacting_context = false;
        self.stream_started_at = None;
        self.status = status.into();
        self.dirty = true;
    }

    pub(crate) fn input_surface(
        &self,
        permissions: &PermissionState,
        plan: &PlanState,
        transcript: &TranscriptState,
        prompt_empty: bool,
    ) -> InputSurface {
        if self.overlay.is_open() {
            return InputSurface::Overlay;
        }
        if permissions.has_pending() {
            return InputSurface::PermissionRequest;
        }
        if transcript.active_user_request().is_some() {
            return InputSurface::UserRequest;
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

    use super::{
        InputSurface, Overlay, PermissionState, PlanControlFocus, PlanState, TranscriptState,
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
        let permissions = PermissionState::new();
        let plan = PlanState::new();
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::Prompt
        );
    }

    #[test]
    fn input_surface_prioritizes_overlay_over_plan_review() {
        let mut view = ViewState {
            overlay: Overlay::CommandMenu(Box::new(CommandPalette::inline())),
            ..ViewState::default()
        };
        let permissions = PermissionState::new();
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::Overlay
        );

        view.overlay = Overlay::None;
        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::PlanReview {
                plan_view_open: false,
                prompt_empty: true,
                focus: PlanControlFocus::Actions
            }
        );
    }

    #[test]
    fn input_surface_prioritizes_permission_request_over_plan_review() {
        let view = ViewState::default();
        let mut permissions = PermissionState::new();
        let (respond_to, _response) = tokio::sync::oneshot::channel();
        permissions.enqueue(
            cersei::tools::permissions::PermissionRequest {
                id: "call-1".to_string(),
                session_id: "session-a".to_string(),
                permission_scope_id: "scope-a".to_string(),
                working_dir: std::env::current_dir().unwrap_or_default(),
                tool_name: "Edit".to_string(),
                tool_category: cersei::tools::ToolCategory::FileSystem,
                permission_level: cersei::tools::PermissionLevel::Write,
                tool_input: serde_json::json!({ "file_path": "sample.txt" }),
                targets: Vec::new(),
                preview: None,
                description: "edit file".to_string(),
            },
            respond_to,
        );
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::PermissionRequest
        );
    }

    #[test]
    fn input_surface_prioritizes_user_request_over_plan_review() {
        let view = ViewState::default();
        let permissions = PermissionState::new();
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
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::UserRequest
        );
    }

    #[test]
    fn input_surface_keeps_streaming_plan_review_on_plan_view_surface() {
        let mut view = ViewState::default();
        view.begin_stream();
        let permissions = PermissionState::new();
        let mut plan = PlanState::new();
        plan.review_submitted_plan(plan_document());
        plan.open_view();
        let transcript = TranscriptState::default();

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::PlanView {
                prompt_empty: true,
                focus: PlanControlFocus::Actions,
                controls_visible: false
            }
        );

        view.finish_stream("Ready");
        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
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
        let permissions = PermissionState::new();
        let mut plan = PlanState::new();
        let mut transcript = TranscriptState::default();
        transcript.open_latest_assistant();

        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
            InputSurface::TranscriptExpansion
        );

        plan.open_view();
        assert_eq!(
            view.input_surface(&permissions, &plan, &transcript, true),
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
        assert_eq!(view.status, "Streaming");
        assert!(started_at.is_some());

        view.begin_context_compaction();

        assert!(view.is_streaming);
        assert!(view.compacting_context);
        assert_eq!(view.stream_started_at, started_at);
        assert_eq!(view.status, "Compacting context");

        view.resume_stream_after_context_compaction(started_at);

        assert!(view.is_streaming);
        assert!(!view.compacting_context);
        assert_eq!(view.stream_started_at, started_at);
        assert_eq!(view.status, "Streaming");

        view.finish_stream("Ready");

        assert!(!view.is_streaming);
        assert!(!view.compacting_context);
        assert_eq!(view.stream_started_at, None);
        assert_eq!(view.status, "Ready");
    }
}
