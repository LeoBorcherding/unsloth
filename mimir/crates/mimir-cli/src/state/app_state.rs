use std::time::Duration;

use cersei::events::{ContextCompactionOutcome, ToolResultCompaction};
use cersei::memory::SessionTranscript;
use cersei::prelude::Message;
use cersei::tools::permissions::{PermissionDecision, PermissionRequest};
use tokio::sync::oneshot;

use crate::file_reference::FileReferencePicker;

use super::{
    InputMode, InputSurface, PermissionApprovalAction, PermissionState, PlanState, StatsState,
    ToolFinishedUpdate, ToolStartedUpdate, TranscriptExpansion, TranscriptState, ViewState,
    input_mode::InputModeState,
    prompt::{PromptEditor, SubmittedPrompt, TextEdit},
    status::StatusState,
};

#[derive(Debug)]
pub struct AppState {
    pub transcript: TranscriptState,
    pub prompt: PromptEditor,
    pub(crate) file_references: FileReferencePicker,
    input: InputModeState,
    pub permissions: PermissionState,
    pub plan: PlanState,
    pub status: StatusState,
    pub stats: StatsState,
    pub view: ViewState,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            transcript: TranscriptState::default(),
            prompt: PromptEditor::new(),
            file_references: FileReferencePicker::default(),
            input: InputModeState::new(),
            permissions: PermissionState::new(),
            plan: PlanState::new(),
            status: StatusState::new(),
            stats: StatsState::default(),
            view: ViewState::default(),
        }
    }

    pub fn for_session(session_id: &str) -> Self {
        let mut state = Self::new();
        state.plan.start_session(session_id);
        state
    }

    pub fn set_status_items(&mut self, status: Vec<cersei::tools::status_update::StatusItem>) {
        self.status.set_items(status);
        self.view.dirty = true;
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.transcript.push_user(content);
        self.view.dirty = true;
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.transcript.push_system(content);
        self.view.dirty = true;
    }

    pub fn push_bash_transcript(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.transcript
            .push_bash(command, output, is_error, duration_ms);
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn begin_stream(&mut self) {
        self.view.begin_stream();
        self.scroll_to_bottom();
    }

    pub fn push_text_delta(&mut self, text: &str) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        self.transcript.push_text_delta(text);
        self.view.dirty = true;
    }

    pub fn push_thinking_delta(&mut self, text: &str) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        self.transcript.push_thinking_delta(text);
        self.view.dirty = true;
    }

    pub(crate) fn start_tool(&mut self, update: ToolStartedUpdate) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        if !self.transcript.start_tool(update) {
            return;
        }
        self.stats.record_tool();
        self.view.dirty = true;
    }

    pub(crate) fn finish_tool(&mut self, update: &ToolFinishedUpdate) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        if self.transcript.finish_tool(update) {
            self.view.dirty = true;
        }
    }

    pub fn apply_tool_result_compaction(&mut self, compaction: ToolResultCompaction) {
        if self.transcript.apply_tool_result_compaction(compaction) {
            self.view.dirty = true;
        }
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.view.set_status(status);
    }

    pub fn enqueue_permission_request(
        &mut self,
        request: PermissionRequest,
        respond_to: oneshot::Sender<PermissionDecision>,
    ) {
        self.permissions.enqueue(request, respond_to);
        self.view.set_status("Approval required");
        self.scroll_to_bottom();
    }

    pub fn approve_selected_permission(&mut self) {
        if self.permissions.resolve_selected() {
            self.view.set_status("Approved tool request");
            self.view.dirty = true;
        }
    }

    pub(crate) fn approve_permission_action(&mut self, action: PermissionApprovalAction) {
        if self.permissions.resolve(action) {
            self.view.set_status("Resolved tool request");
            self.view.dirty = true;
        }
    }

    pub fn deny_pending_permissions(&mut self, reason: impl Into<String>) {
        if self.permissions.deny_all(reason) > 0 {
            self.view.set_status("Denied tool request");
            self.view.dirty = true;
        }
    }

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let cleared = self.transcript.clear_active_user_requests();
        if cleared {
            self.clear_input();
        }
        cleared
    }

    pub fn begin_context_compaction(&mut self) {
        self.view.begin_context_compaction();
        self.scroll_to_bottom();
    }

    pub fn complete_context_compaction(&mut self, outcome: ContextCompactionOutcome) {
        let stream_started_at = self.view.stream_started_at;
        self.stats.update_context_compaction_outcome(&outcome);
        if self.transcript.has_progressing_parts() {
            self.commit_assistant();
        }
        self.transcript.push_context_compaction(outcome);
        self.view
            .resume_stream_after_context_compaction(stream_started_at);
        self.scroll_to_bottom();
    }

    pub fn commit_assistant(&mut self) {
        if !self.transcript.commit_assistant() {
            self.view.finish_stream("Ready");
            return;
        }

        self.stats.record_assistant_turn();
        self.view.finish_stream("Ready");
    }

    pub fn fail_stream(&mut self, message: impl Into<String>) {
        self.commit_assistant();
        self.push_system(format!("Error: {}", message.into()));
        self.view.finish_stream("Error");
    }

    pub fn cancel_stream(&mut self) {
        let cleared_user_request = self.clear_active_user_requests();
        if self.view.is_streaming || cleared_user_request {
            self.commit_assistant();
            self.push_system("Operation aborted");
            self.view.finish_stream("Operation aborted");
        } else {
            self.view.finish_stream("Ready");
        }
    }

    pub fn replace_history(&mut self, messages: &[Message]) {
        self.transcript.replace_history(messages);
        self.status = StatusState::from_messages(messages);
        let usage = cersei::persisted_usage_from_messages(messages);
        self.stats.update_cumulative_usage(
            usage.input_tokens,
            usage.output_tokens,
            usage.reasoning_tokens,
            usage.cost_usd.unwrap_or(0.0),
        );
        self.stats.replace_transcript_counts(
            self.transcript.assistant_turn_count(),
            self.transcript.tool_count(),
        );
        self.view.finish_stream("Ready");
        self.scroll_to_bottom();
    }

    pub fn replace_history_transcript(
        &mut self,
        transcript: &SessionTranscript,
    ) -> cersei::prelude::Result<Vec<Message>> {
        let messages = transcript.active_model_messages(None)?;
        self.transcript.replace_history_transcript(transcript)?;
        self.status = StatusState::from_messages(&messages);
        let usage = cersei::persisted_usage_from_messages(&messages);
        self.stats.update_cumulative_usage(
            usage.input_tokens,
            usage.output_tokens,
            usage.reasoning_tokens,
            usage.cost_usd.unwrap_or(0.0),
        );
        self.stats.replace_transcript_counts(
            self.transcript.assistant_turn_count(),
            self.transcript.tool_count(),
        );
        self.view.finish_stream("Ready");
        self.scroll_to_bottom();
        Ok(messages)
    }

    pub fn input_is_empty(&self) -> bool {
        self.prompt.is_empty()
    }

    pub const fn input_mode(&self) -> InputMode {
        self.input.mode()
    }

    pub(crate) fn input_surface(&self) -> InputSurface {
        self.view.input_surface(
            &self.permissions,
            &self.plan,
            &self.transcript,
            self.input_is_empty(),
        )
    }

    pub const fn is_bash_mode(&self) -> bool {
        self.input.is_bash()
    }

    pub const fn is_plan_mode(&self) -> bool {
        self.input.is_plan()
    }

    pub fn set_input_mode(&mut self, mode: InputMode) {
        self.input.set(mode);
        self.view.dirty = true;
    }

    pub fn toggle_plan_mode(&mut self) -> InputMode {
        let mode = self.input.toggle_plan();
        self.view.dirty = true;
        mode
    }

    pub fn enter_bash_mode(&mut self) {
        if self.input.enter_bash() {
            self.clear_input();
        }
    }

    pub fn exit_bash_mode(&mut self) {
        if self.input.exit_bash() {
            self.clear_input();
        }
    }

    pub const fn is_browsing_input_history(&self) -> bool {
        self.prompt.is_browsing_history()
    }

    pub fn stream_elapsed_secs(&self) -> Option<u64> {
        self.stream_elapsed()
            .map(|elapsed| elapsed.as_secs().max(1))
    }

    pub const fn transcript_generation(&self) -> u64 {
        self.transcript.transcript_generation()
    }

    pub const fn progressing_generation(&self) -> u64 {
        self.transcript.progressing_generation()
    }

    pub const fn transcript_expansion(&self) -> TranscriptExpansion {
        self.transcript.transcript_expansion()
    }

    pub const fn transcript_expansion_is_open(&self) -> bool {
        self.transcript.transcript_expansion_is_open()
    }

    pub fn stream_elapsed(&self) -> Option<Duration> {
        if !self.view.is_streaming {
            return None;
        }

        self.view
            .stream_started_at
            .map(|started_at| started_at.elapsed())
    }

    pub fn can_browse_input_history(&self) -> bool {
        self.prompt.can_browse_history()
    }

    pub(crate) fn apply_prompt_edit(&mut self, edit: TextEdit) {
        self.prompt.apply_edit(edit);
        self.view.dirty = true;
    }

    pub fn insert_prompt_newline(&mut self) {
        self.prompt.insert_newline();
        self.view.dirty = true;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.prompt.insert_str(text);
        self.view.dirty = true;
    }

    pub fn insert_paste(&mut self, text: &str) {
        self.prompt.insert_paste(text);
        self.view.dirty = true;
    }

    pub fn clear_input(&mut self) {
        self.prompt.clear();
        self.file_references.close();
        self.view.dirty = true;
    }

    pub fn submit_input(&mut self) -> Option<SubmittedPrompt> {
        let submitted = self.prompt.submit();
        self.file_references.close();
        self.view.dirty = true;
        submitted
    }

    pub fn history_previous(&mut self) {
        self.prompt.history_previous();
        self.file_references.close();
        self.view.dirty = true;
    }

    pub fn history_next(&mut self) {
        self.prompt.history_next();
        self.file_references.close();
        self.view.dirty = true;
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.transcript.scroll_up(rows);
        self.view.dirty = true;
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.transcript.scroll_down(rows);
        self.view.dirty = true;
    }

    pub fn scroll_to_top(&mut self) {
        self.transcript.scroll_to_top();
        self.view.dirty = true;
    }

    pub fn scroll_to_bottom(&mut self) {
        self.transcript.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn update_transcript_scroll_dimensions(
        &mut self,
        content_height: usize,
        viewport_height: u16,
    ) {
        self.transcript
            .update_scroll_dimensions(content_height, viewport_height);
    }

    pub fn transcript_scroll_offset(&self) -> u16 {
        self.transcript.transcript_scroll_offset()
    }

    pub fn transcript_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> u16 {
        self.transcript
            .transcript_scroll_offset_for_dimensions(content_height, viewport_height)
    }

    pub fn is_sticky_bottom(&self) -> bool {
        self.transcript.is_sticky_bottom()
    }

    pub const fn toggle_cursor(&mut self) {
        self.view.cursor_visible = !self.view.cursor_visible;
        self.view.dirty = true;
    }

    pub const fn mark_clean(&mut self) {
        self.view.dirty = false;
    }

    pub const fn request_redraw(&mut self) {
        self.view.dirty = true;
    }

    pub const fn quit(&mut self) {
        self.view.should_quit = true;
        self.view.dirty = true;
    }

    pub fn open_latest_assistant_transcript(&mut self) {
        self.transcript.open_latest_assistant();
        self.view.dirty = true;
    }

    pub fn show_full_session_transcript(&mut self) {
        if self.transcript.show_full_session() {
            self.view.dirty = true;
        }
    }

    pub fn close_transcript_expansion(&mut self) {
        if self.transcript.close_expansion_if_open() {
            self.view.dirty = true;
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
