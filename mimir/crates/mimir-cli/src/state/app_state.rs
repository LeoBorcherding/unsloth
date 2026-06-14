use std::time::{Duration, Instant};

use cersei::events::{ContextCompactionResult, ContextSnapshot, ToolResultCompaction};
use cersei::prelude::Message;
use cersei::tools::ToolPresentation;
use serde_json::Value;

use super::{
    InputMode, PlanState, StatsState, TranscriptExpansion, TranscriptState, ViewState,
    prompt::{PromptEditor, TextEdit},
    todo::TodoState,
};

#[derive(Debug, Clone)]
pub struct AppState {
    pub transcript: TranscriptState,
    pub prompt: PromptEditor,
    pub input_mode: InputMode,
    bash_return_input_mode: Option<InputMode>,
    pub plan: PlanState,
    pub todos: TodoState,
    pub stats: StatsState,
    pub view: ViewState,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            transcript: TranscriptState::default(),
            prompt: PromptEditor::new(),
            input_mode: InputMode::Chat,
            bash_return_input_mode: None,
            plan: PlanState::new(),
            todos: TodoState::new(),
            stats: StatsState::default(),
            view: ViewState::default(),
        }
    }

    pub fn set_todos(&mut self, todos: Vec<cersei::tools::todo_write::TodoItem>) {
        self.todos.set_items(todos);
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
        self.view.is_streaming = true;
        self.view.compacting_context = false;
        self.view.stream_started_at = Some(Instant::now());
        self.view.status = "Streaming".to_string();
        self.scroll_to_bottom();
        self.view.dirty = true;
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

    pub fn start_tool(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        self.transcript
            .start_tool(id, name, arguments, presentation);
        self.stats.tool_count = self.stats.tool_count.saturating_add(1);
        self.view.dirty = true;
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "state transition mirrors SessionEvent::ToolFinished fields"
    )]
    pub fn finish_tool(
        &mut self,
        id: &str,
        name: &str,
        result: &str,
        is_error: bool,
        details: &Value,
        presentation: ToolPresentation,
        duration: Option<Duration>,
    ) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        self.transcript
            .finish_tool(id, name, result, is_error, details, presentation, duration);
        self.view.dirty = true;
    }

    pub fn apply_tool_result_compaction(&mut self, compaction: ToolResultCompaction) {
        if self.transcript.apply_tool_result_compaction(compaction) {
            self.view.dirty = true;
        }
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.view.status = status.into();
        self.view.dirty = true;
    }

    pub const fn update_cumulative_usage(
        &mut self,
        input_tokens: u64,
        output_tokens: u64,
        cost_usd: f64,
    ) {
        self.stats.cumulative_input_tokens = input_tokens;
        self.stats.cumulative_output_tokens = output_tokens;
        self.stats.cost_usd = cost_usd;
        self.view.dirty = true;
    }

    pub const fn update_last_turn_usage(&mut self, input_tokens: u64, output_tokens: u64) {
        self.stats.last_input_tokens = input_tokens;
        self.stats.last_output_tokens = output_tokens;
        self.view.dirty = true;
    }

    pub(crate) fn update_context_snapshot(&mut self, snapshot: &ContextSnapshot) {
        self.stats.context_token_estimate = snapshot.token_estimate;
        self.stats.context_message_count = snapshot.message_count;
        self.stats.context_window = snapshot.context_window;
        self.stats.tool_result_chars = snapshot.tool_result_chars;
        self.stats.tool_result_budget = snapshot.tool_result_budget;
        self.stats
            .compression_level
            .clone_from(&snapshot.compression_level);
        self.view.dirty = true;
    }

    pub fn begin_context_compaction(&mut self) {
        self.view.is_streaming = true;
        self.view.compacting_context = true;
        if self.view.stream_started_at.is_none() {
            self.view.stream_started_at = Some(Instant::now());
        }
        self.view.status = "Compacting context".to_string();
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn finish_context_compaction(&mut self, result: ContextCompactionResult) {
        let stream_started_at = self.view.stream_started_at;
        if self.transcript.has_streaming_parts() {
            self.commit_assistant();
        }
        self.transcript.push_context_compaction(result);
        self.view.is_streaming = true;
        self.view.compacting_context = false;
        self.view.stream_started_at = stream_started_at.or_else(|| Some(Instant::now()));
        self.view.status = "Streaming".to_string();
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn commit_assistant(&mut self) {
        if !self.transcript.commit_assistant() {
            self.view.is_streaming = false;
            self.view.compacting_context = false;
            self.view.stream_started_at = None;
            self.view.status = "Ready".to_string();
            self.view.dirty = true;
            return;
        }

        self.stats.turn_count = self.stats.turn_count.saturating_add(1);
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.stream_started_at = None;
        self.view.status = "Ready".to_string();
        self.view.dirty = true;
    }

    pub fn fail_stream(&mut self, message: impl Into<String>) {
        self.commit_assistant();
        self.push_system(format!("Error: {}", message.into()));
        self.view.status = "Error".to_string();
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.dirty = true;
    }

    pub fn cancel_stream(&mut self) {
        if self.view.is_streaming {
            self.commit_assistant();
            self.push_system("Operation aborted");
            self.view.status = "Operation aborted".to_string();
        } else {
            self.view.status = "Ready".to_string();
        }
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.stream_started_at = None;
        self.view.dirty = true;
    }

    pub fn replace_history(&mut self, messages: &[Message]) {
        self.transcript.replace_history(messages);
        self.todos = TodoState::from_messages(messages);
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.stream_started_at = None;
        self.stats.turn_count = bounded_count(self.transcript.assistant_turn_count());
        self.stats.tool_count = bounded_count(self.transcript.tool_count());
        self.view.status = "Ready".to_string();
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn input_is_empty(&self) -> bool {
        self.prompt.is_empty()
    }

    pub const fn is_bash_mode(&self) -> bool {
        matches!(self.input_mode, InputMode::Bash)
    }

    pub const fn is_plan_mode(&self) -> bool {
        matches!(self.input_mode, InputMode::Plan)
    }

    pub fn set_input_mode(&mut self, mode: InputMode) {
        self.input_mode = mode;
        if !matches!(mode, InputMode::Bash) {
            self.bash_return_input_mode = None;
        }
        self.view.dirty = true;
    }

    pub fn toggle_plan_mode(&mut self) -> InputMode {
        let mode = if self.is_plan_mode() {
            InputMode::Chat
        } else {
            InputMode::Plan
        };
        self.set_input_mode(mode);
        mode
    }

    pub fn enter_bash_mode(&mut self) {
        if matches!(self.input_mode, InputMode::Bash) {
            return;
        }
        self.bash_return_input_mode = Some(self.input_mode);
        self.input_mode = InputMode::Bash;
        self.clear_input();
        self.view.dirty = true;
    }

    pub fn exit_bash_mode(&mut self) {
        if !matches!(self.input_mode, InputMode::Bash) {
            return;
        }
        self.input_mode = self
            .bash_return_input_mode
            .take()
            .unwrap_or(InputMode::Chat);
        self.clear_input();
        self.view.dirty = true;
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

    pub const fn streaming_generation(&self) -> u64 {
        self.transcript.streaming_generation()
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
        self.view.dirty = true;
    }

    pub fn submit_input(&mut self) -> Option<String> {
        let submitted = self.prompt.submit();
        self.view.dirty = true;
        submitted
    }

    pub fn history_previous(&mut self) {
        self.prompt.history_previous();
        self.view.dirty = true;
    }

    pub fn history_next(&mut self) {
        self.prompt.history_next();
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

    pub fn plan_scroll_up(&mut self, rows: u16) {
        self.plan.scroll_up(rows);
        self.view.dirty = true;
    }

    pub fn plan_scroll_down(&mut self, rows: u16) {
        self.plan.scroll_down(rows);
        self.view.dirty = true;
    }

    pub fn plan_scroll_to_top(&mut self) {
        self.plan.scroll_to_top();
        self.view.dirty = true;
    }

    pub fn plan_scroll_to_bottom(&mut self) {
        self.plan.scroll_to_bottom();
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

    pub fn update_plan_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.plan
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

    pub fn plan_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> u16 {
        self.plan
            .scroll_offset_for_dimensions(content_height, viewport_height)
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

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests;
