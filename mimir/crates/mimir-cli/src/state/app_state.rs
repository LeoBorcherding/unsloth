use std::time::{Duration, Instant};

use cersei::events::{
    ContextCompactionResult, ContextSnapshot, SessionEvent, ToolResultCompaction,
};
use cersei::prelude::Message;
use cersei::tools::ToolPresentation;
use ratatui::layout::Rect;
use serde_json::Value;

use super::{
    BashTranscript, InputMode, PlanState, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{find_tool_mut, push_text_part, push_thinking_part, turns_from_messages},
    overlay::Overlay,
    prompt::{PromptEditor, TextEdit},
    scroll::TranscriptScroll,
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

#[derive(Debug, Clone)]
pub struct TranscriptState {
    pub turns: Vec<Turn>,
    pub streaming_parts: Vec<TurnPart>,
    pub(crate) transcript_scroll: TranscriptScroll,
    latest_transcript_scroll: TranscriptScroll,
    full_transcript_scroll: TranscriptScroll,
    transcript_expansion: TranscriptExpansion,
    transcript_generation: u64,
    streaming_generation: u64,
}

#[derive(Debug, Clone)]
pub struct StatsState {
    pub cumulative_input_tokens: u64,
    pub cumulative_output_tokens: u64,
    pub last_input_tokens: u64,
    pub last_output_tokens: u64,
    pub cost_usd: f64,
    pub context_token_estimate: u64,
    pub context_message_count: usize,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub tool_result_budget: usize,
    pub compression_level: String,
    pub turn_count: u32,
    pub tool_count: u32,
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
    stream_started_at: Option<Instant>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptExpansion {
    #[default]
    None,
    LatestAssistant,
    FullSession,
}

impl TranscriptState {
    pub const fn transcript_generation(&self) -> u64 {
        self.transcript_generation
    }

    pub const fn streaming_generation(&self) -> u64 {
        self.streaming_generation
    }

    pub const fn transcript_expansion(&self) -> TranscriptExpansion {
        self.transcript_expansion
    }

    pub const fn transcript_expansion_is_open(&self) -> bool {
        !matches!(self.transcript_expansion, TranscriptExpansion::None)
    }

    pub fn transcript_scroll_offset(&self) -> u16 {
        self.active_scroll().offset()
    }

    pub fn transcript_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> u16 {
        self.active_scroll()
            .offset_for_dimensions(content_height, viewport_height)
    }

    pub fn is_sticky_bottom(&self) -> bool {
        self.active_scroll().is_sticky_bottom()
    }

    fn scroll_up(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_up(rows);
    }

    fn scroll_down(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_down(rows);
    }

    fn scroll_to_top(&mut self) {
        self.active_scroll_mut().scroll_to_top();
    }

    fn scroll_to_bottom(&mut self) {
        self.active_scroll_mut().scroll_to_bottom();
    }

    fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.active_scroll_mut()
            .update_dimensions(content_height, viewport_height);
    }

    const fn mark_transcript_changed(&mut self) {
        self.transcript_generation = self.transcript_generation.saturating_add(1);
    }

    const fn mark_streaming_changed(&mut self) {
        self.streaming_generation = self.streaming_generation.saturating_add(1);
    }

    const fn active_scroll(&self) -> TranscriptScroll {
        match self.transcript_expansion {
            TranscriptExpansion::None => self.transcript_scroll,
            TranscriptExpansion::LatestAssistant => self.latest_transcript_scroll,
            TranscriptExpansion::FullSession => self.full_transcript_scroll,
        }
    }

    fn active_scroll_mut(&mut self) -> &mut TranscriptScroll {
        match self.transcript_expansion {
            TranscriptExpansion::None => &mut self.transcript_scroll,
            TranscriptExpansion::LatestAssistant => &mut self.latest_transcript_scroll,
            TranscriptExpansion::FullSession => &mut self.full_transcript_scroll,
        }
    }
}

impl AppState {
    pub fn new() -> Self {
        Self {
            transcript: TranscriptState {
                turns: Vec::new(),
                streaming_parts: Vec::new(),
                transcript_scroll: TranscriptScroll::new(),
                latest_transcript_scroll: TranscriptScroll::new(),
                full_transcript_scroll: TranscriptScroll::new(),
                transcript_expansion: TranscriptExpansion::None,
                transcript_generation: 0,
                streaming_generation: 0,
            },
            prompt: PromptEditor::new(),
            input_mode: InputMode::Chat,
            bash_return_input_mode: None,
            plan: PlanState::new(),
            todos: TodoState::new(),
            stats: StatsState {
                cumulative_input_tokens: 0,
                cumulative_output_tokens: 0,
                last_input_tokens: 0,
                last_output_tokens: 0,
                cost_usd: 0.0,
                context_token_estimate: 0,
                context_message_count: 0,
                context_window: 0,
                tool_result_chars: 0,
                tool_result_budget: 0,
                compression_level: "off".to_string(),
                turn_count: 0,
                tool_count: 0,
            },
            view: ViewState {
                overlay: Overlay::None,
                is_streaming: false,
                status: "Ready".to_string(),
                cursor_visible: true,
                should_quit: false,
                dirty: true,
                messages_area: None,
                compacting_context: false,
                stream_started_at: None,
            },
        }
    }

    pub fn set_todos(&mut self, todos: Vec<cersei::tools::todo_write::TodoItem>) {
        self.todos.set_items(todos);
        self.view.dirty = true;
    }

    pub(crate) fn apply_session_event(&mut self, event: SessionEvent) {
        match event {
            SessionEvent::TextDelta(text) => self.push_text_delta(&text),
            SessionEvent::ThinkingDelta(text) => self.push_thinking_delta(&text),
            SessionEvent::ToolStarted {
                name,
                id,
                input,
                presentation,
            } => {
                self.start_tool(id, name, &input, presentation);
            }
            SessionEvent::ToolFinished {
                name,
                id,
                result,
                is_error,
                details,
                presentation,
                duration,
            } => self.finish_tool(
                &id,
                &name,
                &result,
                is_error,
                &details,
                presentation,
                Some(duration),
            ),
            SessionEvent::ToolResultCompacted(compaction) => {
                self.apply_tool_result_compaction(compaction);
            }
            SessionEvent::Status(status) => self.set_status(status),
            SessionEvent::CumulativeUsage {
                cumulative_cost,
                input_tokens,
                output_tokens,
                ..
            } => self.update_cumulative_usage(input_tokens, output_tokens, cumulative_cost),
            SessionEvent::TurnComplete { usage, .. } => {
                self.update_last_turn_usage(usage.input_tokens, usage.output_tokens);
            }
            SessionEvent::ContextSnapshot(snapshot) => self.update_context_snapshot(&snapshot),
            SessionEvent::ContextCompactionStarted(_) => self.begin_context_compaction(),
            SessionEvent::ContextCompactionFinished(result) => {
                self.finish_context_compaction(result);
            }
            SessionEvent::Error(message) => self.fail_stream(message),
            SessionEvent::Complete(_) => self.commit_assistant(),
            SessionEvent::PlanSubmitted { .. }
            | SessionEvent::PlanUpdated { .. }
            | SessionEvent::PlanModeNudged(_)
            | SessionEvent::TurnStart { .. }
            | SessionEvent::ModelRequestStart { .. }
            | SessionEvent::ModelResponseStart { .. }
            | SessionEvent::TokenWarning { .. }
            | SessionEvent::SessionLoaded { .. }
            | SessionEvent::SessionSaved { .. } => {}
        }
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.transcript.turns.push(Turn {
            role: TurnRole::User,
            parts: vec![TurnPart::Text(content.into())],
        });
        self.mark_transcript_changed();
        self.view.dirty = true;
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.transcript.turns.push(Turn {
            role: TurnRole::System,
            parts: vec![TurnPart::Text(content.into())],
        });
        self.mark_transcript_changed();
        self.view.dirty = true;
    }

    pub fn push_bash_transcript(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.transcript.turns.push(Turn {
            role: TurnRole::User,
            parts: vec![TurnPart::Bash(BashTranscript {
                command: command.into(),
                output: output.into(),
                is_error,
                duration_ms,
            })],
        });
        self.mark_transcript_changed();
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
        push_text_part(&mut self.transcript.streaming_parts, text);
        self.mark_streaming_changed();
        self.view.dirty = true;
    }

    pub fn push_thinking_delta(&mut self, text: &str) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        push_thinking_part(&mut self.transcript.streaming_parts, text);
        self.mark_streaming_changed();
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
            .streaming_parts
            .push(TurnPart::Tool(ToolCall::running(
                id,
                name,
                arguments,
                presentation,
            )));
        self.stats.tool_count = self.stats.tool_count.saturating_add(1);
        self.mark_streaming_changed();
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
        let duration_ms =
            duration.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX));
        let status = if is_error {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };

        if let Some(tool) = find_tool_mut(&mut self.transcript.streaming_parts, id, name) {
            tool.finish(status, result, details, presentation, duration_ms);
        } else {
            if !self.view.is_streaming {
                self.begin_stream();
            }
            let mut tool = ToolCall::running(id, name, &Value::Null, presentation.clone());
            tool.finish(status, result, details, presentation, duration_ms);
            self.transcript.streaming_parts.push(TurnPart::Tool(tool));
        }
        self.mark_streaming_changed();
        self.view.dirty = true;
    }

    pub fn apply_tool_result_compaction(&mut self, compaction: ToolResultCompaction) {
        let Some(tool_call_id) = compaction
            .tool_call_id
            .clone()
            .filter(|tool_call_id| !tool_call_id.is_empty())
        else {
            return;
        };

        if let Some(tool) = find_tool_by_id_mut(&mut self.transcript.streaming_parts, &tool_call_id)
        {
            tool.add_model_compaction(compaction);
            self.mark_streaming_changed();
            self.view.dirty = true;
            return;
        }

        for turn in self.transcript.turns.iter_mut().rev() {
            if let Some(tool) = find_tool_by_id_mut(&mut turn.parts, &tool_call_id) {
                tool.add_model_compaction(compaction);
                self.mark_transcript_changed();
                self.view.dirty = true;
                return;
            }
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
        if !self.transcript.streaming_parts.is_empty() {
            self.commit_assistant();
        }
        self.transcript.turns.push(Turn {
            role: TurnRole::System,
            parts: vec![TurnPart::Compaction(result)],
        });
        self.mark_transcript_changed();
        self.view.is_streaming = true;
        self.view.compacting_context = false;
        self.view.stream_started_at = stream_started_at.or_else(|| Some(Instant::now()));
        self.view.status = "Streaming".to_string();
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn commit_assistant(&mut self) {
        if self.transcript.streaming_parts.is_empty() {
            self.view.is_streaming = false;
            self.view.compacting_context = false;
            self.view.stream_started_at = None;
            self.view.status = "Ready".to_string();
            self.view.dirty = true;
            return;
        }

        self.transcript.turns.push(Turn {
            role: TurnRole::Assistant,
            parts: std::mem::take(&mut self.transcript.streaming_parts),
        });
        self.stats.turn_count = self.stats.turn_count.saturating_add(1);
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.stream_started_at = None;
        self.view.status = "Ready".to_string();
        self.mark_transcript_changed();
        self.mark_streaming_changed();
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
        self.transcript.turns = turns_from_messages(messages);
        self.todos = TodoState::from_messages(messages);
        self.mark_transcript_changed();
        self.transcript.streaming_parts.clear();
        self.mark_streaming_changed();
        self.view.is_streaming = false;
        self.view.compacting_context = false;
        self.view.stream_started_at = None;
        self.transcript.transcript_expansion = TranscriptExpansion::None;
        self.transcript.transcript_scroll.scroll_to_bottom();
        self.transcript.latest_transcript_scroll.scroll_to_bottom();
        self.transcript.full_transcript_scroll.scroll_to_bottom();
        self.stats.turn_count = bounded_count(
            self.transcript
                .turns
                .iter()
                .filter(|turn| turn.role == TurnRole::Assistant)
                .count(),
        );
        self.stats.tool_count =
            bounded_count(self.transcript.turns.iter().map(Turn::tool_count).sum());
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
        self.transcript.transcript_expansion = TranscriptExpansion::LatestAssistant;
        self.transcript.latest_transcript_scroll.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn show_full_session_transcript(&mut self) {
        if self.transcript.transcript_expansion_is_open() {
            self.transcript.transcript_expansion = TranscriptExpansion::FullSession;
            self.transcript.full_transcript_scroll.scroll_to_bottom();
            self.view.dirty = true;
        }
    }

    pub fn close_transcript_expansion(&mut self) {
        if self.transcript.transcript_expansion_is_open() {
            self.transcript.transcript_expansion = TranscriptExpansion::None;
            self.view.dirty = true;
        }
    }

    const fn mark_transcript_changed(&mut self) {
        self.transcript.mark_transcript_changed();
    }

    const fn mark_streaming_changed(&mut self) {
        self.transcript.mark_streaming_changed();
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

fn find_tool_by_id_mut<'a>(parts: &'a mut [TurnPart], id: &str) -> Option<&'a mut ToolCall> {
    parts.iter_mut().rev().find_map(|part| match part {
        TurnPart::Tool(tool) if tool.id == id => Some(tool),
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::Tool(_)
        | TurnPart::Bash(_)
        | TurnPart::Compaction(_) => None,
    })
}

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei::events::ContextCompactionStart;
    use cersei::prelude::ContentBlock;
    use cersei::types::{StopReason, ToolResultContent, Usage};

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_) => {
                panic!("expected tool part");
            }
        }
    }

    #[test]
    fn push_user_marks_state_dirty() {
        let mut state = AppState::new();
        state.view.dirty = false;

        state.push_user("hello");

        assert!(state.view.dirty);
        assert_eq!(state.transcript.turns.len(), 1);
        assert_eq!(state.transcript.turns[0].role, TurnRole::User);
        assert_eq!(state.transcript.turns[0].text_content(), "hello");
    }

    #[test]
    fn agent_text_delta_starts_streaming() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::TextDelta("hello".to_string()));

        assert!(state.view.is_streaming);
        assert_eq!(
            state.transcript.streaming_parts,
            vec![TurnPart::Text("hello".to_string())]
        );
        assert_eq!(state.view.status, "Streaming");
    }

    #[test]
    fn usage_events_keep_cumulative_and_last_turn_separate() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::CumulativeUsage {
            turn_cost: 0.4,
            cumulative_cost: 1.2,
            input_tokens: 104_000,
            output_tokens: 3_300,
        });
        state.apply_session_event(SessionEvent::TurnComplete {
            turn: 3,
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 15_700,
                output_tokens: 1_800,
                total_tokens: 17_500,
                cost_usd: None,
                provider_usage: serde_json::Value::Null,
            },
        });

        assert_eq!(state.stats.cumulative_input_tokens, 104_000);
        assert_eq!(state.stats.cumulative_output_tokens, 3_300);
        assert_eq!(state.stats.last_input_tokens, 15_700);
        assert_eq!(state.stats.last_output_tokens, 1_800);
        assert!((state.stats.cost_usd - 1.2).abs() < f64::EPSILON);
    }

    #[test]
    fn context_snapshot_updates_footer_stats() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::ContextSnapshot(ContextSnapshot {
            turn: 2,
            message_count: 11,
            token_estimate: 15_700,
            context_window: 200_000,
            tool_result_chars: 49_800,
            tool_result_budget: 50_000,
            compression_level: "off".to_string(),
            tool_results_by_tool: Vec::new(),
        }));

        assert_eq!(state.stats.context_token_estimate, 15_700);
        assert_eq!(state.stats.context_message_count, 11);
        assert_eq!(state.stats.context_window, 200_000);
        assert_eq!(state.stats.tool_result_chars, 49_800);
        assert_eq!(state.stats.tool_result_budget, 50_000);
        assert_eq!(state.stats.compression_level, "off");
    }

    #[test]
    fn compaction_events_show_activity_and_insert_notice() {
        let mut state = AppState::new();

        state.push_text_delta("answer before compaction");
        state.apply_session_event(SessionEvent::ContextCompactionStarted(
            ContextCompactionStart {
                turn: 2,
                tokens_before: 233_509,
                messages_before: 44,
            },
        ));

        assert!(state.view.is_streaming);
        assert!(state.view.compacting_context);
        assert_eq!(state.view.status, "Compacting context");

        state.apply_session_event(SessionEvent::ContextCompactionFinished(
            ContextCompactionResult {
                turn: 2,
                tokens_before: 233_509,
                tokens_after: 21_004,
                messages_before: 44,
                messages_after: 11,
                strategy: cersei::events::ContextCompactionStrategy::LlmSummary,
                summary: "Kept the important context.".to_string(),
            },
        ));

        assert!(state.view.is_streaming);
        assert!(!state.view.compacting_context);
        assert_eq!(state.transcript.turns.len(), 2);
        assert_eq!(state.transcript.turns[0].role, TurnRole::Assistant);
        assert!(matches!(
            state.transcript.turns[1].parts[0],
            TurnPart::Compaction(_)
        ));
    }

    #[test]
    fn streaming_text_commits_to_assistant_turn() {
        let mut state = AppState::new();

        state.push_text_delta("hello");
        state.push_thinking_delta("thinking");
        state.commit_assistant();

        assert!(!state.view.is_streaming);
        assert_eq!(state.transcript.turns.len(), 1);
        assert_eq!(state.transcript.turns[0].role, TurnRole::Assistant);
        assert_eq!(
            state.transcript.turns[0].parts,
            vec![
                TurnPart::Text("hello".to_string()),
                TurnPart::Thinking("thinking".to_string())
            ]
        );
        assert!(state.transcript.streaming_parts.is_empty());
    }

    #[test]
    fn tool_finish_matches_by_id() {
        let mut state = AppState::new();

        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        state.finish_tool(
            "tool-1",
            "OtherName",
            "done",
            false,
            &serde_json::Value::Null,
            ToolPresentation::default(),
            Some(Duration::from_millis(12)),
        );

        assert_eq!(state.transcript.streaming_parts.len(), 1);
        let tool = tool_part(&state.transcript.streaming_parts[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output_full(), Some("done"));
    }

    #[test]
    fn tool_result_compaction_attaches_to_streaming_tool_by_id() {
        let mut state = AppState::new();
        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );

        state.apply_session_event(SessionEvent::ToolResultCompacted(
            ToolResultCompaction::new(
                cersei::events::ToolResultCompactionStage::PreContextCap,
                "Read",
                12_000,
                1_200,
                "generic-line-cap",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        ));

        let tool = tool_part(&state.transcript.streaming_parts[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].tool_call_id.as_deref(),
            Some("tool-1")
        );
    }

    #[test]
    fn tool_result_compaction_attaches_to_committed_tool_by_id() {
        let mut state = AppState::new();
        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        state.finish_tool(
            "tool-1",
            "Read",
            "1  fn main() {}",
            false,
            &serde_json::Value::Null,
            ToolPresentation::default(),
            None,
        );
        state.commit_assistant();

        state.apply_session_event(SessionEvent::ToolResultCompacted(
            ToolResultCompaction::new(
                cersei::events::ToolResultCompactionStage::Budget,
                "Read",
                12_000,
                1_200,
                "structured-budget-profile",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        ));

        let tool = tool_part(&state.transcript.turns[0].parts[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].stage,
            cersei::events::ToolResultCompactionStage::Budget
        );
    }

    #[test]
    fn streaming_parts_preserve_text_tool_text_order() {
        let mut state = AppState::new();

        state.push_text_delta("before");
        state.start_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            ToolPresentation::default(),
        );
        state.finish_tool(
            "tool-1",
            "Bash",
            "ok",
            false,
            &serde_json::Value::Null,
            ToolPresentation::default(),
            None,
        );
        state.push_text_delta("after");
        state.commit_assistant();

        assert_eq!(state.transcript.turns.len(), 1);
        assert!(matches!(
            state.transcript.turns[0].parts[0],
            TurnPart::Text(_)
        ));
        assert!(matches!(
            state.transcript.turns[0].parts[1],
            TurnPart::Tool(_)
        ));
        assert!(matches!(
            state.transcript.turns[0].parts[2],
            TurnPart::Text(_)
        ));
    }

    #[test]
    fn prompt_input_accepts_utf8_text() {
        let mut state = AppState::new();

        state.insert_str("aé");

        assert_eq!(state.prompt.text(), "aé");
    }

    #[test]
    fn submit_input_trims_and_records_history() {
        let mut state = AppState::new();
        state.insert_str("  hello agent  ");

        let submitted = state.submit_input();

        assert_eq!(submitted.as_deref(), Some("hello agent"));
        assert!(state.input_is_empty());
        assert_eq!(state.prompt.history(), ["hello agent"]);
    }

    #[test]
    fn toggle_cursor_marks_state_dirty() {
        let mut state = AppState::new();
        state.view.dirty = false;

        state.toggle_cursor();

        assert!(!state.view.cursor_visible);
        assert!(state.view.dirty);
    }

    #[test]
    fn request_redraw_marks_state_dirty() {
        let mut state = AppState::new();
        state.mark_clean();

        state.request_redraw();

        assert!(state.view.dirty);
    }

    #[test]
    fn committed_turns_increment_transcript_generation() {
        let mut state = AppState::new();
        let initial_generation = state.transcript.transcript_generation();

        state.push_user("hello");
        let user_generation = state.transcript.transcript_generation();
        state.push_text_delta("hi");
        state.commit_assistant();
        let assistant_generation = state.transcript.transcript_generation();

        assert!(user_generation > initial_generation);
        assert!(assistant_generation > user_generation);
    }

    #[test]
    fn replace_history_maps_sdk_messages_to_turns() {
        let mut state = AppState::new();
        let generation = state.transcript.transcript_generation();

        state.replace_history(&[
            Message::user("hello"),
            Message::assistant("hi"),
            Message::system("note"),
        ]);

        assert_eq!(state.transcript.turns.len(), 3);
        assert_eq!(state.transcript.turns[0].role, TurnRole::User);
        assert_eq!(state.transcript.turns[1].role, TurnRole::Assistant);
        assert_eq!(state.stats.turn_count, 1);
        assert!(state.is_sticky_bottom());
        assert!(state.transcript.transcript_generation() > generation);
    }

    #[test]
    fn replace_history_pairs_tool_result_to_original_tool_call() {
        let mut state = AppState::new();

        state.replace_history(&[
            Message::assistant_blocks(vec![
                ContentBlock::Text {
                    text: "before".to_string(),
                },
                ContentBlock::ToolCall {
                    id: "tool-1".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "echo ok" }),
                    provider_data: serde_json::Value::Null,
                },
                ContentBlock::Text {
                    text: "after".to_string(),
                },
            ]),
            Message::tool_result("tool-1", "Bash", "ok", false),
        ]);

        assert_eq!(state.transcript.turns.len(), 1);
        assert_eq!(state.transcript.turns[0].parts.len(), 3);
        assert!(matches!(
            state.transcript.turns[0].parts[0],
            TurnPart::Text(_)
        ));
        let tool = tool_part(&state.transcript.turns[0].parts[1]);
        assert_eq!(tool.input.summary, "echo ok");
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("ok"));
        assert!(matches!(
            state.transcript.turns[0].parts[2],
            TurnPart::Text(_)
        ));
    }

    #[test]
    fn replace_history_restores_todo_snapshot() {
        let mut state = AppState::new();

        state.replace_history(&[
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "todo-1".to_string(),
                name: cersei::tools::tool_names::TODO_WRITE.to_string(),
                arguments: serde_json::json!({
                    "todos": [
                        {"content": "Old", "status": "pending", "activeForm": "Doing old"}
                    ]
                }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result_with_details(
                "todo-1",
                cersei::tools::tool_names::TODO_WRITE,
                ToolResultContent::Text("Todos updated".to_string()),
                false,
                serde_json::json!({
                    "tool": cersei::tools::tool_names::TODO_WRITE,
                    "todos": [
                        {"content": "Map repository", "status": "completed", "activeForm": "Mapping repository"},
                        {"content": "Inspect package", "status": "in_progress", "activeForm": "Inspecting package"}
                    ],
                    "completed": 1,
                    "total": 2
                }),
            ),
        ]);

        assert_eq!(state.todos.total_count(), 2);
        assert_eq!(state.todos.completed_count(), 1);
        assert_eq!(state.todos.items()[1].content, "Inspect package");
    }

    #[test]
    fn transcript_expansion_state_opens_full_session_and_closes() {
        let mut state = AppState::new();

        state.open_latest_assistant_transcript();
        assert_eq!(
            state.transcript.transcript_expansion(),
            TranscriptExpansion::LatestAssistant
        );

        state.show_full_session_transcript();
        assert_eq!(
            state.transcript.transcript_expansion(),
            TranscriptExpansion::FullSession
        );

        state.close_transcript_expansion();
        assert_eq!(
            state.transcript.transcript_expansion(),
            TranscriptExpansion::None
        );
    }

    #[test]
    fn transcript_scroll_state_is_separate_per_expansion_mode() {
        let mut state = AppState::new();
        state.update_transcript_scroll_dimensions(100, 10);
        state.scroll_up(5);
        assert_eq!(state.transcript.transcript_scroll_offset(), 85);

        state.open_latest_assistant_transcript();
        state.update_transcript_scroll_dimensions(30, 10);
        assert_eq!(state.transcript.transcript_scroll_offset(), 20);
        state.scroll_up(3);
        assert_eq!(state.transcript.transcript_scroll_offset(), 17);

        state.show_full_session_transcript();
        state.update_transcript_scroll_dimensions(50, 10);
        assert_eq!(state.transcript.transcript_scroll_offset(), 40);

        state.close_transcript_expansion();
        assert_eq!(state.transcript.transcript_scroll_offset(), 85);
    }
}
