use std::time::{Duration, Instant};

use cersei::events::AgentEvent;
use cersei::prelude::Message;
use crossterm::event::KeyEvent;

use super::{
    ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{
        find_tool_mut, latest_truncated_transcript_tool, push_text_part, push_thinking_part,
        tool_input_summary, turns_from_messages,
    },
    overlay::{Overlay, ToolOutputOverlay},
    prompt::PromptEditor,
    scroll::TranscriptScroll,
};

#[cfg(test)]
use super::conversation::TOOL_OUTPUT_PREVIEW_CHARS;

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI state keeps independent render, scroll, cursor, and lifecycle flags"
)]
pub struct AppState {
    pub turns: Vec<Turn>,
    pub streaming_parts: Vec<TurnPart>,
    pub prompt: PromptEditor,
    pub overlay: Overlay,
    pub is_streaming: bool,
    pub status: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub context_pct: f64,
    pub turn_count: u32,
    pub tool_count: u32,
    pub(crate) transcript_scroll: TranscriptScroll,
    pub cursor_visible: bool,
    pub should_quit: bool,
    pub dirty: bool,
    stream_started_at: Option<Instant>,
    transcript_generation: u64,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            turns: Vec::new(),
            streaming_parts: Vec::new(),
            prompt: PromptEditor::new(),
            overlay: Overlay::None,
            is_streaming: false,
            status: "Ready".to_string(),
            input_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            context_pct: 0.0,
            turn_count: 0,
            tool_count: 0,
            transcript_scroll: TranscriptScroll::new(),
            cursor_visible: true,
            should_quit: false,
            dirty: true,
            stream_started_at: None,
            transcript_generation: 0,
        }
    }

    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TextDelta(text) => self.push_text_delta(&text),
            AgentEvent::ThinkingDelta(text) => self.push_thinking_delta(&text),
            AgentEvent::ToolStart { name, id, input } => {
                self.start_tool(id, name, tool_input_summary(&input));
            }
            AgentEvent::ToolEnd {
                name,
                id,
                result,
                is_error,
                duration,
            } => self.finish_tool(&id, &name, &result, is_error, Some(duration)),
            AgentEvent::Status(status) => self.set_status(status),
            AgentEvent::CostUpdate {
                cumulative_cost,
                input_tokens,
                output_tokens,
                ..
            } => self.update_usage(input_tokens, output_tokens, Some(cumulative_cost)),
            AgentEvent::TurnComplete { usage, .. } => {
                self.update_usage(usage.input_tokens, usage.output_tokens, usage.cost_usd);
            }
            AgentEvent::TokenWarning { pct_used, .. } => self.update_context(pct_used),
            AgentEvent::Error(message) => self.fail_stream(message),
            AgentEvent::Complete(_) => self.commit_assistant(),
            _ => {}
        }
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.turns.push(Turn {
            role: TurnRole::User,
            parts: vec![TurnPart::Text(content.into())],
        });
        self.mark_transcript_changed();
        self.dirty = true;
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.turns.push(Turn {
            role: TurnRole::System,
            parts: vec![TurnPart::Text(content.into())],
        });
        self.mark_transcript_changed();
        self.dirty = true;
    }

    pub fn begin_stream(&mut self) {
        self.is_streaming = true;
        self.stream_started_at = Some(Instant::now());
        self.status = "Streaming".to_string();
        self.scroll_to_bottom();
        self.dirty = true;
    }

    pub fn push_text_delta(&mut self, text: &str) {
        if !self.is_streaming {
            self.begin_stream();
        }
        push_text_part(&mut self.streaming_parts, text);
        self.dirty = true;
    }

    pub fn push_thinking_delta(&mut self, text: &str) {
        if !self.is_streaming {
            self.begin_stream();
        }
        push_thinking_part(&mut self.streaming_parts, text);
        self.dirty = true;
    }

    pub fn start_tool(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        input_summary: impl Into<String>,
    ) {
        if !self.is_streaming {
            self.begin_stream();
        }
        self.streaming_parts
            .push(TurnPart::Tool(ToolCall::running(id, name, input_summary)));
        self.tool_count = self.tool_count.saturating_add(1);
        self.dirty = true;
    }

    pub fn finish_tool(
        &mut self,
        id: &str,
        name: &str,
        result: &str,
        is_error: bool,
        duration: Option<Duration>,
    ) {
        let duration_ms =
            duration.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX));
        let status = if is_error {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };

        if let Some(tool) = find_tool_mut(&mut self.streaming_parts, id, name) {
            tool.finish(status, result, duration_ms);
        } else {
            if !self.is_streaming {
                self.begin_stream();
            }
            let mut tool = ToolCall::running(id, name, String::new());
            tool.finish(status, result, duration_ms);
            self.streaming_parts.push(TurnPart::Tool(tool));
        }
        self.dirty = true;
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        self.dirty = true;
    }

    pub const fn update_usage(
        &mut self,
        input_tokens: u64,
        output_tokens: u64,
        cost_usd: Option<f64>,
    ) {
        self.input_tokens = input_tokens;
        self.output_tokens = output_tokens;
        if let Some(cost_usd) = cost_usd {
            self.cost_usd = cost_usd;
        }
        self.dirty = true;
    }

    pub const fn update_context(&mut self, context_pct: f64) {
        self.context_pct = context_pct.clamp(0.0, 1.0);
        self.dirty = true;
    }

    pub fn commit_assistant(&mut self) {
        if self.streaming_parts.is_empty() {
            self.is_streaming = false;
            self.stream_started_at = None;
            self.status = "Ready".to_string();
            self.dirty = true;
            return;
        }

        self.turns.push(Turn {
            role: TurnRole::Assistant,
            parts: std::mem::take(&mut self.streaming_parts),
        });
        self.turn_count = self.turn_count.saturating_add(1);
        self.is_streaming = false;
        self.stream_started_at = None;
        self.status = "Ready".to_string();
        self.mark_transcript_changed();
        self.dirty = true;
    }

    pub fn fail_stream(&mut self, message: impl Into<String>) {
        self.commit_assistant();
        self.push_system(format!("Error: {}", message.into()));
        self.status = "Error".to_string();
        self.is_streaming = false;
        self.dirty = true;
    }

    pub fn cancel_stream(&mut self) {
        if self.is_streaming {
            self.commit_assistant();
            self.push_system("Operation aborted");
            self.status = "Operation aborted".to_string();
        } else {
            self.status = "Ready".to_string();
        }
        self.is_streaming = false;
        self.stream_started_at = None;
        self.dirty = true;
    }

    pub fn replace_history(&mut self, messages: &[Message]) {
        self.turns = turns_from_messages(messages);
        self.mark_transcript_changed();
        self.streaming_parts.clear();
        self.is_streaming = false;
        self.stream_started_at = None;
        self.turn_count = bounded_count(
            self.turns
                .iter()
                .filter(|turn| turn.role == TurnRole::Assistant)
                .count(),
        );
        self.tool_count = bounded_count(self.turns.iter().map(Turn::tool_count).sum());
        self.status = "Ready".to_string();
        self.scroll_to_bottom();
        self.dirty = true;
    }

    pub fn input_is_empty(&self) -> bool {
        self.prompt.is_empty()
    }

    pub const fn is_browsing_input_history(&self) -> bool {
        self.prompt.is_browsing_history()
    }

    pub fn stream_elapsed_secs(&self) -> Option<u64> {
        self.stream_elapsed()
            .map(|elapsed| elapsed.as_secs().max(1))
    }

    pub const fn transcript_generation(&self) -> u64 {
        self.transcript_generation
    }

    pub fn stream_elapsed(&self) -> Option<Duration> {
        if !self.is_streaming {
            return None;
        }

        self.stream_started_at
            .map(|started_at| started_at.elapsed())
    }

    pub fn can_browse_input_history(&self) -> bool {
        self.prompt.can_browse_history()
    }

    pub fn handle_prompt_key(&mut self, key_event: KeyEvent) {
        self.prompt.handle_key(key_event);
        self.dirty = true;
    }

    pub fn insert_prompt_newline(&mut self) {
        self.prompt.insert_newline();
        self.dirty = true;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.prompt.insert_str(text);
        self.dirty = true;
    }

    pub fn clear_input(&mut self) {
        self.prompt.clear();
        self.dirty = true;
    }

    pub fn submit_input(&mut self) -> Option<String> {
        let submitted = self.prompt.submit();
        self.dirty = true;
        submitted
    }

    pub fn history_previous(&mut self) {
        self.prompt.history_previous();
        self.dirty = true;
    }

    pub fn history_next(&mut self) {
        self.prompt.history_next();
        self.dirty = true;
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.transcript_scroll.scroll_up(rows);
        self.dirty = true;
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.transcript_scroll.scroll_down(rows);
        self.dirty = true;
    }

    pub const fn scroll_to_top(&mut self) {
        self.transcript_scroll.scroll_to_top();
        self.dirty = true;
    }

    pub const fn scroll_to_bottom(&mut self) {
        self.transcript_scroll.scroll_to_bottom();
        self.dirty = true;
    }

    pub fn update_transcript_scroll_dimensions(
        &mut self,
        content_height: usize,
        viewport_height: u16,
    ) {
        self.transcript_scroll
            .update_dimensions(content_height, viewport_height);
    }

    pub const fn transcript_scroll_offset(&self) -> u16 {
        self.transcript_scroll.offset()
    }

    pub fn transcript_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> u16 {
        self.transcript_scroll
            .offset_for_dimensions(content_height, viewport_height)
    }

    pub const fn is_sticky_bottom(&self) -> bool {
        self.transcript_scroll.is_sticky_bottom()
    }

    pub const fn toggle_cursor(&mut self) {
        self.cursor_visible = !self.cursor_visible;
        self.dirty = true;
    }

    pub const fn mark_clean(&mut self) {
        self.dirty = false;
    }

    pub const fn request_redraw(&mut self) {
        self.dirty = true;
    }

    pub const fn quit(&mut self) {
        self.should_quit = true;
        self.dirty = true;
    }

    pub fn open_latest_tool_output(&mut self) {
        let overlay = latest_truncated_transcript_tool(&self.turns, &self.streaming_parts)
            .and_then(overlay_for_tool);
        if let Some(overlay) = overlay {
            self.overlay = Overlay::ToolOutput(Box::new(overlay));
            self.dirty = true;
        }
    }

    const fn mark_transcript_changed(&mut self) {
        self.transcript_generation = self.transcript_generation.saturating_add(1);
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

fn overlay_for_tool(tool: &ToolCall) -> Option<ToolOutputOverlay> {
    Some(ToolOutputOverlay::new(
        format!("{} output", tool.name),
        tool.output_full()?.to_string(),
    ))
}

fn bounded_count(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Overlay;
    use cersei::prelude::ContentBlock;

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_) | TurnPart::Thinking(_) => {
                panic!("expected tool part");
            }
        }
    }

    #[test]
    fn push_user_marks_state_dirty() {
        let mut state = AppState::new();
        state.dirty = false;

        state.push_user("hello");

        assert!(state.dirty);
        assert_eq!(state.turns.len(), 1);
        assert_eq!(state.turns[0].role, TurnRole::User);
        assert_eq!(state.turns[0].text_content(), "hello");
    }

    #[test]
    fn agent_text_delta_starts_streaming() {
        let mut state = AppState::new();

        state.apply_agent_event(AgentEvent::TextDelta("hello".to_string()));

        assert!(state.is_streaming);
        assert_eq!(
            state.streaming_parts,
            vec![TurnPart::Text("hello".to_string())]
        );
        assert_eq!(state.status, "Streaming");
    }

    #[test]
    fn streaming_text_commits_to_assistant_turn() {
        let mut state = AppState::new();

        state.push_text_delta("hello");
        state.push_thinking_delta("thinking");
        state.commit_assistant();

        assert!(!state.is_streaming);
        assert_eq!(state.turns.len(), 1);
        assert_eq!(state.turns[0].role, TurnRole::Assistant);
        assert_eq!(
            state.turns[0].parts,
            vec![
                TurnPart::Text("hello".to_string()),
                TurnPart::Thinking("thinking".to_string())
            ]
        );
        assert!(state.streaming_parts.is_empty());
    }

    #[test]
    fn tool_finish_matches_by_id() {
        let mut state = AppState::new();

        state.start_tool("tool-1", "Read", "src/main.rs");
        state.finish_tool(
            "tool-1",
            "OtherName",
            "done",
            false,
            Some(Duration::from_millis(12)),
        );

        assert_eq!(state.streaming_parts.len(), 1);
        let tool = tool_part(&state.streaming_parts[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output_full(), Some("done"));
    }

    #[test]
    fn streaming_parts_preserve_text_tool_text_order() {
        let mut state = AppState::new();

        state.push_text_delta("before");
        state.start_tool("tool-1", "Bash", "echo ok");
        state.finish_tool("tool-1", "Bash", "ok", false, None);
        state.push_text_delta("after");
        state.commit_assistant();

        assert_eq!(state.turns.len(), 1);
        assert!(matches!(state.turns[0].parts[0], TurnPart::Text(_)));
        assert!(matches!(state.turns[0].parts[1], TurnPart::Tool(_)));
        assert!(matches!(state.turns[0].parts[2], TurnPart::Text(_)));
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
        state.dirty = false;

        state.toggle_cursor();

        assert!(!state.cursor_visible);
        assert!(state.dirty);
    }

    #[test]
    fn request_redraw_marks_state_dirty() {
        let mut state = AppState::new();
        state.mark_clean();

        state.request_redraw();

        assert!(state.dirty);
    }

    #[test]
    fn committed_turns_increment_transcript_generation() {
        let mut state = AppState::new();
        let initial_generation = state.transcript_generation();

        state.push_user("hello");
        let user_generation = state.transcript_generation();
        state.push_text_delta("hi");
        state.commit_assistant();
        let assistant_generation = state.transcript_generation();

        assert!(user_generation > initial_generation);
        assert!(assistant_generation > user_generation);
    }

    #[test]
    fn replace_history_maps_sdk_messages_to_turns() {
        let mut state = AppState::new();
        let generation = state.transcript_generation();

        state.replace_history(&[
            Message::user("hello"),
            Message::assistant("hi"),
            Message::system("note"),
        ]);

        assert_eq!(state.turns.len(), 3);
        assert_eq!(state.turns[0].role, TurnRole::User);
        assert_eq!(state.turns[1].role, TurnRole::Assistant);
        assert_eq!(state.turn_count, 1);
        assert!(state.is_sticky_bottom());
        assert!(state.transcript_generation() > generation);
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
                },
                ContentBlock::Text {
                    text: "after".to_string(),
                },
            ]),
            Message::tool_result("tool-1", "Bash", "ok", false),
        ]);

        assert_eq!(state.turns.len(), 1);
        assert_eq!(state.turns[0].parts.len(), 3);
        assert!(matches!(state.turns[0].parts[0], TurnPart::Text(_)));
        let tool = tool_part(&state.turns[0].parts[1]);
        assert_eq!(tool.input_summary, "echo ok");
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("ok"));
        assert!(matches!(state.turns[0].parts[2], TurnPart::Text(_)));
    }

    #[test]
    fn ctrl_t_overlay_uses_latest_truncated_tool_output() {
        let mut state = AppState::new();

        state.start_tool("tool-1", "Bash", "printf");
        state.finish_tool(
            "tool-1",
            "Bash",
            &"x".repeat(TOOL_OUTPUT_PREVIEW_CHARS + 1),
            false,
            None,
        );
        state.open_latest_tool_output();

        let Overlay::ToolOutput(output) = &state.overlay else {
            panic!("expected tool output overlay");
        };
        assert_eq!(output.title, "Bash output");
        assert_eq!(output.content.len(), TOOL_OUTPUT_PREVIEW_CHARS + 1);
    }
}
