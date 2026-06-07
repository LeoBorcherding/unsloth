use std::time::Duration;

use cersei::events::AgentEvent;

const TOOL_OUTPUT_PREVIEW_CHARS: usize = 200;
const TOOL_INPUT_PREVIEW_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub role: TurnRole,
    pub content: String,
    pub tools: Vec<ToolCall>,
    pub thinking: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input_summary: String,
    pub status: ToolStatus,
    pub output_preview: Option<String>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Error,
}

#[derive(Debug, Clone)]
pub struct AppState {
    pub turns: Vec<Turn>,
    pub streaming_text: String,
    pub streaming_thinking: String,
    pub active_tools: Vec<ToolCall>,
    pub input: String,
    pub cursor_pos: usize,
    pub input_history: Vec<String>,
    pub history_index: Option<usize>,
    pub is_streaming: bool,
    pub status: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub context_pct: f64,
    pub turn_count: u32,
    pub tool_count: u32,
    pub scroll_offset: u16,
    pub(crate) scroll_from_bottom: Option<u16>,
    pub sticky_bottom: bool,
    pub should_quit: bool,
    pub dirty: bool,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            turns: Vec::new(),
            streaming_text: String::new(),
            streaming_thinking: String::new(),
            active_tools: Vec::new(),
            input: String::new(),
            cursor_pos: 0,
            input_history: Vec::new(),
            history_index: None,
            is_streaming: false,
            status: "Ready".to_string(),
            input_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            context_pct: 0.0,
            turn_count: 0,
            tool_count: 0,
            scroll_offset: 0,
            scroll_from_bottom: None,
            sticky_bottom: true,
            should_quit: false,
            dirty: true,
        }
    }

    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TextDelta(text) => self.push_text_delta(&text),
            AgentEvent::ThinkingDelta(text) => self.push_thinking_delta(&text),
            AgentEvent::ToolStart { name, id, input } => {
                let input_summary = input
                    .get("command")
                    .or_else(|| input.get("file_path"))
                    .or_else(|| input.get("pattern"))
                    .and_then(|value| value.as_str())
                    .map(|value| truncate_chars(value, TOOL_INPUT_PREVIEW_CHARS))
                    .unwrap_or_else(|| {
                        truncate_chars(&input.to_string(), TOOL_INPUT_PREVIEW_CHARS)
                    });
                self.start_tool(id, name, input_summary);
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
            content: content.into(),
            tools: Vec::new(),
            thinking: None,
        });
        self.dirty = true;
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.turns.push(Turn {
            role: TurnRole::System,
            content: content.into(),
            tools: Vec::new(),
            thinking: None,
        });
        self.dirty = true;
    }

    pub fn begin_stream(&mut self) {
        self.is_streaming = true;
        self.status = "Streaming".to_string();
        self.scroll_to_bottom();
        self.dirty = true;
    }

    pub fn push_text_delta(&mut self, text: &str) {
        if !self.is_streaming {
            self.begin_stream();
        }
        self.streaming_text.push_str(text);
        self.dirty = true;
    }

    pub fn push_thinking_delta(&mut self, text: &str) {
        if !self.is_streaming {
            self.begin_stream();
        }
        self.streaming_thinking.push_str(text);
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
        self.active_tools.push(ToolCall {
            id: id.into(),
            name: name.into(),
            input_summary: input_summary.into(),
            status: ToolStatus::Running,
            output_preview: None,
            duration_ms: None,
        });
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
        let preview = truncate_chars(result, TOOL_OUTPUT_PREVIEW_CHARS);
        let status = if is_error {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };

        if let Some(tool) = self
            .active_tools
            .iter_mut()
            .rev()
            .find(|tool| tool.id == id || (tool.id.is_empty() && tool.name == name))
        {
            tool.status = status;
            tool.output_preview = Some(preview);
            tool.duration_ms = duration_ms;
        } else {
            self.active_tools.push(ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                input_summary: String::new(),
                status,
                output_preview: Some(preview),
                duration_ms,
            });
        }
        self.dirty = true;
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        self.dirty = true;
    }

    pub fn update_usage(&mut self, input_tokens: u64, output_tokens: u64, cost_usd: Option<f64>) {
        self.input_tokens = input_tokens;
        self.output_tokens = output_tokens;
        if let Some(cost_usd) = cost_usd {
            self.cost_usd = cost_usd;
        }
        self.dirty = true;
    }

    pub fn update_context(&mut self, context_pct: f64) {
        self.context_pct = context_pct.clamp(0.0, 1.0);
        self.dirty = true;
    }

    pub fn commit_assistant(&mut self) {
        if self.streaming_text.is_empty()
            && self.streaming_thinking.is_empty()
            && self.active_tools.is_empty()
        {
            self.is_streaming = false;
            self.status = "Ready".to_string();
            self.dirty = true;
            return;
        }

        self.turns.push(Turn {
            role: TurnRole::Assistant,
            content: std::mem::take(&mut self.streaming_text),
            tools: std::mem::take(&mut self.active_tools),
            thinking: take_non_empty(&mut self.streaming_thinking),
        });
        self.turn_count = self.turn_count.saturating_add(1);
        self.is_streaming = false;
        self.status = "Ready".to_string();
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
            self.status = "Cancelled".to_string();
        } else {
            self.status = "Ready".to_string();
        }
        self.is_streaming = false;
        self.dirty = true;
    }

    pub fn insert_char(&mut self, ch: char) {
        self.input.insert(self.cursor_pos, ch);
        self.cursor_pos += ch.len_utf8();
        self.dirty = true;
    }

    pub fn insert_str(&mut self, text: &str) {
        self.input.insert_str(self.cursor_pos, text);
        self.cursor_pos += text.len();
        self.dirty = true;
    }

    pub fn backspace(&mut self) {
        if self.cursor_pos == 0 {
            return;
        }
        let previous = previous_boundary(&self.input, self.cursor_pos);
        self.input.drain(previous..self.cursor_pos);
        self.cursor_pos = previous;
        self.dirty = true;
    }

    pub fn delete(&mut self) {
        if self.cursor_pos >= self.input.len() {
            return;
        }
        let next = next_boundary(&self.input, self.cursor_pos);
        self.input.drain(self.cursor_pos..next);
        self.dirty = true;
    }

    pub fn move_left(&mut self) {
        self.cursor_pos = previous_boundary(&self.input, self.cursor_pos);
        self.dirty = true;
    }

    pub fn move_right(&mut self) {
        self.cursor_pos = next_boundary(&self.input, self.cursor_pos);
        self.dirty = true;
    }

    pub fn clear_input(&mut self) {
        self.input.clear();
        self.cursor_pos = 0;
        self.history_index = None;
        self.dirty = true;
    }

    pub fn submit_input(&mut self) -> Option<String> {
        let submitted = self.input.trim().to_string();
        self.clear_input();
        if submitted.is_empty() {
            return None;
        }
        self.input_history.push(submitted.clone());
        Some(submitted)
    }

    pub fn history_previous(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let index = self
            .history_index
            .map(|index| index.saturating_sub(1))
            .unwrap_or(self.input_history.len() - 1);
        self.history_index = Some(index);
        self.input = self.input_history[index].clone();
        self.cursor_pos = self.input.len();
        self.dirty = true;
    }

    pub fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };
        if index + 1 < self.input_history.len() {
            let next = index + 1;
            self.history_index = Some(next);
            self.input = self.input_history[next].clone();
            self.cursor_pos = self.input.len();
        } else {
            self.history_index = None;
            self.input.clear();
            self.cursor_pos = 0;
        }
        self.dirty = true;
    }

    pub fn scroll_up(&mut self, rows: u16) {
        if self.sticky_bottom {
            self.sticky_bottom = false;
            self.scroll_from_bottom = Some(rows);
        } else if let Some(offset) = self.scroll_from_bottom.as_mut() {
            *offset = offset.saturating_add(rows);
        } else {
            self.scroll_offset = self.scroll_offset.saturating_sub(rows);
        }
        self.dirty = true;
    }

    pub fn scroll_down(&mut self, rows: u16) {
        if self.sticky_bottom {
            self.dirty = true;
            return;
        }

        if let Some(offset) = self.scroll_from_bottom.as_mut() {
            *offset = offset.saturating_sub(rows);
            if *offset == 0 {
                self.scroll_to_bottom();
            } else {
                self.dirty = true;
            }
            return;
        }

        self.sticky_bottom = false;
        self.scroll_offset = self.scroll_offset.saturating_add(rows);
        self.dirty = true;
    }

    pub fn scroll_to_top(&mut self) {
        self.sticky_bottom = false;
        self.scroll_from_bottom = None;
        self.scroll_offset = 0;
        self.dirty = true;
    }

    pub fn scroll_to_bottom(&mut self) {
        self.sticky_bottom = true;
        self.scroll_offset = 0;
        self.scroll_from_bottom = None;
        self.dirty = true;
    }

    pub fn quit(&mut self) {
        self.should_quit = true;
        self.dirty = true;
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

fn take_non_empty(value: &mut String) -> Option<String> {
    if value.is_empty() {
        None
    } else {
        Some(std::mem::take(value))
    }
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn previous_boundary(value: &str, cursor: usize) -> usize {
    if cursor == 0 {
        return 0;
    }
    value[..cursor]
        .char_indices()
        .last()
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn next_boundary(value: &str, cursor: usize) -> usize {
    if cursor >= value.len() {
        return value.len();
    }
    value[cursor..]
        .char_indices()
        .nth(1)
        .map(|(offset, _)| cursor + offset)
        .unwrap_or(value.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_user_marks_state_dirty() {
        let mut state = AppState::new();
        state.dirty = false;

        state.push_user("hello");

        assert!(state.dirty);
        assert_eq!(state.turns.len(), 1);
        assert_eq!(state.turns[0].role, TurnRole::User);
        assert_eq!(state.turns[0].content, "hello");
    }

    #[test]
    fn agent_text_delta_starts_streaming() {
        let mut state = AppState::new();

        state.apply_agent_event(AgentEvent::TextDelta("hello".to_string()));

        assert!(state.is_streaming);
        assert_eq!(state.streaming_text, "hello");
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
        assert_eq!(state.turns[0].content, "hello");
        assert_eq!(state.turns[0].thinking.as_deref(), Some("thinking"));
        assert!(state.streaming_text.is_empty());
        assert!(state.streaming_thinking.is_empty());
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

        assert_eq!(state.active_tools.len(), 1);
        assert_eq!(state.active_tools[0].status, ToolStatus::Done);
        assert_eq!(state.active_tools[0].duration_ms, Some(12));
        assert_eq!(
            state.active_tools[0].output_preview.as_deref(),
            Some("done")
        );
    }

    #[test]
    fn input_editing_respects_utf8_boundaries() {
        let mut state = AppState::new();

        state.insert_char('a');
        state.insert_char('é');
        state.move_left();
        state.backspace();

        assert_eq!(state.input, "é");
        assert_eq!(state.cursor_pos, 0);
    }

    #[test]
    fn submit_input_trims_and_records_history() {
        let mut state = AppState::new();
        state.insert_str("  hello agent  ");

        let submitted = state.submit_input();

        assert_eq!(submitted.as_deref(), Some("hello agent"));
        assert!(state.input.is_empty());
        assert_eq!(state.input_history, vec!["hello agent"]);
    }

    #[test]
    fn scroll_up_from_bottom_records_bottom_relative_distance() {
        let mut state = AppState::new();

        state.scroll_up(1);
        state.scroll_up(2);

        assert!(!state.sticky_bottom);
        assert_eq!(state.scroll_offset, 0);
        assert_eq!(state.scroll_from_bottom, Some(3));
    }

    #[test]
    fn scroll_down_returns_to_sticky_bottom() {
        let mut state = AppState::new();
        state.scroll_up(3);

        state.scroll_down(3);

        assert!(state.sticky_bottom);
        assert_eq!(state.scroll_offset, 0);
        assert_eq!(state.scroll_from_bottom, None);
    }

    #[test]
    fn scroll_to_top_uses_top_offset_mode() {
        let mut state = AppState::new();
        state.scroll_up(3);

        state.scroll_to_top();

        assert!(!state.sticky_bottom);
        assert_eq!(state.scroll_offset, 0);
        assert_eq!(state.scroll_from_bottom, None);
    }

    #[test]
    fn scroll_up_from_top_stays_at_top() {
        let mut state = AppState::new();
        state.scroll_to_top();

        state.scroll_up(1);

        assert!(!state.sticky_bottom);
        assert_eq!(state.scroll_offset, 0);
        assert_eq!(state.scroll_from_bottom, None);
    }
}
