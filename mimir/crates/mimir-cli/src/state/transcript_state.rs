use std::time::Duration;

use cersei::events::{ContextCompactionResult, ToolResultCompaction};
use cersei::prelude::Message;
use cersei::tools::ToolPresentation;
use serde_json::Value;

use super::{
    BashTranscript, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{
        find_tool_by_id_mut, find_tool_mut, push_text_part, push_thinking_part, turns_from_messages,
    },
    scroll::TranscriptScroll,
};

#[derive(Debug, Clone)]
pub struct TranscriptState {
    pub turns: Vec<Turn>,
    progressing: ProgressingTranscript,
    pub(crate) transcript_scroll: TranscriptScroll,
    latest_transcript_scroll: TranscriptScroll,
    full_transcript_scroll: TranscriptScroll,
    transcript_expansion: TranscriptExpansion,
    transcript_generation: u64,
    progressing_generation: u64,
}

#[derive(Debug, Clone, Default)]
struct ProgressingTranscript {
    parts: Vec<TurnPart>,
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

    pub const fn progressing_generation(&self) -> u64 {
        self.progressing_generation
    }

    pub const fn transcript_expansion(&self) -> TranscriptExpansion {
        self.transcript_expansion
    }

    pub const fn transcript_expansion_is_open(&self) -> bool {
        !matches!(self.transcript_expansion, TranscriptExpansion::None)
    }

    pub fn has_progressing_parts(&self) -> bool {
        !self.progressing.is_empty()
    }

    pub fn progressing_parts(&self) -> &[TurnPart] {
        self.progressing.parts()
    }

    pub fn assistant_turn_count(&self) -> usize {
        self.turns
            .iter()
            .filter(|turn| turn.role == TurnRole::Assistant)
            .count()
    }

    pub fn tool_count(&self) -> usize {
        self.turns.iter().map(Turn::tool_count).sum()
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

    pub(crate) fn scroll_up(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_up(rows);
    }

    pub(crate) fn scroll_down(&mut self, rows: u16) {
        self.active_scroll_mut().scroll_down(rows);
    }

    pub(crate) fn scroll_to_top(&mut self) {
        self.active_scroll_mut().scroll_to_top();
    }

    pub(crate) fn scroll_to_bottom(&mut self) {
        self.active_scroll_mut().scroll_to_bottom();
    }

    pub(crate) fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.active_scroll_mut()
            .update_dimensions(content_height, viewport_height);
    }

    pub(crate) fn push_user(&mut self, content: impl Into<String>) {
        self.push_turn(TurnRole::User, vec![TurnPart::Text(content.into())]);
    }

    pub(crate) fn push_system(&mut self, content: impl Into<String>) {
        self.push_turn(TurnRole::System, vec![TurnPart::Text(content.into())]);
    }

    pub(crate) fn push_bash(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.push_turn(
            TurnRole::User,
            vec![TurnPart::Bash(BashTranscript {
                command: command.into(),
                output: output.into(),
                is_error,
                duration_ms,
            })],
        );
    }

    pub(crate) fn push_text_delta(&mut self, text: &str) {
        self.progressing.push_text_delta(text);
        self.mark_progressing_changed();
    }

    pub(crate) fn push_thinking_delta(&mut self, text: &str) {
        self.progressing.push_thinking_delta(text);
        self.mark_progressing_changed();
    }

    pub(crate) fn start_tool(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) {
        self.progressing
            .start_tool(id, name, arguments, presentation);
        self.mark_progressing_changed();
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "state transition mirrors SessionEvent::ToolFinished fields"
    )]
    pub(crate) fn finish_tool(
        &mut self,
        id: &str,
        name: &str,
        result: &str,
        is_error: bool,
        details: &Value,
        presentation: ToolPresentation,
        duration: Option<Duration>,
    ) {
        self.progressing
            .finish_tool(id, name, result, is_error, details, presentation, duration);
        self.mark_progressing_changed();
    }

    pub(crate) fn apply_tool_result_compaction(
        &mut self,
        compaction: ToolResultCompaction,
    ) -> bool {
        let Some(tool_call_id) = compaction
            .tool_call_id
            .clone()
            .filter(|tool_call_id| !tool_call_id.is_empty())
        else {
            return false;
        };

        if self
            .progressing
            .apply_tool_result_compaction(&tool_call_id, compaction.clone())
        {
            self.mark_progressing_changed();
            return true;
        }

        for turn in self.turns.iter_mut().rev() {
            if let Some(tool) = find_tool_by_id_mut(&mut turn.parts, &tool_call_id) {
                tool.add_model_compaction(compaction);
                self.mark_transcript_changed();
                return true;
            }
        }

        false
    }

    pub(crate) fn push_context_compaction(&mut self, result: ContextCompactionResult) {
        self.push_turn(TurnRole::System, vec![TurnPart::Compaction(result)]);
    }

    pub(crate) fn commit_assistant(&mut self) -> bool {
        if self.progressing.is_empty() {
            return false;
        }

        self.turns.push(Turn {
            role: TurnRole::Assistant,
            parts: self.progressing.take_parts(),
        });
        self.mark_transcript_changed();
        self.mark_progressing_changed();
        true
    }

    pub(crate) fn replace_history(&mut self, messages: &[Message]) {
        self.turns = turns_from_messages(messages);
        self.progressing.clear();
        self.mark_transcript_changed();
        self.mark_progressing_changed();
        self.close_expansion();
        self.reset_scrolls_to_bottom();
    }

    pub(crate) const fn mark_transcript_changed(&mut self) {
        self.transcript_generation = self.transcript_generation.saturating_add(1);
    }

    pub(crate) const fn mark_progressing_changed(&mut self) {
        self.progressing_generation = self.progressing_generation.saturating_add(1);
    }

    pub(crate) fn reset_scrolls_to_bottom(&mut self) {
        self.transcript_scroll.scroll_to_bottom();
        self.latest_transcript_scroll.scroll_to_bottom();
        self.full_transcript_scroll.scroll_to_bottom();
    }

    pub(crate) const fn close_expansion(&mut self) {
        self.transcript_expansion = TranscriptExpansion::None;
    }

    pub(crate) fn open_latest_assistant(&mut self) {
        self.transcript_expansion = TranscriptExpansion::LatestAssistant;
        self.latest_transcript_scroll.scroll_to_bottom();
    }

    pub(crate) fn show_full_session(&mut self) -> bool {
        if !self.transcript_expansion_is_open() {
            return false;
        }

        self.transcript_expansion = TranscriptExpansion::FullSession;
        self.full_transcript_scroll.scroll_to_bottom();
        true
    }

    pub(crate) fn close_expansion_if_open(&mut self) -> bool {
        if !self.transcript_expansion_is_open() {
            return false;
        }

        self.transcript_expansion = TranscriptExpansion::None;
        true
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

    fn push_turn(&mut self, role: TurnRole, parts: Vec<TurnPart>) {
        self.turns.push(Turn { role, parts });
        self.mark_transcript_changed();
    }
}

impl Default for TranscriptState {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            progressing: ProgressingTranscript::new(),
            transcript_scroll: TranscriptScroll::new(),
            latest_transcript_scroll: TranscriptScroll::new(),
            full_transcript_scroll: TranscriptScroll::new(),
            transcript_expansion: TranscriptExpansion::None,
            transcript_generation: 0,
            progressing_generation: 0,
        }
    }
}

impl ProgressingTranscript {
    const fn new() -> Self {
        Self { parts: Vec::new() }
    }

    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn parts(&self) -> &[TurnPart] {
        &self.parts
    }

    fn push_text_delta(&mut self, text: &str) {
        push_text_part(&mut self.parts, text);
    }

    fn push_thinking_delta(&mut self, text: &str) {
        push_thinking_part(&mut self.parts, text);
    }

    fn start_tool(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) {
        self.parts.push(TurnPart::Tool(ToolCall::running(
            id,
            name,
            arguments,
            presentation,
        )));
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "state transition mirrors SessionEvent::ToolFinished fields"
    )]
    fn finish_tool(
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

        if let Some(tool) = find_tool_mut(&mut self.parts, id, name) {
            tool.finish(status, result, details, presentation, duration_ms);
        } else {
            let mut tool = ToolCall::running(id, name, &Value::Null, presentation.clone());
            tool.finish(status, result, details, presentation, duration_ms);
            self.parts.push(TurnPart::Tool(tool));
        }
    }

    fn apply_tool_result_compaction(
        &mut self,
        tool_call_id: &str,
        compaction: ToolResultCompaction,
    ) -> bool {
        let Some(tool) = find_tool_by_id_mut(&mut self.parts, tool_call_id) else {
            return false;
        };
        tool.add_model_compaction(compaction);
        true
    }

    fn take_parts(&mut self) -> Vec<TurnPart> {
        std::mem::take(&mut self.parts)
    }

    fn clear(&mut self) {
        self.parts.clear();
    }
}

#[cfg(test)]
mod tests {
    use cersei::events::{ToolResultCompaction, ToolResultCompactionStage};
    use cersei::tools::ToolPresentation;

    use super::*;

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
    fn commit_assistant_moves_progressing_parts_to_ready_turn() {
        let mut transcript = TranscriptState::default();

        transcript.push_text_delta("before");
        transcript.start_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            ToolPresentation::default(),
        );
        transcript.finish_tool(
            "tool-1",
            "Bash",
            "ok",
            false,
            &Value::Null,
            ToolPresentation::default(),
            None,
        );
        transcript.push_text_delta("after");

        assert!(transcript.commit_assistant());

        assert!(transcript.progressing_parts().is_empty());
        assert_eq!(transcript.assistant_turn_count(), 1);
        assert_eq!(transcript.tool_count(), 1);
        assert_eq!(transcript.turns[0].role, TurnRole::Assistant);
        assert!(matches!(transcript.turns[0].parts[0], TurnPart::Text(_)));
        assert_eq!(
            tool_part(&transcript.turns[0].parts[1]).status,
            ToolStatus::Done
        );
        assert!(matches!(transcript.turns[0].parts[2], TurnPart::Text(_)));
    }

    #[test]
    fn tool_compaction_updates_progressing_then_ready_tool_by_id() {
        let mut transcript = TranscriptState::default();
        transcript.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        let compaction = ToolResultCompaction::new(
            ToolResultCompactionStage::Budget,
            "Read",
            100,
            20,
            "truncate",
            "source",
        )
        .with_tool_call_id("tool-1");

        assert!(transcript.apply_tool_result_compaction(compaction.clone()));
        assert_eq!(
            tool_part(&transcript.progressing_parts()[0])
                .model_compactions
                .len(),
            1
        );

        assert!(transcript.commit_assistant());
        assert!(transcript.apply_tool_result_compaction(compaction));
        assert_eq!(
            tool_part(&transcript.turns[0].parts[0])
                .model_compactions
                .len(),
            2
        );
    }
}
