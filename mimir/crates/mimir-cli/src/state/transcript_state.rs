use std::collections::HashSet;
use std::time::Duration;

use cersei::events::{ContextCompactionResult, ToolResultCompaction};
use cersei::prelude::Message;
use cersei::tools::{ToolDisplayKind, ToolPresentation};
use serde_json::Value;

use super::{
    ActiveRequest, BashTranscript, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{
        find_tool_by_id_mut, find_tool_mut, push_text_part, push_thinking_part, turns_from_messages,
    },
    scroll::TranscriptScroll,
};

#[derive(Debug, Clone)]
pub struct TranscriptState {
    pub turns: Vec<Turn>,
    progressing: ProgressingTranscript,
    active_requests: ActiveRequests,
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
    ids: ToolIdTracker,
}

#[derive(Debug, Clone, Default)]
struct ActiveRequests {
    requests: Vec<ActiveRequest>,
    ids: ToolIdTracker,
}

#[derive(Debug, Clone, Default)]
struct ToolIdTracker {
    known_tool_ids: HashSet<String>,
    completed_tool_ids: HashSet<String>,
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

    pub fn has_live_parts(&self) -> bool {
        self.has_progressing_parts() || !self.active_requests.is_empty()
    }

    pub fn progressing_parts(&self) -> &[TurnPart] {
        self.progressing.parts()
    }

    pub fn active_requests(&self) -> &[ActiveRequest] {
        self.active_requests.requests()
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
        let cleared_requests = self.active_requests.clear();
        self.push_turn(TurnRole::User, vec![TurnPart::Text(content.into())]);
        if cleared_requests {
            self.mark_progressing_changed();
        }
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
    ) -> bool {
        let changed = if presentation.display_kind == ToolDisplayKind::UserRequest {
            self.active_requests
                .start_tool(id, name, arguments, presentation)
        } else {
            self.progressing
                .start_tool(id, name, arguments, presentation)
        };
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "state transition mirrors ToolEvent::Finished fields"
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
    ) -> bool {
        if presentation.display_kind == ToolDisplayKind::UserRequest
            || self.active_requests.has_seen_tool_id(id)
        {
            let changed = self.active_requests.finish_tool(id);
            if changed {
                self.mark_progressing_changed();
            }
            return changed;
        }

        let changed = self.progressing.finish_tool(
            id,
            name,
            result,
            is_error,
            details,
            presentation,
            duration,
        );
        if changed {
            self.mark_progressing_changed();
        }
        changed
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
        self.active_requests.clear();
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
            progressing: ProgressingTranscript::default(),
            active_requests: ActiveRequests::default(),
            transcript_scroll: TranscriptScroll::new(),
            latest_transcript_scroll: TranscriptScroll::new(),
            full_transcript_scroll: TranscriptScroll::new(),
            transcript_expansion: TranscriptExpansion::None,
            transcript_generation: 0,
            progressing_generation: 0,
        }
    }
}

impl ActiveRequests {
    fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    fn requests(&self) -> &[ActiveRequest] {
        &self.requests
    }

    fn start_tool(
        &mut self,
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> bool {
        let id = id.into();
        if self.ids.has_seen(&id) {
            return false;
        }

        self.ids.track(&id);
        self.requests.push(ActiveRequest::from_tool_start(
            id,
            name,
            arguments,
            presentation,
        ));
        true
    }

    fn finish_tool(&mut self, id: &str) -> bool {
        if !self.ids.has_seen(id) || self.ids.is_completed(id) {
            return false;
        }

        self.ids.complete(id);
        true
    }

    fn clear(&mut self) -> bool {
        if self.requests.is_empty() && self.ids.is_empty() {
            return false;
        }

        self.requests.clear();
        self.ids.clear();
        true
    }

    fn has_seen_tool_id(&self, id: &str) -> bool {
        self.ids.has_seen(id)
    }
}

impl ProgressingTranscript {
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
    ) -> bool {
        let id = id.into();
        if self.ids.has_seen(&id) {
            return false;
        }
        self.ids.track(&id);
        self.parts.push(TurnPart::Tool(ToolCall::running(
            id,
            name,
            arguments,
            presentation,
        )));
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "state transition mirrors ToolEvent::Finished fields"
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
    ) -> bool {
        if self.ids.is_completed(id) {
            return false;
        }
        let duration_ms =
            duration.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX));
        let status = if is_error {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };

        if let Some(tool) = find_tool_mut(&mut self.parts, id, name) {
            tool.finish(status, result, details, presentation, duration_ms);
            self.ids.complete(id);
            true
        } else {
            self.ids.track(id);
            let mut tool = ToolCall::running(id, name, &Value::Null, presentation.clone());
            tool.finish(status, result, details, presentation, duration_ms);
            self.parts.push(TurnPart::Tool(tool));
            self.ids.complete(id);
            true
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
        self.ids.clear();
        std::mem::take(&mut self.parts)
    }

    fn clear(&mut self) {
        self.parts.clear();
        self.ids.clear();
    }
}

impl ToolIdTracker {
    fn is_empty(&self) -> bool {
        self.known_tool_ids.is_empty() && self.completed_tool_ids.is_empty()
    }

    fn has_seen(&self, id: &str) -> bool {
        !id.is_empty() && self.known_tool_ids.contains(id)
    }

    fn is_completed(&self, id: &str) -> bool {
        !id.is_empty() && self.completed_tool_ids.contains(id)
    }

    fn track(&mut self, id: &str) {
        if !id.is_empty() {
            self.known_tool_ids.insert(id.to_string());
        }
    }

    fn complete(&mut self, id: &str) {
        if !id.is_empty() {
            self.completed_tool_ids.insert(id.to_string());
        }
    }

    fn clear(&mut self) {
        self.known_tool_ids.clear();
        self.completed_tool_ids.clear();
    }
}

#[cfg(test)]
mod tests {
    use cersei::events::{ToolResultCompaction, ToolResultCompactionStage};
    use cersei::tools::{ToolDisplayKind, ToolDisplayLabels, ToolPresentation};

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

    #[test]
    fn duplicate_tool_start_by_id_is_ignored() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        transcript.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/lib.rs" }),
            ToolPresentation::default(),
        );

        assert_eq!(transcript.progressing_parts().len(), 1);
        let tool = tool_part(&transcript.progressing_parts()[0]);
        assert_eq!(tool.id, "tool-1");
        assert_eq!(tool.input.path.as_deref(), Some("src/main.rs"));
    }

    #[test]
    fn duplicate_tool_finish_by_id_is_ignored() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            ToolPresentation::default(),
        );
        transcript.finish_tool(
            "tool-1",
            "Bash",
            "first",
            false,
            &Value::Null,
            ToolPresentation::default(),
            None,
        );
        transcript.finish_tool(
            "tool-1",
            "Bash",
            "second",
            true,
            &Value::Null,
            ToolPresentation::default(),
            None,
        );

        assert_eq!(transcript.progressing_parts().len(), 1);
        let tool = tool_part(&transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("first"));
    }

    fn user_request_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::UserRequest).with_labels(
            ToolDisplayLabels::new()
                .running("Awaiting user response")
                .success("Asked user"),
        )
    }

    #[test]
    fn user_request_stays_active_and_out_of_ready_transcript() {
        let mut transcript = TranscriptState::default();
        let presentation = user_request_presentation();

        assert!(transcript.start_tool(
            "ask-1",
            "AskUserQuestion",
            &serde_json::json!({ "question": "Which file should I edit?" }),
            presentation.clone(),
        ));

        assert!(transcript.progressing_parts().is_empty());
        assert_eq!(transcript.active_requests().len(), 1);
        assert_eq!(transcript.active_requests()[0].id(), "ask-1");
        assert_eq!(
            transcript.active_requests()[0]
                .tool()
                .input
                .question
                .as_deref(),
            Some("Which file should I edit?")
        );

        assert!(transcript.finish_tool(
            "ask-1",
            "AskUserQuestion",
            "User response requested.",
            false,
            &serde_json::json!({ "question": "Which file should I edit?" }),
            presentation,
            None,
        ));

        assert_eq!(transcript.active_requests().len(), 1);
        assert!(!transcript.commit_assistant());
        assert!(transcript.turns.is_empty());
    }

    #[test]
    fn user_reply_clears_active_requests() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(
            "ask-1",
            "AskUserQuestion",
            &serde_json::json!({ "question": "Proceed?" }),
            user_request_presentation(),
        );
        transcript.push_user("yes");

        assert!(transcript.active_requests().is_empty());
        assert_eq!(transcript.turns.len(), 1);
        assert_eq!(transcript.turns[0].role, TurnRole::User);
        assert_eq!(transcript.turns[0].text_content(), "yes");
    }

    #[test]
    fn duplicate_user_request_start_by_id_is_ignored() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(
            "ask-1",
            "AskUserQuestion",
            &serde_json::json!({ "question": "First?" }),
            user_request_presentation(),
        );
        assert!(!transcript.start_tool(
            "ask-1",
            "AskUserQuestion",
            &serde_json::json!({ "question": "Second?" }),
            user_request_presentation(),
        ));

        assert_eq!(transcript.active_requests().len(), 1);
        assert_eq!(
            transcript.active_requests()[0]
                .tool()
                .input
                .question
                .as_deref(),
            Some("First?")
        );
        assert!(transcript.progressing_parts().is_empty());
    }
}
