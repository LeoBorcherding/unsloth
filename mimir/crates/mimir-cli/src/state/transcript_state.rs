use std::collections::HashSet;

use cersei::events::{ContextCompactionOutcome, ToolResultCompaction};
use cersei::prelude::Message;
use cersei::tools::{ToolDisplayKind, tool_names::SUBMIT_PLAN};

use super::{
    ActiveRequest, BashTranscript, PlanReadyPreview, ToolCall, Turn, TurnPart, TurnRole,
    conversation::{
        ToolFinishedUpdate, ToolInput, ToolStartedUpdate, find_tool_by_id_mut, find_tool_mut,
        push_text_part, push_thinking_part, turns_from_messages, turns_from_transcript,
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

    pub fn active_user_request(&self) -> Option<&ActiveRequest> {
        self.active_requests.current()
    }

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let changed = self.active_requests.clear();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_next_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_next_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_previous_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_previous_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_user_request_option(&mut self, index: usize) -> bool {
        let changed = self.active_requests.select_option(index);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn select_highlighted_user_request_option(&mut self) -> bool {
        let changed = self.active_requests.select_highlighted_option();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn selected_user_request_response(&self) -> Option<String> {
        self.active_requests.selected_response()
    }

    pub(crate) fn commit_current_user_request_answer(&mut self) -> bool {
        let changed = self.active_requests.commit_current_answer();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_next_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_next_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_previous_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_previous_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn move_to_first_unanswered_user_request_question(&mut self) -> bool {
        let changed = self.active_requests.move_to_first_unanswered_question();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn set_current_user_request_freeform_answer(&mut self, answer: String) -> bool {
        let changed = self.active_requests.set_current_freeform_answer(answer);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn show_user_request_notes(&mut self) -> bool {
        let changed = self.active_requests.show_notes();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn clear_user_request_notes_view(&mut self) -> bool {
        let changed = self.active_requests.clear_notes_view();
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn all_user_request_answers_committed(&self) -> bool {
        self.active_requests
            .current()
            .is_some_and(ActiveRequest::all_answers_committed)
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

    pub(crate) fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        let changed = if update.display_kind() == ToolDisplayKind::UserRequest {
            self.active_requests.start_tool(update)
        } else {
            self.progressing.start_tool(update)
        };
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn finish_tool(&mut self, update: &ToolFinishedUpdate) -> bool {
        if update.display_kind() == ToolDisplayKind::UserRequest
            || self.active_requests.has_seen_tool_id(&update.id)
        {
            let changed = self.active_requests.finish_tool(&update.id);
            if changed {
                self.mark_progressing_changed();
            }
            return changed;
        }

        let changed = self.progressing.finish_tool(update);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn show_plan_ready(&mut self, tool_id: &str, preview: PlanReadyPreview) {
        if self
            .progressing
            .replace_submit_plan_tool(tool_id, preview.clone())
        {
            self.mark_progressing_changed();
            return;
        }

        for turn in self.turns.iter_mut().rev() {
            if replace_submit_plan_tool_part(&mut turn.parts, tool_id, preview.clone()) {
                self.mark_transcript_changed();
                return;
            }
        }

        self.push_turn(TurnRole::Assistant, vec![TurnPart::PlanReady(preview)]);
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

    pub(crate) fn push_context_compaction(&mut self, outcome: ContextCompactionOutcome) {
        self.push_turn(TurnRole::System, vec![TurnPart::Compaction(outcome)]);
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

    pub(crate) fn replace_history_transcript(
        &mut self,
        transcript: &cersei::memory::SessionTranscript,
    ) -> cersei::prelude::Result<()> {
        self.turns = turns_from_transcript(transcript)?;
        self.progressing.clear();
        self.active_requests.clear();
        self.mark_transcript_changed();
        self.mark_progressing_changed();
        self.close_expansion();
        self.reset_scrolls_to_bottom();
        Ok(())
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

    fn current(&self) -> Option<&ActiveRequest> {
        self.requests.first()
    }

    fn current_mut(&mut self) -> Option<&mut ActiveRequest> {
        self.requests.first_mut()
    }

    fn select_next_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_next_current_option)
    }

    fn select_previous_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_previous_current_option)
    }

    fn select_option(&mut self, index: usize) -> bool {
        self.current_mut()
            .is_some_and(|request| request.select_current_option(index))
    }

    fn select_highlighted_option(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::select_highlighted_option)
    }

    fn selected_response(&self) -> Option<String> {
        self.current()?.selected_response()
    }

    fn commit_current_answer(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::commit_current_answer)
    }

    fn move_to_next_question(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::move_to_next_question)
    }

    fn move_to_previous_question(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::move_to_previous_question)
    }

    fn move_to_first_unanswered_question(&mut self) -> bool {
        self.current_mut().is_some_and(|request| {
            request
                .first_unanswered_question_index()
                .is_some_and(|index| request.move_to_question(index))
        })
    }

    fn set_current_freeform_answer(&mut self, answer: String) -> bool {
        let Some(request) = self.current_mut() else {
            return false;
        };
        if request.current_freeform_answer() == answer {
            return false;
        }
        request.set_current_freeform_answer(answer);
        true
    }

    fn show_notes(&mut self) -> bool {
        self.current_mut().is_some_and(ActiveRequest::show_notes)
    }

    fn clear_notes_view(&mut self) -> bool {
        self.current_mut()
            .is_some_and(ActiveRequest::clear_notes_view)
    }

    fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if self.ids.has_seen(&update.id) {
            return false;
        }

        self.ids.track(&update.id);
        self.requests.push(ActiveRequest::from_tool_start(update));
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

    fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if self.ids.has_seen(&update.id) {
            return false;
        }
        self.ids.track(&update.id);
        self.parts
            .push(TurnPart::Tool(ToolCall::from_started(update)));
        true
    }

    fn finish_tool(&mut self, update: &ToolFinishedUpdate) -> bool {
        if self.ids.is_completed(&update.id) {
            return false;
        }

        if let Some(tool) = find_tool_mut(&mut self.parts, &update.id, &update.name) {
            tool.finish(update);
            self.ids.complete(&update.id);
            true
        } else if update.id.is_empty() {
            false
        } else {
            self.ids.track(&update.id);
            let mut tool = ToolCall::from_started(ToolStartedUpdate {
                id: update.id.clone(),
                name: update.name.clone(),
                input: ToolInput::default(),
                presentation: update.presentation.clone(),
            });
            tool.finish(update);
            self.parts.push(TurnPart::Tool(tool));
            self.ids.complete(&update.id);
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

    fn replace_submit_plan_tool(&mut self, tool_id: &str, preview: PlanReadyPreview) -> bool {
        replace_submit_plan_tool_part(&mut self.parts, tool_id, preview)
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

fn replace_submit_plan_tool_part(
    parts: &mut [TurnPart],
    tool_id: &str,
    preview: PlanReadyPreview,
) -> bool {
    if tool_id.is_empty() {
        return false;
    }

    let Some(part) = parts.iter_mut().find(|part| {
        matches!(
            part,
            TurnPart::Tool(tool) if tool.id == tool_id && tool.name == SUBMIT_PLAN
        )
    }) else {
        return false;
    };

    *part = TurnPart::PlanReady(preview);
    true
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
    use cersei::tools::{ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation};

    use crate::state::ToolStatus;

    use super::*;

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_) => {
                panic!("expected tool part");
            }
        }
    }

    fn started(
        id: &str,
        name: &str,
        input: &serde_json::Value,
        presentation: ToolPresentation,
    ) -> ToolStartedUpdate {
        ToolStartedUpdate::from_arguments(id, name, input, presentation)
    }

    fn finished(
        id: &str,
        name: &str,
        output: &str,
        is_error: bool,
        presentation: ToolPresentation,
    ) -> ToolFinishedUpdate {
        ToolFinishedUpdate::from_event(
            id,
            name,
            output,
            is_error,
            ToolOutputProfile::default(),
            presentation,
            None,
        )
    }

    #[test]
    fn commit_assistant_moves_progressing_parts_to_ready_turn() {
        let mut transcript = TranscriptState::default();

        transcript.push_text_delta("before");
        transcript.start_tool(started(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            ToolPresentation::default(),
        ));
        transcript.finish_tool(&finished(
            "tool-1",
            "Bash",
            "ok",
            false,
            ToolPresentation::default(),
        ));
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
        transcript.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        ));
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

        transcript.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        ));
        transcript.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/lib.rs" }),
            ToolPresentation::default(),
        ));

        assert_eq!(transcript.progressing_parts().len(), 1);
        let tool = tool_part(&transcript.progressing_parts()[0]);
        assert_eq!(tool.id, "tool-1");
        assert_eq!(tool.input.path.as_deref(), Some("src/main.rs"));
    }

    #[test]
    fn duplicate_tool_finish_by_id_is_ignored() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(started(
            "tool-1",
            "Bash",
            &serde_json::json!({ "command": "echo ok" }),
            ToolPresentation::default(),
        ));
        transcript.finish_tool(&finished(
            "tool-1",
            "Bash",
            "first",
            false,
            ToolPresentation::default(),
        ));
        transcript.finish_tool(&finished(
            "tool-1",
            "Bash",
            "second",
            true,
            ToolPresentation::default(),
        ));

        assert_eq!(transcript.progressing_parts().len(), 1);
        let tool = tool_part(&transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("first"));
    }

    #[test]
    fn empty_tool_ids_finish_same_name_starts_in_order() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(started(
            "",
            "CodeSearch",
            &serde_json::json!({ "query": "first" }),
            ToolPresentation::default(),
        ));
        transcript.start_tool(started(
            "",
            "CodeSearch",
            &serde_json::json!({ "query": "second" }),
            ToolPresentation::default(),
        ));

        assert!(transcript.finish_tool(&finished(
            "",
            "CodeSearch",
            "first result",
            false,
            ToolPresentation::default(),
        )));

        let first = tool_part(&transcript.progressing_parts()[0]);
        let second = tool_part(&transcript.progressing_parts()[1]);
        assert_eq!(first.status, ToolStatus::Done);
        assert_eq!(first.output_full(), Some("first result"));
        assert_eq!(second.status, ToolStatus::Running);
        assert!(second.output_full().is_none());

        assert!(transcript.finish_tool(&finished(
            "",
            "CodeSearch",
            "second result",
            false,
            ToolPresentation::default(),
        )));

        let first = tool_part(&transcript.progressing_parts()[0]);
        let second = tool_part(&transcript.progressing_parts()[1]);
        assert_eq!(first.status, ToolStatus::Done);
        assert_eq!(first.output_full(), Some("first result"));
        assert_eq!(second.status, ToolStatus::Done);
        assert_eq!(second.output_full(), Some("second result"));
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

        assert!(transcript.start_tool(started(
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
            presentation.clone(),
        )));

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
        assert_eq!(
            transcript.active_requests()[0]
                .tool()
                .input
                .ask_questions
                .len(),
            1
        );
        assert_eq!(
            transcript.active_requests()[0].tool().input.ask_questions[0].options[0].label,
            "Current file"
        );

        assert!(transcript.finish_tool(&finished(
            "ask-1",
            "ask_user",
            "User replied:\nCurrent file",
            false,
            presentation,
        )));

        assert_eq!(transcript.active_requests().len(), 1);
        assert!(!transcript.commit_assistant());
        assert!(transcript.turns.is_empty());
    }

    #[test]
    fn multi_question_user_request_aggregates_committed_answers() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(started(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [
                    {
                        "id": "provider",
                        "prompt": "Which provider?",
                        "options": [
                            {"label": "Both", "description": "Cover both providers."},
                            {"label": "RunPod", "description": "RunPod only."}
                        ]
                    },
                    {
                        "id": "details",
                        "prompt": "What should I preserve?"
                    }
                ]
            }),
            user_request_presentation(),
        ));

        assert!(transcript.commit_current_user_request_answer());
        assert!(transcript.move_to_next_user_request_question());
        assert!(
            transcript
                .set_current_user_request_freeform_answer("preserve current CLI flags".to_string())
        );
        assert!(transcript.commit_current_user_request_answer());

        let response = transcript.selected_user_request_response().unwrap();
        assert!(response.contains("provider: Both"));
        assert!(response.contains("details: preserve current CLI flags"));
        assert!(transcript.all_user_request_answers_committed());
    }

    #[test]
    fn user_reply_clears_active_requests() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(started(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "proceed",
                    "prompt": "Proceed?"
                }]
            }),
            user_request_presentation(),
        ));
        transcript.push_user("yes");

        assert!(transcript.active_requests().is_empty());
        assert_eq!(transcript.turns.len(), 1);
        assert_eq!(transcript.turns[0].role, TurnRole::User);
        assert_eq!(transcript.turns[0].text_content(), "yes");
    }

    #[test]
    fn duplicate_user_request_start_by_id_is_ignored() {
        let mut transcript = TranscriptState::default();

        transcript.start_tool(started(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "first",
                    "prompt": "First?"
                }]
            }),
            user_request_presentation(),
        ));
        assert!(!transcript.start_tool(started(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "second",
                    "prompt": "Second?"
                }]
            }),
            user_request_presentation(),
        )));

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
