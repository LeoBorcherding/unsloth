#[cfg(test)]
use super::conversation::turns_from_messages;
#[cfg(test)]
use mimir_types::Message;
use std::{collections::HashMap, time::Duration};

use mimir_agent::{
    FinishedTool,
    events::{StreamEvent, ToolResultCompaction},
};
#[cfg(test)]
use mimir_memory::SessionLeafTarget;
use mimir_tools::{ToolDisplayKind, ToolPresentation, ask_user::AskUserResponse};
use mimir_types::{SubagentRunPresentation, ThinkingKind};

#[cfg(test)]
use super::conversation::turns_from_transcript_target;
use super::{
    PlanReadyPreview, ShellTranscript, ToolCall, ToolStatus, Turn, TurnPart, TurnRole,
    conversation::{
        SubagentAnimationOwner, SubagentToolInput, TextPart, ThinkingPart, ToolFinishRestoration,
        ToolInput, ToolStartedUpdate, decode_tool_finish_restoration, deliver_subagent_result,
        find_preparing_tool_mut, find_subagent_launch_mut, find_tool_by_id_mut, find_tool_mut,
        merge_subagent_completion, subagent_attempt_matches, subagent_result_is_completion,
        turns_from_display_items_with_artifact_root,
    },
    scroll::TranscriptScroll,
};
use active_requests::ActiveRequests;
use tool_ids::ToolIdTracker;

mod active_request;
mod active_requests;
mod tool_ids;

pub use active_request::ActiveRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiveSubagentUpdate {
    pub(crate) matched: bool,
    pub(crate) changed: bool,
}

fn update_live_subagent_tool(
    tool: &mut ToolCall,
    output: &str,
    run: &SubagentRunPresentation,
    animation_owner: SubagentAnimationOwner,
) -> bool {
    if tool.presentation.display_kind != ToolDisplayKind::Agent
        || tool.presentation.subagent.as_ref().is_some_and(|current| {
            current.attempt == run.attempt
                && current.status.is_terminal()
                && !run.status.is_terminal()
        })
    {
        return false;
    }
    let presentation_changed = tool
        .presentation
        .subagent
        .as_ref()
        .is_none_or(|current| !current.same_semantic_progress(run));
    if presentation_changed {
        tool.presentation.subagent = Some(run.clone());
    }
    let output_changed = tool.set_live_output(output);
    let animation_owner_changed = tool.set_subagent_animation_owner(animation_owner);
    presentation_changed || output_changed || animation_owner_changed
}

fn subagent_guidance_target(tool: &ToolCall) -> Option<SubagentRunPresentation> {
    (matches!(tool.input.subagent, Some(SubagentToolInput::Message { .. }))
        && tool.status == ToolStatus::Done)
        .then(|| tool.presentation.subagent.clone())
        .flatten()
}

const WORK_DURATION_LABEL_THRESHOLD_SECS: u64 = 60;

#[derive(Debug, Clone)]
pub struct TranscriptState {
    pub turns: Vec<Turn>,
    progressing: ProgressingTranscript,

    model_attempt_checkpoint: Option<ModelAttemptCheckpoint>,
    optimistic_user_turns: Vec<OptimisticUserTurn>,
    active_requests: ActiveRequests,
    pub(crate) transcript_scroll: TranscriptScroll,
    latest_transcript_scroll: TranscriptScroll,
    full_transcript_scroll: TranscriptScroll,
    transcript_expansion: TranscriptExpansion,
    transcript_generation: u64,
    progressing_generation: u64,
    thinking_expanded: bool,

    turn_render_versions: Vec<u64>,
    next_turn_render_version: u64,
}

#[derive(Debug, Clone)]
pub struct OptimisticUserTurn {
    command_id: String,
    turn: Turn,
}

impl OptimisticUserTurn {
    pub fn command_id(&self) -> &str {
        &self.command_id
    }

    pub fn turn(&self) -> &Turn {
        &self.turn
    }

    #[cfg(test)]
    pub fn text_content(&self) -> String {
        self.turn.text_content()
    }
}

#[derive(Debug, Clone, Default)]
struct ProgressingTranscript {
    parts: Vec<TurnPart>,
    ids: ToolIdTracker,
    stream_blocks: HashMap<usize, ProgressingBlock>,
    thinking_expanded: bool,
}

#[derive(Debug, Clone)]
struct ModelAttemptCheckpoint {
    part_count: usize,
    stream_blocks: HashMap<usize, ProgressingBlock>,
}

#[derive(Debug, Clone)]
struct ProgressingBlock {
    part_index: Option<usize>,
    kind: ProgressingBlockKind,
}

#[derive(Debug, Clone)]
enum ProgressingBlockKind {
    Text,
    Thinking,
    Tool(Box<ProgressingToolBlock>),
}

#[derive(Debug, Clone, Default)]
struct ProgressingToolBlock {
    id: String,
    name: String,
    presentation: Option<ToolPresentation>,
    partial_json: String,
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
        self.has_progressing_parts()
            || !self.optimistic_user_turns.is_empty()
            || !self.active_requests.is_empty()
    }

    pub fn progressing_parts(&self) -> &[TurnPart] {
        self.progressing.parts()
    }

    pub fn active_thinking_animation_tick(&self) -> Option<u64> {
        self.progressing.active_thinking_animation_tick()
    }

    pub fn active_thinking_elapsed_secs(&self) -> Option<u64> {
        self.progressing.active_thinking_elapsed_secs()
    }

    pub fn toggle_thinking_expansion(&mut self) -> bool {
        let changed_turns = self
            .turns
            .iter()
            .enumerate()
            .filter_map(|(index, turn)| {
                turn.parts
                    .iter()
                    .any(|part| matches!(part, TurnPart::Thinking(_)))
                    .then_some(index)
            })
            .collect::<Vec<_>>();
        let has_progressing = self
            .progressing
            .parts
            .iter()
            .any(|part| matches!(part, TurnPart::Thinking(_)));
        if changed_turns.is_empty() && !has_progressing {
            return false;
        }

        let expanded = !self.thinking_expanded;
        self.thinking_expanded = expanded;
        self.progressing.thinking_expanded = expanded;
        for &index in &changed_turns {
            for part in &mut self.turns[index].parts {
                if let TurnPart::Thinking(thinking) = part {
                    thinking.set_expanded(expanded);
                }
            }
        }
        for part in &mut self.progressing.parts {
            if let TurnPart::Thinking(thinking) = part {
                thinking.set_expanded(expanded);
            }
        }
        for index in changed_turns {
            self.mark_turn_render_changed(index);
        }
        self.mark_transcript_changed();
        if has_progressing {
            self.mark_progressing_changed();
        }
        true
    }

    pub fn optimistic_user_turns(&self) -> &[OptimisticUserTurn] {
        &self.optimistic_user_turns
    }

    pub fn active_requests(&self) -> &[ActiveRequest] {
        self.active_requests.requests()
    }

    pub fn active_user_request(&self) -> Option<&ActiveRequest> {
        self.active_requests.current()
    }

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let changed = self.active_requests.dismiss();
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

    pub(crate) fn selected_user_request_response(&self) -> Option<AskUserResponse> {
        self.active_requests.selected_response()
    }

    pub(crate) fn promote_answered_user_request(&mut self, response: AskUserResponse) -> bool {
        if let Some(request) = self
            .active_requests
            .current()
            .filter(|request| request.transient)
        {
            let id = request.id().to_string();
            return self.settle_tool_approval(&id);
        }
        let Some(tool) = self.active_requests.complete_current(response) else {
            return false;
        };
        self.progressing.push_answered_user_request(tool);
        self.mark_progressing_changed();
        true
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

    #[cfg(test)]
    pub fn assistant_turn_count(&self) -> usize {
        self.turns
            .iter()
            .filter(|turn| turn.role == TurnRole::Assistant)
            .count()
    }

    #[cfg(test)]
    pub fn tool_count(&self) -> usize {
        self.turns.iter().map(Turn::tool_count).sum()
    }

    pub fn transcript_scroll_offset(&self) -> usize {
        self.active_scroll().offset()
    }

    pub fn transcript_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> usize {
        self.active_scroll()
            .offset_for_dimensions(content_height, viewport_height)
    }

    #[cfg(test)]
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

    pub(crate) fn push_user(&mut self, content: impl Into<TextPart>) {
        let cleared_requests = self.active_requests.dismiss();
        self.push_turn(TurnRole::User, vec![TurnPart::Text(content.into())]);
        if cleared_requests {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn replace_last_user_text(&mut self, expected: &str, replacement: TextPart) -> bool {
        let Some(index) = self.turns.len().checked_sub(1) else {
            return false;
        };
        let turn = &self.turns[index];
        if turn.role != TurnRole::User || turn.text_content() != expected {
            return false;
        }

        self.turns[index].parts = vec![TurnPart::Text(replacement)];
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
        true
    }

    pub(crate) fn push_optimistic_user(
        &mut self,
        command_id: impl Into<String>,
        content: impl Into<TextPart>,
    ) {
        self.optimistic_user_turns.push(OptimisticUserTurn {
            command_id: command_id.into(),
            turn: Turn {
                role: TurnRole::User,
                parts: vec![TurnPart::Text(content.into())],
            },
        });
        self.mark_progressing_changed();
    }

    pub(crate) fn promote_optimistic_user(&mut self, command_id: &str) -> bool {
        let Some(index) = self.optimistic_user_index(command_id) else {
            return false;
        };
        let optimistic = self.optimistic_user_turns.remove(index);
        self.turns.push(optimistic.turn);

        self.push_turn_render_version();
        self.mark_transcript_changed();
        self.mark_progressing_changed();
        true
    }

    pub(crate) fn discard_optimistic_user(&mut self, command_id: &str) -> bool {
        let Some(index) = self.optimistic_user_index(command_id) else {
            return false;
        };
        self.optimistic_user_turns.remove(index);
        self.mark_progressing_changed();
        true
    }

    pub(crate) fn push_system(&mut self, content: impl Into<String>) {
        self.push_turn(
            TurnRole::System,
            vec![TurnPart::Text(TextPart::from(content.into()))],
        );
    }

    pub(crate) fn push_subagent_completion(
        &mut self,
        completion: mimir_types::PromptCommandSubagentCompletion,
    ) {
        self.record_subagent_completion(completion, true);
    }

    pub(crate) fn record_subagent_completion(
        &mut self,
        completion: mimir_types::PromptCommandSubagentCompletion,
        delivered: bool,
    ) {
        use super::conversation::SubagentNotice;
        let run = &completion.run;
        let tool_call_id = self.update_subagent_launch(run);
        if merge_subagent_completion(
            &mut self.progressing.parts,
            &completion,
            delivered,
            tool_call_id.as_deref(),
        ) {
            self.mark_progressing_changed();
            return;
        }
        for index in (0..self.turns.len()).rev() {
            if merge_subagent_completion(
                &mut self.turns[index].parts,
                &completion,
                delivered,
                tool_call_id.as_deref(),
            ) {
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
                return;
            }
        }
        // Foreground launches and an already retrieved result own their completion row.
        if self.turns.iter().flat_map(|turn| &turn.parts).chain(&self.progressing.parts).any(|part| {
            matches!(part, TurnPart::Tool(tool) if subagent_attempt_matches(tool, run)
                && (matches!(tool.input.subagent, Some(SubagentToolInput::Launch { background: false, .. }))
                    || subagent_result_is_completion(tool) && !tool.subagent_folded))
        }) {
            return;
        }
        self.push_subagent_notice(SubagentNotice::Completion {
            completion: Box::new(completion),
            delivered,
            tool_call_id,
        });
    }

    fn update_subagent_launch(&mut self, run: &SubagentRunPresentation) -> Option<String> {
        let mut tool_call_id = None;
        if let Some(tool) = find_subagent_launch_mut(&mut self.progressing.parts, run) {
            tool_call_id = Some(tool.id.clone());
            tool.presentation.subagent = Some(run.clone());
            tool.set_subagent_animation_owner(SubagentAnimationOwner::None);
            self.mark_progressing_changed();
        } else {
            for index in (0..self.turns.len()).rev() {
                if let Some(tool) = find_subagent_launch_mut(&mut self.turns[index].parts, run) {
                    tool_call_id = Some(tool.id.clone());
                    tool.presentation.subagent = Some(run.clone());
                    tool.set_subagent_animation_owner(SubagentAnimationOwner::None);
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                    break;
                }
            }
        }
        tool_call_id
    }

    pub(crate) fn push_subagent_notice(&mut self, notice: super::conversation::SubagentNotice) {
        if self.progressing.parts.is_empty() {
            if matches!(
                notice,
                super::conversation::SubagentNotice::Completion { .. }
            ) && let Some(turn) = self.turns.last_mut()
                && turn.parts.iter().all(|part| {
                    matches!(
                        part,
                        TurnPart::SubagentNotice(
                            super::conversation::SubagentNotice::Completion { .. }
                        )
                    )
                })
            {
                turn.parts.push(TurnPart::SubagentNotice(notice));
                self.mark_turn_render_changed(self.turns.len() - 1);
                self.mark_transcript_changed();
            } else {
                self.push_turn(TurnRole::Assistant, vec![TurnPart::SubagentNotice(notice)]);
            }
        } else {
            let waiting = self.progressing.parts.iter().find_map(|part| match part {
                TurnPart::SubagentNotice(super::conversation::SubagentNotice::Waiting(count)) => {
                    Some(*count)
                }
                _ => None,
            });
            self.set_subagent_waiting(0);
            self.progressing
                .parts
                .push(TurnPart::SubagentNotice(notice));
            if let Some(count) = waiting {
                self.set_subagent_waiting(count);
            }
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn set_subagent_waiting(&mut self, remaining: usize) {
        use super::conversation::SubagentNotice;
        let previous = self
            .progressing
            .parts
            .iter()
            .find_map(|part| match part {
                TurnPart::SubagentNotice(SubagentNotice::Waiting(count)) => Some(*count),
                _ => None,
            })
            .unwrap_or(0);
        if previous != remaining {
            self.progressing.parts.retain(|part| {
                !matches!(part, TurnPart::SubagentNotice(SubagentNotice::Waiting(_)))
            });
            if remaining > 0 {
                self.progressing
                    .parts
                    .push(TurnPart::SubagentNotice(SubagentNotice::Waiting(remaining)));
            }
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn push_shell(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.push_turn(
            TurnRole::User,
            vec![TurnPart::Shell(ShellTranscript::completed(
                command,
                output,
                is_error,
                duration_ms,
            ))],
        );
    }

    pub(crate) fn begin_live_shell(&mut self, command: &str) {
        self.push_turn(
            TurnRole::User,
            vec![TurnPart::Shell(ShellTranscript::live(command))],
        );
    }

    pub(crate) fn append_live_shell_output(&mut self, delta: &[u8]) -> bool {
        let Some((index, shell)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().rev().find_map(|part| match part {
                        TurnPart::Shell(shell) => Some((index, shell)),
                        _ => None,
                    })
                })
        else {
            return false;
        };
        if !shell.append_output(delta) {
            return false;
        }
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
        true
    }

    pub(crate) fn finish_live_shell(
        &mut self,
        command: &str,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        let output = output.into();
        let Some((index, shell)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().rev().find_map(|part| match part {
                        TurnPart::Shell(shell) if shell.command == command => Some((index, shell)),
                        _ => None,
                    })
                })
        else {
            self.push_shell(command, output, is_error, duration_ms);
            return;
        };
        shell.finish(output, is_error, duration_ms);
        self.mark_turn_render_changed(index);
        self.mark_transcript_changed();
    }

    pub(crate) fn begin_model_attempt(&mut self) {
        self.model_attempt_checkpoint = Some(ModelAttemptCheckpoint {
            part_count: self.progressing.parts.len(),
            stream_blocks: self.progressing.stream_blocks.clone(),
        });
    }

    pub(crate) fn reset_model_attempt(&mut self) {
        let Some(checkpoint) = self.model_attempt_checkpoint.clone() else {
            return;
        };
        let notices = self
            .progressing
            .parts
            .drain(checkpoint.part_count..)
            .filter(|part| matches!(part, TurnPart::SubagentNotice(_)))
            .collect::<Vec<_>>();
        self.progressing.parts.extend(notices);
        self.progressing.stream_blocks = checkpoint.stream_blocks;
        self.mark_progressing_changed();
    }

    pub(crate) fn apply_stream_event(&mut self, event: &StreamEvent) -> bool {
        let changed = self.progressing.apply_stream_event(event);
        if changed
            && matches!(
                event,
                StreamEvent::InputJsonDelta { .. } | StreamEvent::ContentBlockStart { .. }
            )
        {
            self.resolve_retained_terminal_context();
        }
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn replace_progressing_text(&mut self, text: &str) {
        let mut remap = vec![None; self.progressing.parts.len()];
        let mut retained = Vec::with_capacity(self.progressing.parts.len());
        for (old_index, part) in self.progressing.parts.drain(..).enumerate() {
            if matches!(part, TurnPart::Text(_)) {
                continue;
            }
            remap[old_index] = Some(retained.len());
            retained.push(part);
        }
        self.progressing.parts = retained;
        self.progressing.stream_blocks.retain(|_, block| {
            if matches!(block.kind, ProgressingBlockKind::Text) {
                return false;
            }
            if let Some(old_index) = block.part_index {
                block.part_index = remap.get(old_index).copied().flatten();
            }
            true
        });
        self.progressing.parts.push(TurnPart::Text(text.into()));
        self.mark_progressing_changed();
    }

    pub(crate) fn restore_user_request(&mut self, request: &mimir_tools::ask_user::UserRequest) {
        if let Some(current) = self.active_requests.current() {
            let tool_id = current.id().to_string();
            self.user_request_ready(&tool_id, &request.id);
        } else {
            self.start_tool_approval(
                &request.id,
                mimir_tools::tool_names::ASK_USER,
                &request.questions,
            );
        }
    }

    pub(crate) fn settle_restored_question(&mut self) {
        if self.active_requests.settle_restored_question() {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn user_request_ready(&mut self, tool_call_id: &str, request_id: &str) {
        if self.active_requests.ready(tool_call_id, request_id) {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn start_tool_approval(
        &mut self,
        id: &str,
        name: &str,
        questions: &[mimir_tools::ask_user::AskUserQuestion],
    ) {
        let update = ToolStartedUpdate::from_arguments(
            id,
            name,
            &serde_json::json!({"questions": questions}),
            ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
        );
        if self.active_requests.start_approval(update) {
            self.mark_progressing_changed();
        }
    }

    pub(crate) fn settle_tool_approval(&mut self, id: &str) -> bool {
        let changed = self.active_requests.finish_tool(id);
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if update.display_kind() == ToolDisplayKind::UserRequest {
            let removed_inline_tool = self
                .progressing
                .remove_preparing_tool(&update.id, &update.name);
            let changed = self.active_requests.start_tool(update);
            if changed || removed_inline_tool {
                self.mark_progressing_changed();
            }
            return changed;
        }

        let changed = self.progressing.start_tool(update);
        if changed {
            self.resolve_retained_terminal_context();
        }
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    /// Retained commands belong to this transcript's session, never the newest tool.
    fn resolve_retained_terminal_context(&mut self) {
        Self::resolve_retained_terminal_parts(
            &mut self.progressing.parts,
            self.turns.iter().flat_map(|turn| &turn.parts),
        );
    }

    fn resolve_retained_terminal_parts<'a>(
        progressing: &mut [TurnPart],
        history: impl Iterator<Item = &'a TurnPart>,
    ) {
        let candidates: Vec<_> = progressing
            .iter()
            .enumerate()
            .filter_map(|(index, part)| {
                let TurnPart::Tool(tool) = part else {
                    return None;
                };
                (tool.presentation.display_kind == ToolDisplayKind::Shell
                    && matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running)
                    && matches!(
                        tool.input.shell_action.as_deref(),
                        Some("inspect" | "terminate")
                    )
                    && tool
                        .input
                        .command
                        .as_deref()
                        .is_none_or(|command| command.trim().is_empty()))
                .then_some(tool.input.session_id)
                .flatten()
                .map(|session_id| (index, session_id))
            })
            .collect();
        if candidates.is_empty() {
            return;
        }
        // Only clone commands requested by unresolved live rows, not the entire session.
        let mut commands: HashMap<_, Option<String>> = candidates
            .iter()
            .map(|(_, session_id)| (*session_id, None))
            .collect();
        let mut collect_command = |part: &TurnPart| {
            if let TurnPart::Tool(tool) = part
                && tool.presentation.display_kind == ToolDisplayKind::Shell
                && let Some(shell) = &tool.shell_execution
                && let Some(session_id) = shell.session_id
                && let Some(command) = commands.get_mut(&session_id)
                && !shell.command.trim().is_empty()
            {
                *command = Some(shell.command.clone());
            }
        };
        history.for_each(&mut collect_command);
        progressing.iter().for_each(collect_command);
        for (index, session_id) in candidates {
            if let TurnPart::Tool(tool) = &mut progressing[index]
                && let Some(Some(command)) = commands.get(&session_id)
            {
                tool.input.command = Some(command.clone());
            }
        }
    }

    pub(crate) fn finish_tool_with_artifact_root(
        &mut self,
        tool: &FinishedTool,
        artifact_root: Option<&std::path::Path>,
    ) -> bool {
        if self.active_requests.has_seen_tool_id(&tool.id)
            && self.active_requests.finish_tool(&tool.id)
        {
            self.mark_progressing_changed();
            return true;
        }

        let Ok(mut restoration) = decode_tool_finish_restoration(tool, artifact_root) else {
            return self.progressing.finish_invalid_tool(tool);
        };
        // Live events already carry exact display output. Artifact restoration is only needed
        // when rebuilding persisted transcripts.
        restoration.use_live_output(&tool.result);
        let changed = self.progressing.finish_tool(tool, restoration);
        if !changed {
            return false;
        }

        if let Some(truncated) = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            .filter(|tool| subagent_result_is_completion(tool))
            .and_then(|tool| tool.output_projection.as_ref())
            .map(|projection| !projection.reductions.is_empty())
            && let Some(run) = &tool.presentation.subagent
        {
            self.update_subagent_launch(run);
            let mut folded = deliver_subagent_result(
                &mut self.progressing.parts,
                run,
                &tool.model_result,
                truncated,
            );
            for index in 0..self.turns.len() {
                if deliver_subagent_result(
                    &mut self.turns[index].parts,
                    run,
                    &tool.model_result,
                    truncated,
                ) {
                    folded = true;
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                }
            }
            folded |= self.turns.iter().flat_map(|turn| &turn.parts).chain(&self.progressing.parts).any(|part| matches!(part,
                TurnPart::Tool(prior) if subagent_attempt_matches(prior, run)
                    && (matches!(prior.input.subagent, Some(SubagentToolInput::Launch { background: false, .. }))
                        || prior.id != tool.id && subagent_result_is_completion(prior) && !prior.subagent_folded)
            ));
            if folded
                && let Some(result) = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            {
                result.subagent_folded = true;
            }
        }

        let control = find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            .and_then(|tool| subagent_guidance_target(tool));
        let mut matched_turn = None;
        let mut control_matched = false;
        if let Some(run) = control {
            if let Some(task) = find_subagent_launch_mut(&mut self.progressing.parts, &run) {
                task.subagent_steered = true;
                control_matched = true;
            } else {
                for index in (0..self.turns.len()).rev() {
                    if let Some(task) = find_subagent_launch_mut(&mut self.turns[index].parts, &run)
                    {
                        task.subagent_steered = true;
                        matched_turn = Some(index);
                        control_matched = true;
                        break;
                    }
                }
            }
            if control_matched
                && let Some(control_tool) =
                    find_tool_by_id_mut(&mut self.progressing.parts, &tool.id)
            {
                control_tool.subagent_folded = true;
            }
        }
        if let Some(index) = matched_turn {
            self.mark_turn_render_changed(index);
            self.mark_transcript_changed();
        }
        self.mark_progressing_changed();
        true
    }

    #[cfg(test)]
    pub(crate) fn finish_tool(&mut self, tool: &FinishedTool) -> bool {
        self.finish_tool_with_artifact_root(tool, None)
    }
    pub(crate) fn update_tool_completion_status(&mut self, id: &str, is_error: bool) -> bool {
        if id.is_empty() {
            return false;
        }
        let Some(tool) = find_tool_by_id_mut(&mut self.progressing.parts, id)
            .filter(|tool| tool.status == ToolStatus::Running)
        else {
            return false;
        };
        tool.set_provisional_completion(is_error);
        self.mark_progressing_changed();
        true
    }

    pub(crate) fn update_tool_progress(&mut self, id: &str, text: &str) -> bool {
        let changed = find_tool_by_id_mut(&mut self.progressing.parts, id)
            .filter(|tool| tool.status == ToolStatus::Running)
            .is_some_and(|tool| tool.set_live_output(text));
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn append_tool_output(&mut self, id: &str, bytes: &[u8]) -> bool {
        let changed = find_tool_by_id_mut(&mut self.progressing.parts, id)
            .filter(|tool| tool.status == ToolStatus::Running)
            .is_some_and(|tool| tool.append_live_output(bytes));
        if changed {
            self.mark_progressing_changed();
        }
        changed
    }

    pub(crate) fn update_live_subagent(
        &mut self,
        parent_tool_call_id: Option<&str>,
        output: &str,
        run: &SubagentRunPresentation,
        animation_owner: SubagentAnimationOwner,
    ) -> LiveSubagentUpdate {
        fn find<'a>(
            parts: &'a mut [TurnPart],
            parent_tool_call_id: Option<&str>,
            run: &SubagentRunPresentation,
        ) -> Option<&'a mut ToolCall> {
            if let Some(invocation_id) = parent_tool_call_id {
                return parts.iter_mut().find_map(|part| match part {
                    TurnPart::Tool(tool)
                        if tool.invocation_id.as_deref() == Some(invocation_id) =>
                    {
                        Some(tool)
                    }
                    _ => None,
                });
            }
            find_subagent_launch_mut(parts, run)
        }
        if let Some(tool) = find(&mut self.progressing.parts, parent_tool_call_id, run) {
            let changed = update_live_subagent_tool(tool, output, run, animation_owner);
            if changed {
                self.mark_progressing_changed();
            }
            return LiveSubagentUpdate {
                matched: true,
                changed,
            };
        }

        for index in (0..self.turns.len()).rev() {
            if let Some(tool) = find(&mut self.turns[index].parts, parent_tool_call_id, run) {
                let changed = update_live_subagent_tool(tool, output, run, animation_owner);
                if changed {
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                }
                return LiveSubagentUpdate {
                    matched: true,
                    changed,
                };
            }
        }
        LiveSubagentUpdate {
            matched: false,
            changed: false,
        }
    }

    pub(crate) fn show_plan_ready(&mut self, event_id: &str, preview: PlanReadyPreview) {
        let updated_progressing = find_tool_by_id_mut(&mut self.progressing.parts, event_id)
            .filter(|tool| tool.presentation.display_kind == ToolDisplayKind::Plan)
            .is_some_and(|tool| {
                if tool.input.plan_name.as_deref() == Some(preview.name.as_str()) {
                    return false;
                }
                tool.input.plan_name = Some(preview.name.clone());
                true
            });
        if updated_progressing {
            self.mark_progressing_changed();
        } else {
            for index in (0..self.turns.len()).rev() {
                let changed = find_tool_by_id_mut(&mut self.turns[index].parts, event_id)
                    .filter(|tool| tool.presentation.display_kind == ToolDisplayKind::Plan)
                    .is_some_and(|tool| {
                        if tool.input.plan_name.as_deref() == Some(preview.name.as_str()) {
                            return false;
                        }
                        tool.input.plan_name = Some(preview.name.clone());
                        true
                    });
                if changed {
                    self.mark_turn_render_changed(index);
                    self.mark_transcript_changed();
                    break;
                }
            }
        }
        if self.progressing.is_empty() {
            self.push_turn(TurnRole::Assistant, vec![TurnPart::PlanReady(preview)]);
        } else {
            self.progressing.parts.push(TurnPart::PlanReady(preview));
            self.mark_progressing_changed();
        }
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

        for index in (0..self.turns.len()).rev() {
            if let Some(tool) = find_tool_by_id_mut(&mut self.turns[index].parts, &tool_call_id) {
                tool.add_model_compaction(compaction);
                self.mark_turn_render_changed(index);
                self.mark_transcript_changed();
                return true;
            }
        }

        false
    }

    pub(crate) fn upsert_history_checkpoint(&mut self, notice: super::HistoryCheckpointNotice) {
        if let Some((turn_index, existing)) =
            self.turns
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, turn)| {
                    turn.parts.iter_mut().find_map(|part| match part {
                        TurnPart::Checkpoint(existing) if existing.is_active() => {
                            Some((index, existing))
                        }
                        _ => None,
                    })
                })
        {
            if *existing != notice {
                *existing = notice;
                self.mark_turn_render_changed(turn_index);
                self.mark_transcript_changed();
            }
            return;
        }
        self.push_turn(TurnRole::System, vec![TurnPart::Checkpoint(notice)]);
    }

    pub(crate) fn commit_assistant(&mut self) -> bool {
        self.set_subagent_waiting(0);
        self.model_attempt_checkpoint = None;
        if self.progressing.is_empty() {
            return false;
        }

        let parts = self.progressing.take_parts();
        self.mark_progressing_changed();
        if parts.is_empty() {
            return false;
        }

        self.turns.push(Turn {
            role: TurnRole::Assistant,
            parts,
        });

        self.push_turn_render_version();
        self.mark_transcript_changed();
        true
    }

    pub(crate) fn append_work_duration_to_latest_assistant(
        &mut self,
        duration: Option<Duration>,
    ) -> bool {
        let Some(duration) =
            duration.filter(|duration| duration.as_secs() > WORK_DURATION_LABEL_THRESHOLD_SECS)
        else {
            return false;
        };
        let Some(turn) = self
            .turns
            .last_mut()
            .filter(|turn| turn.role == TurnRole::Assistant)
        else {
            return false;
        };
        if !assistant_turn_has_visible_part(turn) {
            return false;
        }
        if turn
            .parts
            .last()
            .is_some_and(|part| matches!(part, TurnPart::WorkDuration(_)))
        {
            return false;
        }

        turn.parts.push(TurnPart::WorkDuration(duration));
        let turn_index = self.turns.len().saturating_sub(1);
        self.mark_turn_render_changed(turn_index);
        self.mark_transcript_changed();
        true
    }

    #[cfg(test)]
    pub(crate) fn replace_history(&mut self, messages: &[Message]) {
        self.replace_history_turns(turns_from_messages(messages));
    }

    #[cfg(test)]
    pub(crate) fn replace_history_transcript_target(
        &mut self,
        transcript: &mimir_memory::SessionTranscript,
        target: &SessionLeafTarget,
    ) -> mimir_types::Result<()> {
        self.replace_history_turns(turns_from_transcript_target(transcript, target)?);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn replace_history_display_items(
        &mut self,
        session_id: &str,
        items: &[mimir_memory::SessionDisplayEntry],
    ) {
        self.replace_history_turns(turns_from_display_items_with_artifact_root(
            session_id, items, None, None,
        ));
    }

    pub(crate) fn replace_history_display_items_with_artifact_root(
        &mut self,
        session_id: &str,
        items: &[mimir_memory::SessionDisplayEntry],
        artifact_root: &std::path::Path,
        plan_root: &std::path::Path,
    ) {
        self.replace_history_turns(turns_from_display_items_with_artifact_root(
            session_id,
            items,
            Some(artifact_root),
            Some(plan_root),
        ));
    }

    pub(crate) fn rewind_unpersisted_user_turn(&mut self, prompt: &str) {
        let live_changed = self.has_live_parts();
        self.progressing.clear();
        self.optimistic_user_turns.clear();
        self.active_requests.clear();

        let removed_user = self
            .turns
            .last()
            .is_some_and(|turn| turn.role == TurnRole::User && turn.text_content() == prompt)
            .then(|| {
                self.turns.pop();
                self.turn_render_versions.pop();
            })
            .is_some();

        if removed_user {
            self.mark_transcript_changed();
        }
        if live_changed {
            self.mark_progressing_changed();
        }
        if removed_user || live_changed {
            self.close_expansion();
            self.reset_scrolls_to_bottom();
        }
    }

    fn replace_history_turns(&mut self, turns: Vec<Turn>) {
        self.turns = turns;
        self.thinking_expanded = false;
        self.progressing.clear();
        self.optimistic_user_turns.clear();
        self.active_requests.clear();
        self.reset_turn_render_versions();

        self.mark_transcript_changed();
        self.mark_progressing_changed();
        self.close_expansion();
        self.reset_scrolls_to_bottom();
    }

    pub(crate) fn turn_render_version(&self, index: usize) -> u64 {
        self.turn_render_versions
            .get(index)
            .copied()
            .unwrap_or(self.transcript_generation)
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

        self.push_turn_render_version();
        self.mark_transcript_changed();
    }

    fn push_turn_render_version(&mut self) {
        let version = self.allocate_turn_render_version();
        self.turn_render_versions.push(version);
    }

    fn mark_turn_render_changed(&mut self, index: usize) {
        let version = self.allocate_turn_render_version();
        if let Some(slot) = self.turn_render_versions.get_mut(index) {
            *slot = version;
        } else {
            self.reset_turn_render_versions();
        }
    }

    fn reset_turn_render_versions(&mut self) {
        self.turn_render_versions.clear();
        for _ in 0..self.turns.len() {
            let version = self.allocate_turn_render_version();
            self.turn_render_versions.push(version);
        }
    }

    fn allocate_turn_render_version(&mut self) -> u64 {
        let version = self.next_turn_render_version;
        self.next_turn_render_version = self.next_turn_render_version.saturating_add(1).max(1);
        version
    }

    fn optimistic_user_index(&self, command_id: &str) -> Option<usize> {
        self.optimistic_user_turns
            .iter()
            .position(|turn| turn.command_id == command_id)
    }
}

fn assistant_turn_has_visible_part(turn: &Turn) -> bool {
    turn.parts.iter().any(|part| match part {
        TurnPart::Text(text) => !text.trim().is_empty(),
        TurnPart::Tool(_) | TurnPart::PlanReady(_) => true,
        TurnPart::Thinking(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::SubagentNotice(_)
        | TurnPart::BranchSummary(_) => false,
    })
}

fn update_tool_block_metadata(
    tool_block: &mut ProgressingToolBlock,
    id: &str,
    name: &str,
    presentation: Option<&ToolPresentation>,
) {
    if !id.is_empty() {
        tool_block.id = id.to_string();
    }
    if !name.is_empty() {
        tool_block.name = name.to_string();
    }
    if let Some(presentation) = presentation {
        tool_block.presentation = Some(presentation.clone());
    }
}

fn preparing_tool_has_display(tool: &ToolCall) -> bool {
    tool.status != ToolStatus::Preparing || !tool.presentation.title.trim().is_empty()
}

impl Default for TranscriptState {
    fn default() -> Self {
        Self {
            turns: Vec::new(),
            progressing: ProgressingTranscript::default(),

            model_attempt_checkpoint: None,
            optimistic_user_turns: Vec::new(),
            active_requests: ActiveRequests::default(),
            transcript_scroll: TranscriptScroll::new(),
            latest_transcript_scroll: TranscriptScroll::new(),
            full_transcript_scroll: TranscriptScroll::new(),
            transcript_expansion: TranscriptExpansion::None,
            transcript_generation: 0,
            progressing_generation: 0,
            thinking_expanded: false,

            turn_render_versions: Vec::new(),
            next_turn_render_version: 1,
        }
    }
}

impl ProgressingTranscript {
    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn parts(&self) -> &[TurnPart] {
        &self.parts
    }

    fn active_thinking_animation_tick(&self) -> Option<u64> {
        self.active_thinking().map(ThinkingPart::animation_tick)
    }

    fn active_thinking_elapsed_secs(&self) -> Option<u64> {
        self.active_thinking().map(ThinkingPart::elapsed_secs)
    }

    fn active_thinking(&self) -> Option<&ThinkingPart> {
        self.stream_blocks.values().find_map(|block| {
            matches!(block.kind, ProgressingBlockKind::Thinking)
                .then_some(block.part_index)
                .flatten()
                .and_then(|part_index| self.parts.get(part_index))
                .and_then(|part| match part {
                    TurnPart::Thinking(thinking) => Some(thinking),
                    _ => None,
                })
        })
    }

    fn push_answered_user_request(&mut self, tool: ToolCall) {
        self.ids.track(&tool.id);
        self.parts.push(TurnPart::Tool(tool));
    }

    fn apply_stream_event(&mut self, event: &StreamEvent) -> bool {
        match event {
            StreamEvent::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                ..
            } => self.start_content_block(
                *index,
                block_type,
                id.as_deref(),
                name.as_deref(),
                presentation.as_ref(),
            ),
            StreamEvent::TextDelta { index, text } => self.push_indexed_text(*index, text),
            StreamEvent::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.push_indexed_thinking(*index, thinking, *kind),
            StreamEvent::InputJsonDelta {
                index,
                partial_json,
            } => self.push_input_json_delta(*index, partial_json),
            StreamEvent::ContentBlockStop { index } => self.finish_content_block(*index),
        }
    }
    fn finish_content_block(&mut self, index: usize) -> bool {
        let Some(block) = self.stream_blocks.remove(&index) else {
            return false;
        };
        let Some(part_index) = block.part_index else {
            return false;
        };
        let Some(TurnPart::Thinking(thinking)) = self.parts.get_mut(part_index) else {
            return false;
        };
        thinking.finish();
        true
    }

    fn start_content_block(
        &mut self,
        index: usize,
        block_type: &str,
        id: Option<&str>,
        name: Option<&str>,
        presentation: Option<&ToolPresentation>,
    ) -> bool {
        match block_type {
            "text" => {
                self.ensure_text_part(index);
                false
            }
            "thinking" => {
                self.ensure_thinking_part(index, ThinkingKind::Hidden);
                true
            }
            "tool_use" => self.start_tool_block(index, id, name, presentation),
            _ => false,
        }
    }

    fn start_tool_block(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        presentation: Option<&ToolPresentation>,
    ) -> bool {
        let id = id.unwrap_or_default();
        let name = name.unwrap_or_default();
        if let Some(block) = self.stream_blocks.get_mut(&index) {
            let ProgressingBlockKind::Tool(tool_block) = &mut block.kind else {
                return false;
            };
            update_tool_block_metadata(tool_block, id, name, presentation);
        } else {
            let mut tool_block = ProgressingToolBlock::default();
            update_tool_block_metadata(&mut tool_block, id, name, presentation);
            self.stream_blocks.insert(
                index,
                ProgressingBlock {
                    part_index: None,
                    kind: ProgressingBlockKind::Tool(Box::new(tool_block)),
                },
            );
        }
        self.refresh_tool_block(index)
    }

    fn push_indexed_text(&mut self, index: usize, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }

        let part_index = self.ensure_text_part(index);
        let Some(TurnPart::Text(existing)) = self.parts.get_mut(part_index) else {
            return false;
        };
        existing.push_str(text);
        true
    }

    fn ensure_text_part(&mut self, index: usize) -> usize {
        if let Some(block) = self.stream_blocks.get(&index)
            && matches!(block.kind, ProgressingBlockKind::Text)
            && let Some(part_index) = block.part_index
        {
            return part_index;
        }

        let part_index = self.parts.len();
        self.parts.push(TurnPart::Text(String::new().into()));
        self.stream_blocks.insert(
            index,
            ProgressingBlock {
                part_index: Some(part_index),
                kind: ProgressingBlockKind::Text,
            },
        );
        part_index
    }

    fn push_indexed_thinking(&mut self, index: usize, thinking: &str, kind: ThinkingKind) -> bool {
        if thinking.is_empty() {
            return false;
        }

        let part_index = self.ensure_thinking_part(index, kind);
        let Some(TurnPart::Thinking(existing)) = self.parts.get_mut(part_index) else {
            return false;
        };
        match (existing.kind, kind) {
            (ThinkingKind::Summary, ThinkingKind::Hidden) => false,
            (ThinkingKind::Hidden, ThinkingKind::Summary) => {
                existing.content = thinking.to_string();
                existing.kind = kind;
                true
            }
            _ => {
                existing.content.push_str(thinking);
                existing.kind = kind;
                true
            }
        }
    }

    fn ensure_thinking_part(&mut self, index: usize, kind: ThinkingKind) -> usize {
        if let Some(block) = self.stream_blocks.get(&index)
            && matches!(block.kind, ProgressingBlockKind::Thinking)
            && let Some(part_index) = block.part_index
        {
            return part_index;
        }

        let part_index = self.parts.len();
        self.parts.push(TurnPart::Thinking(ThinkingPart::streaming(
            String::new(),
            kind,
            self.thinking_expanded,
        )));
        self.stream_blocks.insert(
            index,
            ProgressingBlock {
                part_index: Some(part_index),
                kind: ProgressingBlockKind::Thinking,
            },
        );
        part_index
    }

    fn push_input_json_delta(&mut self, index: usize, partial_json: &str) -> bool {
        if partial_json.is_empty() {
            return false;
        }

        self.stream_blocks
            .entry(index)
            .or_insert_with(|| ProgressingBlock {
                part_index: None,
                kind: ProgressingBlockKind::Tool(Box::default()),
            });
        let Some(block) = self.stream_blocks.get_mut(&index) else {
            return false;
        };
        let ProgressingBlockKind::Tool(tool_block) = &mut block.kind else {
            return false;
        };
        tool_block.partial_json.push_str(partial_json);
        self.refresh_tool_block(index)
    }

    fn refresh_tool_block(&mut self, index: usize) -> bool {
        let Some(block) = self.stream_blocks.get(&index) else {
            return false;
        };
        let ProgressingBlockKind::Tool(tool_block) = &block.kind else {
            return false;
        };
        let Some(presentation) = tool_block.presentation.clone() else {
            return false;
        };
        if tool_block.name.is_empty() || presentation.display_kind == ToolDisplayKind::UserRequest {
            return false;
        }
        let id = tool_block.id.clone();
        let name = tool_block.name.clone();
        let partial_json = tool_block.partial_json.clone();
        let part_index = block.part_index;

        let Some(part_index) = part_index else {
            let mut tool = ToolCall::preparing(id, name, presentation);
            tool.update_partial_arguments(&partial_json);
            if !preparing_tool_has_display(&tool) {
                return false;
            }
            let part_index = self.parts.len();
            self.parts.push(TurnPart::Tool(tool));
            if let Some(block) = self.stream_blocks.get_mut(&index) {
                block.part_index = Some(part_index);
            }
            return true;
        };

        let Some(TurnPart::Tool(tool)) = self.parts.get_mut(part_index) else {
            return false;
        };
        let mut changed = false;
        if tool.id != id {
            tool.id = id;
            changed = true;
        }
        if tool.name != name {
            tool.name = name;
            changed = true;
        }
        if tool.presentation != presentation {
            tool.presentation = presentation;
            changed = true;
        }
        tool.update_partial_arguments(&partial_json) || changed
    }

    fn start_tool(&mut self, update: ToolStartedUpdate) -> bool {
        if let Some(tool) = find_preparing_tool_mut(&mut self.parts, &update.id, &update.name) {
            self.ids.track(&update.id);
            tool.start(update);
            return true;
        }

        if self.ids.has_seen(&update.id) {
            return false;
        }
        self.ids.track(&update.id);
        self.parts
            .push(TurnPart::Tool(ToolCall::from_started(update)));
        true
    }

    fn finish_tool(&mut self, finished: &FinishedTool, restoration: ToolFinishRestoration) -> bool {
        if self.ids.is_completed(&finished.id) {
            return false;
        }

        if let Some(tool) = find_tool_mut(&mut self.parts, &finished.id, &finished.name) {
            tool.finish_with_restoration(finished, restoration);
            self.ids.complete(&finished.id);
            true
        } else if finished.id.is_empty() {
            false
        } else {
            self.ids.track(&finished.id);
            let mut tool = ToolCall::from_started(ToolStartedUpdate {
                id: finished.id.clone(),
                invocation_id: Some(finished.invocation_id.clone()),
                name: finished.name.clone(),
                input: ToolInput::default(),
                presentation: finished.presentation.clone(),
            });
            tool.finish_with_restoration(finished, restoration);
            tool.status = ToolStatus::Error;
            tool.set_complete_output(
                "Tool lifecycle error: received completion without a matching start",
            );
            self.parts.push(TurnPart::Tool(tool));
            self.ids.complete(&finished.id);
            true
        }
    }

    fn finish_invalid_tool(&mut self, finished: &FinishedTool) -> bool {
        let Some(tool) = find_tool_mut(&mut self.parts, &finished.id, &finished.name) else {
            return false;
        };
        tool.finish_invalid(finished);
        self.ids.complete(&finished.id);
        true
    }

    fn remove_preparing_tool(&mut self, id: &str, name: &str) -> bool {
        let Some(index) = self.parts.iter().position(|part| {
            matches!(
                part,
                TurnPart::Tool(tool)
                    if tool.status == ToolStatus::Preparing
                        && ((!id.is_empty() && tool.id == id)
                            || (tool.id.is_empty() && tool.name == name))
            )
        }) else {
            return false;
        };
        self.parts.remove(index);
        for block in self.stream_blocks.values_mut() {
            if let Some(part_index) = block.part_index {
                if part_index == index {
                    block.part_index = None;
                } else if part_index > index {
                    block.part_index = Some(part_index - 1);
                }
            }
        }
        true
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

    fn settle_thinking(&mut self) {
        for part in &mut self.parts {
            if let TurnPart::Thinking(thinking) = part {
                thinking.settle();
            }
        }
    }

    fn take_parts(&mut self) -> Vec<TurnPart> {
        self.settle_thinking();
        self.ids.clear();
        self.stream_blocks.clear();
        let mut parts = std::mem::take(&mut self.parts)
            .into_iter()
            .filter(|part| match part {
                TurnPart::Text(text) => !text.is_empty(),
                TurnPart::Thinking(thinking) => {
                    !thinking.content.is_empty() || thinking.is_stopped()
                }
                TurnPart::Tool(tool) => tool.status != ToolStatus::Preparing,
                TurnPart::PlanReady(_)
                | TurnPart::WorkDuration(_)
                | TurnPart::Shell(_)
                | TurnPart::Checkpoint(_)
                | TurnPart::SubagentNotice(_)
                | TurnPart::BranchSummary(_) => true,
            })
            .collect::<Vec<_>>();
        for part in &mut parts {
            let TurnPart::Tool(tool) = part else {
                continue;
            };
            if tool.status == ToolStatus::Running || tool.is_provisionally_completed() {
                tool.interrupt_before_completion();
            }
        }
        parts
    }

    fn clear(&mut self) {
        self.parts.clear();
        self.ids.clear();
        self.stream_blocks.clear();

        self.thinking_expanded = false;
    }
}

#[cfg(test)]
mod tests;
