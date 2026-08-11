use std::time::Duration;

use cersei_agent::{
    FinishedTool,
    events::{HistoryCheckpointEvent, StreamEvent, ToolResultCompaction},
};
use cersei_memory::SessionProjectionSnapshot;
#[cfg(test)]
use cersei_memory::{SessionLeafTarget, SessionTranscript};
use cersei_types::{ImageSource, Message};

use crate::file_reference::MentionPicker;

use super::{
    ActiveTaskMetrics, HistoryCheckpointNotice, HistoryCheckpointState, InputMode, InputSurface,
    PlanState, PromptComposer, StatsState, SubmittedPrompt, TextEdit, ToolStartedUpdate,
    TranscriptExpansion, TranscriptState, TreeActionChoice, TreeActionChooser, TreeActionTarget,
    TreeNavigationSelection, ViewState, input_mode::InputModeState, status::StatusState,
};

#[derive(Debug)]
pub struct AppState {
    pub transcript: TranscriptState,
    pub prompt: PromptComposer,
    pub(crate) mentions: MentionPicker,
    input: InputModeState,
    pub plan: PlanState,
    tree_action: Option<TreeActionChooser>,
    tree_action_prompt_backup: Option<PromptComposer>,
    pub status: StatusState,

    pub checkpoint: HistoryCheckpointState,
    pub stats: StatsState,
    pub view: ViewState,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            transcript: TranscriptState::default(),
            prompt: PromptComposer::new(),
            mentions: MentionPicker::default(),
            input: InputModeState::new(),
            plan: PlanState::new(),
            tree_action: None,
            tree_action_prompt_backup: None,
            status: StatusState::new(),

            checkpoint: HistoryCheckpointState::default(),
            stats: StatsState::default(),
            view: ViewState::default(),
        }
    }

    pub fn for_session(session_id: &str) -> Self {
        let mut state = Self::new();
        state.plan.start_session(session_id);
        state
    }

    pub fn set_status_items(&mut self, status: Vec<cersei_tools::status_update::StatusItem>) {
        self.status.set_items(
            status,
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        );
        self.view.dirty = true;
    }

    pub fn begin_parent_agent_execution(&mut self) {
        self.status.begin_parent_execution(
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        );
        self.view.dirty = true;
    }

    pub fn end_parent_agent_execution(&mut self) {
        self.status.end_parent_execution();
        self.view.dirty = true;
    }

    pub(crate) fn active_task_metrics(&self) -> Option<ActiveTaskMetrics> {
        self.status.active_task_metrics(
            self.stats.cumulative_input_tokens,
            self.stats.cumulative_output_tokens,
        )
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.transcript.push_user(content);
        self.view.dirty = true;
    }

    pub fn push_optimistic_user(
        &mut self,
        command_id: impl Into<String>,
        content: impl Into<String>,
    ) {
        self.transcript.push_optimistic_user(command_id, content);
        self.view.dirty = true;
    }

    pub fn promote_optimistic_user(&mut self, command_id: &str) -> bool {
        let changed = self.transcript.promote_optimistic_user(command_id);
        if changed {
            self.view.dirty = true;
        }
        changed
    }

    pub fn discard_optimistic_user(&mut self, command_id: &str) -> bool {
        let changed = self.transcript.discard_optimistic_user(command_id);
        if changed {
            self.view.dirty = true;
        }
        changed
    }

    pub fn push_system(&mut self, content: impl Into<String>) {
        self.transcript.push_system(content);
        self.view.dirty = true;
    }

    pub(crate) fn push_subagent_completion(
        &mut self,
        completion: cersei_types::PromptCommandSubagentCompletion,
    ) {
        self.transcript.push_subagent_completion(completion);
        self.view.dirty = true;
    }

    pub(crate) fn update_live_subagent(
        &mut self,
        parent_tool_call_id: Option<&str>,
        output: &str,
        run: &cersei_types::SubagentRunPresentation,
        animation_owner: super::SubagentAnimationOwner,
    ) -> super::transcript_state::LiveSubagentUpdate {
        let update =
            self.transcript
                .update_live_subagent(parent_tool_call_id, output, run, animation_owner);
        if update.changed {
            self.view.dirty = true;
        }
        update
    }

    pub fn push_shell_transcript(
        &mut self,
        command: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
    ) {
        self.transcript
            .push_shell(command, output, is_error, duration_ms);
        self.scroll_to_bottom();
        self.view.dirty = true;
    }

    pub fn begin_stream(&mut self) {
        self.view.begin_stream();
        self.scroll_to_bottom();
    }

    pub fn apply_stream_event(&mut self, event: &StreamEvent) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        if self.transcript.apply_stream_event(event) {
            self.view.dirty = true;
        }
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

    pub(crate) fn finish_tool_with_artifact_root(
        &mut self,
        tool: &FinishedTool,
        artifact_root: Option<&std::path::Path>,
    ) {
        if !self.view.is_streaming {
            self.begin_stream();
        }
        if self
            .transcript
            .finish_tool_with_artifact_root(tool, artifact_root)
        {
            self.view.dirty = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_tool(&mut self, tool: &FinishedTool) {
        self.finish_tool_with_artifact_root(tool, None);
    }

    pub(crate) fn update_tool_progress(&mut self, id: &str, text: &str) {
        if self.transcript.update_tool_progress(id, text) {
            self.view.dirty = true;
        }
    }

    pub(crate) fn append_tool_output(&mut self, id: &str, text: &str) {
        if self.transcript.append_tool_output(id, text) {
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

    pub(crate) fn clear_active_user_requests(&mut self) -> bool {
        let cleared = self.transcript.clear_active_user_requests();
        if cleared {
            self.clear_input();
        }
        cleared
    }

    pub fn apply_history_checkpoint(&mut self, event: &HistoryCheckpointEvent) {
        if !self.checkpoint.apply(event) {
            return;
        }
        if event.trigger == cersei_memory::SessionCompactionTrigger::Automatic {
            self.view.dirty = true;
            return;
        }

        let notice = HistoryCheckpointNotice::from_event(event);
        self.transcript.upsert_history_checkpoint(notice.clone());
        self.scroll_to_bottom();
        self.view.set_status(format!(
            "{} context compression {}",
            notice.trigger_label(),
            notice.phase_label()
        ));
        self.view.dirty = true;
    }

    pub fn commit_assistant(&mut self) -> bool {
        if !self.transcript.commit_assistant() {
            self.view.finish_stream("Ready");
            return false;
        }

        self.stats.record_assistant_turn();
        self.view.finish_stream("Ready");
        true
    }

    pub fn fail_stream(&mut self, message: impl Into<String>) {
        self.commit_assistant();
        self.push_system(format!("Error: {}", message.into()));
        self.view.finish_stream("Error");
    }

    pub fn cancel_stream(&mut self) {
        let cleared_user_request = self.clear_active_user_requests();
        if self.view.is_streaming {
            self.view.mark_cancelling_stream();
        } else if cleared_user_request {
            self.view.finish_stream("Operation aborted");
        } else {
            self.view.finish_stream("Ready");
        }
    }

    pub fn abort_stream(&mut self) {
        self.clear_active_user_requests();
        self.commit_assistant();
        self.view.finish_stream("Operation aborted");
    }

    pub fn finish_prompt_only_stream_rewind(&mut self, prompt: &str) {
        self.transcript.rewind_unpersisted_user_turn(prompt);
        self.view.finish_stream("Stream rewound");
        self.scroll_to_bottom();
    }

    pub fn replace_history(&mut self, messages: &[Message]) {
        self.transcript.replace_history(messages);
        self.status = StatusState::from_messages(messages);
        let usage = cersei_agent::persisted_usage_from_messages(messages);
        self.stats.update_cumulative_usage_from_usage(&usage);
        self.stats.replace_transcript_counts(
            self.transcript.assistant_turn_count(),
            self.transcript.tool_count(),
        );
        self.view.finish_stream("Ready");
        self.scroll_to_bottom();
    }

    #[cfg(test)]
    pub fn replace_history_transcript(
        &mut self,
        transcript: &SessionTranscript,
    ) -> cersei_types::Result<Vec<Message>> {
        self.replace_history_transcript_target(transcript, &SessionLeafTarget::Default)
    }

    #[cfg(test)]
    pub fn replace_history_transcript_at(
        &mut self,
        transcript: &SessionTranscript,
        leaf_id: &str,
    ) -> cersei_types::Result<Vec<Message>> {
        self.replace_history_transcript_target(
            transcript,
            &SessionLeafTarget::Entry(leaf_id.to_string()),
        )
    }

    #[cfg(test)]
    pub fn replace_history_transcript_target(
        &mut self,
        transcript: &SessionTranscript,
        target: &SessionLeafTarget,
    ) -> cersei_types::Result<Vec<Message>> {
        let messages = transcript.active_model_messages(target)?;
        self.transcript
            .replace_history_transcript_target(transcript, target)?;
        self.status = StatusState::from_messages(&messages);
        let usage = cersei_agent::persisted_usage_from_messages(&messages);
        self.stats.update_cumulative_usage_from_usage(&usage);
        self.stats.replace_transcript_counts(
            self.transcript.assistant_turn_count(),
            self.transcript.tool_count(),
        );
        self.view.finish_stream("Ready");
        self.scroll_to_bottom();
        Ok(messages)
    }

    pub fn replace_history_projection(&mut self, projection: &SessionProjectionSnapshot) {
        self.transcript
            .replace_history_display_items(&projection.session_id, &projection.display_items);
        self.finish_projection_restore(projection);
    }

    pub fn replace_history_projection_with_artifact_root(
        &mut self,
        projection: &SessionProjectionSnapshot,
        artifact_root: &std::path::Path,
        plan_root: &std::path::Path,
    ) {
        self.transcript
            .replace_history_display_items_with_artifact_root(
                &projection.session_id,
                &projection.display_items,
                artifact_root,
                plan_root,
            );
        self.finish_projection_restore(projection);
    }

    fn finish_projection_restore(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_model_state(projection, true);
        self.view.finish_stream("Ready");
        self.scroll_to_bottom();
    }

    pub fn apply_live_history_projection(&mut self, projection: &SessionProjectionSnapshot) {
        self.apply_projection_model_state(projection, false);
        self.view.dirty = true;
    }

    fn apply_projection_model_state(
        &mut self,
        projection: &SessionProjectionSnapshot,
        history_replaced: bool,
    ) {
        let status_items =
            cersei_tools::status_update::latest_status_from_messages(&projection.model_messages)
                .map(|snapshot| snapshot.items);
        self.stats
            .update_cumulative_usage_from_usage(&projection.cumulative_usage);
        if history_replaced {
            self.status = StatusState::from_items(status_items.unwrap_or_default());
        } else if let Some(status_items) = status_items {
            self.status.set_items(
                status_items,
                self.stats.cumulative_input_tokens,
                self.stats.cumulative_output_tokens,
            );
        }

        if history_replaced || !self.view.is_streaming {
            self.stats.reset_context_estimate();
        }
        self.stats.replace_transcript_counts(
            projection.transcript_counts.assistant_turns,
            projection.transcript_counts.tool_results,
        );
        self.checkpoint.restore(projection);
        if let Some(notice) = self.checkpoint.latest().cloned()
            && notice.trigger != cersei_memory::SessionCompactionTrigger::Automatic
            && (!history_replaced || notice.phase != cersei_agent::HistoryCheckpointPhase::Applied)
        {
            self.transcript.upsert_history_checkpoint(notice);
        }
    }

    pub fn begin_tree_navigation(&mut self) {
        self.view.begin_tree_navigation();
        self.scroll_to_bottom();
    }

    pub fn restore_prompt_submission(&mut self, submitted: &SubmittedPrompt) -> bool {
        if !self.prompt.restore_submission(submitted) {
            return false;
        }
        self.mentions.close();
        self.view.dirty = true;
        true
    }

    pub fn restore_prompt_text(&mut self, text: &str) {
        self.prompt.replace_text(text);
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn start_tree_action(&mut self, target: TreeActionTarget) {
        if self.tree_action.is_none() {
            self.tree_action_prompt_backup = Some(self.prompt.clone());
        }
        self.prompt.clear();
        self.mentions.close();
        self.tree_action = Some(TreeActionChooser::new(target));
        self.view.dirty = true;
    }

    pub const fn pending_tree_action(&self) -> Option<&TreeActionChooser> {
        self.tree_action.as_ref()
    }

    pub fn pending_tree_action_mut(&mut self) -> Option<&mut TreeActionChooser> {
        self.tree_action.as_mut()
    }

    pub fn cancel_tree_action(&mut self) {
        self.tree_action = None;
        if let Some(prompt) = self.tree_action_prompt_backup.take() {
            self.prompt = prompt;
        }
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn finish_tree_action_navigation(&mut self) -> Option<TreeNavigationSelection> {
        let chooser = self.tree_action.take()?;
        let custom_prompt = chooser
            .selected_is_custom_summary()
            .then(|| self.prompt.text());
        self.clear_tree_action_prompt_after_accept();
        Some(chooser.navigation_selection(custom_prompt))
    }

    pub fn finish_tree_action_fork(&mut self) -> Option<TreeActionTarget> {
        let chooser = self.tree_action.take()?;
        self.clear_tree_action_prompt_after_accept();
        Some(chooser.into_target())
    }

    pub fn selected_tree_action(&self) -> Option<TreeActionChoice> {
        self.tree_action
            .as_ref()
            .map(TreeActionChooser::selected_action)
    }

    fn clear_tree_action_prompt_after_accept(&mut self) {
        self.tree_action_prompt_backup = None;
        self.prompt.clear();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn input_is_empty(&self) -> bool {
        self.prompt.is_empty()
    }

    pub const fn input_mode(&self) -> InputMode {
        self.input.mode()
    }

    pub(crate) fn input_surface(&self) -> InputSurface {
        self.view.input_surface(
            &self.plan,
            &self.transcript,
            self.input_is_empty(),
            self.tree_action.as_ref(),
        )
    }

    pub const fn is_shell_mode(&self) -> bool {
        self.input.is_shell()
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

    pub fn enter_shell_mode(&mut self) {
        if self.input.enter_shell() {
            self.clear_input();
        }
    }

    pub fn exit_shell_mode(&mut self) {
        if self.input.exit_shell() {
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

    pub(crate) fn move_prompt_cursor_visual(&mut self, offset: usize, preferred_column: usize) {
        self.prompt.move_cursor_visual(offset, preferred_column);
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
    pub fn insert_image(&mut self, source: ImageSource) -> String {
        let placeholder = self.prompt.insert_image(source);
        self.view.dirty = true;
        placeholder
    }

    pub fn clear_input(&mut self) {
        self.prompt.clear();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn prepare_input_submission(&self) -> Option<SubmittedPrompt> {
        self.prompt.prepare_submission()
    }

    pub fn commit_input_submission(&mut self, submitted: &SubmittedPrompt) {
        self.prompt.commit_submission(submitted);
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn submit_input(&mut self) -> Option<SubmittedPrompt> {
        let submitted = self.prepare_input_submission()?;
        self.commit_input_submission(&submitted);
        Some(submitted)
    }

    pub fn history_previous(&mut self) {
        self.prompt.history_previous();
        self.mentions.close();
        self.view.dirty = true;
    }

    pub fn history_next(&mut self) {
        self.prompt.history_next();
        self.mentions.close();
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

    pub fn transcript_scroll_offset(&self) -> usize {
        self.transcript.transcript_scroll_offset()
    }

    pub fn transcript_scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> usize {
        self.transcript
            .transcript_scroll_offset_for_dimensions(content_height, viewport_height)
    }

    pub fn is_sticky_bottom(&self) -> bool {
        self.transcript.is_sticky_bottom()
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
