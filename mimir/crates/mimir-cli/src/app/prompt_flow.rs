use crate::app::events::AppEvent;
use crate::commands::{
    AcceptedCommand, CommandOutcome, SessionCommand, TuiCommand, init_run_input,
};
use crate::state::{InputMode, SubmittedPrompt, TextPart};

use crate::session::ThinkingEffort;

use super::{AgentTurnInterruption, App};

impl App {
    pub(super) async fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.pending_compression.is_some() {
            self.state.restore_prompt_submission(&prompt);
            return;
        }

        if self.pending_transition.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.transition_pending();
            return;
        }
        if !self.prompt_images_supported(&prompt) {
            return;
        }

        if let Some(command) = self
            .controller()
            .command_snapshot()
            .expect("attached TUI session is active")
            .accept(prompt.text())
        {
            match command {
                Ok(command) => self.execute_accepted_command(command, Some(prompt)).await,
                Err(error) => {
                    self.state.push_system(error.to_string());
                }
            }
            return;
        }

        if self.controller().is_busy() {
            self.enqueue_realtime_follow_up(prompt);
        } else {
            self.start_agent_prompt(prompt);
        }
    }
    pub(super) fn prompt_images_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        let Some(connection) = self.session.connection.as_ref() else {
            return true;
        };
        if connection.model_supports_image_input() {
            return true;
        }

        let message = format!(
            "Model {} does not support image inputs. Remove images or switch models.",
            connection.display_label()
        );
        self.state.push_system(message);
        false
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: SubmittedPrompt) {
        // A missing or broken plan file is reported; the prompt still runs,
        // and the next proposal replaces the file.
        if self.should_reload_plan_before_prompt() {
            self.reload_current_plan();
        }
        let input = prompt.into_agent_input();
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: mimir_agent::RunInput) -> bool {
        self.start_agent_input_with_user_echo(input, true)
    }

    fn start_agent_input_with_user_echo(
        &mut self,
        input: mimir_agent::RunInput,
        echo_user: bool,
    ) -> bool {
        self.clear_stream_control();
        if echo_user {
            let prompt = TextPart::new(
                input.visible_text(),
                input.selected_mention_ranges().cloned(),
            );
            self.state.push_user(prompt.clone());
            self.pending_turn_input_echo = Some(prompt);
        }
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            return false;
        }
        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state.fail_stream(error);
                return false;
            }
        };
        lease.spawn(input, None, None);
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        if self.state.is_plan_mode() {
            self.state.plan.mark_proposal_pending();
        }
        self.state.begin_parent_agent_execution();
        self.state.begin_stream();
        true
    }

    pub(super) fn enqueue_realtime_follow_up(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        let input = prompt.into_agent_input();
        let controller = self.controller().clone();
        tokio::spawn(async move {
            if let Err(error) = controller
                .submit(input, crate::runtime::controller::InputDelivery::Realtime)
                .await
            {
                controller.display(format!("Follow-up not saved: {error}"));
            }
        });
    }

    pub(super) fn handle_follow_up_accepted(
        &mut self,
        input: &mimir_agent::RunInput,
        steered: bool,
    ) {
        let text = TextPart::new(
            input.visible_text(),
            input.selected_mention_ranges().cloned(),
        );
        if steered {
            let id = input.prompt_command_id().expect("accepted input has an id");
            if !self.applied_steering_before_receipt.remove(id) {
                self.state.push_optimistic_user(id, text);
            }
        } else {
            if self.session.stream_kind == Some(crate::session::ActiveStreamKind::AgentTurn) {
                self.active_agent_turn_interruption = AgentTurnInterruption::LiveSteering;
                self.state.clear_active_user_requests();
                self.state.view.clear_model_retry();
            }
            self.state.push_optimistic_user(
                input
                    .prompt_command_id()
                    .expect("accepted input has an id")
                    .to_string(),
                text,
            );
        }
    }

    pub(super) fn handle_steering_applied(&mut self, command_id: Option<&str>, visible_text: &str) {
        let Some(id) = command_id else {
            return;
        };
        // This event follows the preceding model/tool work and durable history insertion.
        if self.state.transcript.commit_assistant() {
            self.state.stats.record_assistant_turn();
        }
        if !self.state.promote_optimistic_user(id) {
            self.state.push_user(visible_text);
            self.applied_steering_before_receipt.insert(id.to_string());
        }
    }

    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        for id in self.controller().cancel_queued_inputs() {
            self.state.discard_optimistic_user(&id);
        }
        if let Err(error) = self.controller().flush_cancelled_requests().await {
            self.state.push_system(error);
        }
    }

    pub(super) fn refresh_subagent_waiting(&mut self) {
        let eligible = self.subagent_wait_eligible
            && self.session.stream_kind.is_none()
            && self.controller().is_busy()
            && self.session.runtime_state.is_some()
            && self.pending_transition.is_none()
            && self.pending_compression.is_none()
            && !self.stream_control_blocks_idle_work()
            && !self.controller().has_queued_inputs()
            && self
                .goal_record()
                .is_none_or(|record| record.phase == mimir_types::GoalPhase::Active)
            && !self.state.plan.lifecycle().is_some_and(|lifecycle| {
                lifecycle.status == mimir_memory::PlanLifecycleStatus::ReviewPending
            });
        let remaining = if eligible {
            self.subagents
                .snapshots()
                .iter()
                .filter(|worker| worker.background && !worker.status.is_terminal())
                .count()
        } else {
            0
        };
        self.state.transcript.set_subagent_waiting(remaining);
    }

    pub(super) fn handle_subagent_completed(&mut self, run_id: &str) {
        if !self.subagents.completion_is_pending(run_id) {
            return;
        }
        let Ok(Some(outcome)) = self.subagents.outcome(run_id) else {
            return;
        };

        let Some(completion) = crate::subagents::runs::completion_context(
            &outcome,
            crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
        ) else {
            return;
        };
        self.state
            .transcript
            .record_subagent_completion(completion, false);
        self.state.request_redraw();
    }

    fn should_reload_plan_before_prompt(&self) -> bool {
        self.session.runtime_state.is_some()
            && self.state.is_plan_mode()
            && self.state.plan.tracked_artifact().is_some()
            && !self.state.plan.is_implementing()
    }

    pub(super) fn handle_compression_finished(
        &mut self,
        request_id: &str,
        session_id: &str,
        result: Result<mimir_agent::HistoryCompressionOutcome, String>,
    ) {
        let settles_pending = matches!(
            self.pending_compression.as_ref(),
            Some(pending)
                if pending.completion.id() == request_id && pending.session_id == session_id
        );
        if settles_pending {
            self.pending_compression = None;
        }
        if session_id != self.session.config.id {
            return;
        }
        // State updates while the session was busy compressing marked it as
        // streaming. Compression, cancelled or not, ends with this update
        // instead of a finished run, so nothing else clears the indicator.
        if self.pending_compression.is_none() && !self.controller().is_busy() {
            self.state.view.finish_stream();
        }
        if !settles_pending {
            return;
        }
        match result {
            // Projection and checkpoint events own the visible completion notice.
            Ok(_) => {}
            Err(error) => {
                self.state
                    .push_system(format!("Error compressing context: {error}"));
            }
        }
    }

    pub(super) async fn execute_accepted_command(
        &mut self,
        command: AcceptedCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        if !command.is_available(self.tui_commands_busy()) {
            self.state.push_system(
                "This command requires an idle session. Finish or cancel the active task first.",
            );
            return;
        }

        self.sync_tui_input();
        if !command.is_native() {
            let controller = self.controller().clone();
            let session = std::sync::Arc::downgrade(&controller);
            let token = controller.command_token();
            let id = mimir_memory::new_session_id();
            self.pending_human_commands
                .insert(id.clone(), token.clone().drop_guard());
            let sender = self.events.sender();
            tokio::spawn(async move {
                let result = controller
                    .execute_human_command(command, &token, None)
                    .await;
                let _ = sender.send(super::Event::App(AppEvent::HumanCommandFinished {
                    id,
                    session,
                    result,
                }));
            });
            return;
        }

        match command.dispatch().await {
            Ok(CommandOutcome::Native(command)) => {
                self.execute_tui_command(command, prompt).await;
            }
            Ok(CommandOutcome::Display(message)) | Err(message) => {
                self.state.push_system(message);
            }
            Ok(CommandOutcome::Handled) => {}
            Ok(CommandOutcome::Submit { .. }) => {
                self.state
                    .push_system("Native command returned a guest submission");
            }
        }
    }

    pub(super) fn finish_human_command(
        &mut self,
        id: &str,
        session: &std::sync::Weak<crate::runtime::controller::SessionController>,
        result: Result<crate::runtime::controller::CommandCompletion, String>,
    ) {
        use crate::runtime::controller::CommandCompletion;
        let Some(guard) = self.pending_human_commands.remove(id) else {
            return;
        };
        drop(guard);
        if !session
            .upgrade()
            .is_some_and(|session| std::sync::Arc::ptr_eq(&session, self.controller()))
        {
            return;
        }
        match result {
            Ok(CommandCompletion::Handled | CommandCompletion::Submitted { .. }) => {}
            Ok(CommandCompletion::Display(message)) | Err(message) => {
                self.state.push_system(message);
            }
        }
    }

    pub(super) async fn execute_tui_command(
        &mut self,
        command: TuiCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            TuiCommand::Model => self.open_model_settings(),
            TuiCommand::Settings => self.open_settings(),
            TuiCommand::Session(command) => self.execute_session_command(command, prompt).await,
            TuiCommand::New => self.events.send(AppEvent::NewSession),
            TuiCommand::Sessions => self.open_sessions(),
            TuiCommand::Agents => self.open_agents(),
            TuiCommand::Tree => self.events.send(AppEvent::OpenTree),

            TuiCommand::Stats => self.open_stats(),
            TuiCommand::Extensions => self.open_extensions(),
            TuiCommand::Mcp(command) => self.run_mcp_command(command),
            TuiCommand::Ps => self.show_retained_terminals(),
            TuiCommand::Warnings => self.toggle_warnings(),
            TuiCommand::Effort(effort) => {
                self.handle_thinking_effort_command(effort.as_deref().unwrap_or_default());
            }
            TuiCommand::Quit => self.events.send(AppEvent::Quit),
        }
    }

    pub(super) async fn execute_session_command(
        &mut self,
        command: SessionCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        let input = match (&command, prompt) {
            (SessionCommand::Goal(command), Some(prompt)) => command
                .start_objective()
                .and_then(|objective| prompt.lower_command_argument(objective, ""))
                .map_or_else(
                    || mimir_agent::RunInput::new(""),
                    SubmittedPrompt::into_agent_input,
                ),
            (SessionCommand::Init { focus: Some(focus) }, Some(prompt)) => {
                let template = init_run_input(Some(focus));
                let prefix = template
                    .visible_text()
                    .strip_suffix(focus)
                    .expect("init template ends with user focus");
                prompt
                    .lower_command_argument(focus, prefix)
                    .expect("parsed init focus is the submitted prompt suffix")
                    .into_agent_input()
            }
            (SessionCommand::Plan { task: Some(task) }, Some(prompt)) => prompt
                .lower_command_argument(task, "")
                .expect("parsed plan task is the submitted prompt suffix")
                .into_agent_input(),
            (_, Some(prompt)) => prompt.into_agent_input(),
            (_, None) => mimir_agent::RunInput::new(""),
        };
        let action = crate::runtime::controller::lower_session_command(command, input);
        let result = self.controller().execute_session_action(action).await;
        match result {
            Ok(crate::runtime::controller::SessionCommandCompletion::Reloaded(message)) => {
                self.state.push_system(message);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::CompressionStarted {
                completion,
                cancellation,
            }) => {
                self.pending_compression = Some(super::PendingCompression {
                    completion,
                    session_id: self.session.config.id.clone(),
                    cancellation,
                    started_at: std::time::Instant::now(),
                });
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::Goal {
                record,
                request_id,
                show,
            }) => {
                if request_id.is_some() {
                    self.close_goal_view();
                    self.state.set_input_mode(InputMode::Chat);
                    self.state.set_status_items(Vec::new());
                } else if let Some(record) = record {
                    if show {
                        self.open_goal_view(record);
                    } else {
                        self.state.push_system(crate::goal::render(&record));
                    }
                } else {
                    self.state.push_system("No goal exists in this session.");
                }
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::ModeChanged(mode)) => {
                self.present_session_mode(mode);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::Submitted {
                mode,
                input,
                ..
            }) => {
                self.present_session_mode(mode);
                self.present_submitted_input(&input, true);
            }
            Ok(crate::runtime::controller::SessionCommandCompletion::NoAgent { mode, input }) => {
                if let Some(mode) = mode {
                    self.present_session_mode(mode);
                }
                if let Some(input) = input.as_ref() {
                    self.present_submitted_input(input, false);
                }
                self.state
                    .push_system("No agent is connected yet. Type / and choose /model.");
            }
            Err(error) => {
                self.state.push_system(error);
            }
        }
    }

    fn present_session_mode(&mut self, mode: mimir_agent::SessionMode) {
        match mode {
            mimir_agent::SessionMode::Plan => {
                self.state.set_input_mode(InputMode::Plan);
                if !self.state.plan.review_is_pending() {
                    self.state.plan.begin_planning();
                }
            }
            mimir_agent::SessionMode::Build => {
                self.state.set_input_mode(InputMode::Chat);
                self.state.plan.finish_planning();
            }
        }
    }

    fn present_submitted_input(&mut self, input: &mimir_agent::RunInput, streaming: bool) {
        self.clear_stream_control();
        let prompt = TextPart::new(
            input.visible_text(),
            input.selected_mention_ranges().cloned(),
        );
        self.state.push_user(prompt.clone());
        self.pending_turn_input_echo = Some(prompt);
        if !streaming {
            return;
        }
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        if self.state.is_plan_mode() {
            self.state.plan.mark_proposal_pending();
        }
        self.state.begin_parent_agent_execution();
        self.state.begin_stream();
    }

    fn handle_thinking_effort_command(&mut self, effort: &str) {
        let effort = effort.trim();
        if effort.is_empty() {
            self.cycle_thinking_effort_from_command();
            return;
        }

        let Some(requested) = ThinkingEffort::parse(effort) else {
            let message =
                "Unknown thinking effort. Use off, minimal, low, medium, high, xhigh, or max.";
            self.state.push_system(message);
            return;
        };

        self.set_thinking_effort_from_command(requested);
    }

    fn cycle_thinking_effort_from_command(&mut self) {
        let Some(effort) = self.next_thinking_effort_for_current_model() else {
            self.state
                .push_system("This model has no declared reasoning controls.");
            return;
        };
        self.set_thinking_effort_from_command(effort);
    }

    fn set_thinking_effort_from_command(&mut self, requested: ThinkingEffort) {
        let Some(effort) = self.clamp_thinking_effort_for_current_model(requested) else {
            self.state
                .push_system("This model has no declared reasoning controls.");
            return;
        };
        let message = thinking_effort_command_message(requested, effort);
        self.set_thinking_effort(effort, Some(message));
    }

    fn next_thinking_effort_for_current_model(&self) -> Option<ThinkingEffort> {
        let current = self.session.config.thinking_effort;
        let Some(connection) = self.session.connection.as_ref() else {
            return Some(current.next());
        };
        current.next_for_model(
            connection.thinking_toggle(),
            connection.thinking_level_map(),
        )
    }

    fn clamp_thinking_effort_for_current_model(
        &self,
        effort: ThinkingEffort,
    ) -> Option<ThinkingEffort> {
        let Some(connection) = self.session.connection.as_ref() else {
            return Some(effort);
        };
        effort.clamp_to(&ThinkingEffort::supported_for_model(
            connection.thinking_toggle(),
            connection.thinking_level_map(),
        ))
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        if self.transition_pending() {
            return;
        }
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.configure_mode_in_background();
        match mode {
            InputMode::Plan => self.state.plan.begin_planning(),
            InputMode::Chat | InputMode::Shell => self.state.plan.finish_planning(),
        }
    }

    fn configure_mode_in_background(&mut self) {
        self.configure_in_background(
            crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            },
            "Ready".to_string(),
            false,
        );
    }

    pub(super) async fn set_input_mode(&mut self, mode: InputMode) {
        self.state.set_input_mode(mode);
        self.sync_agent_mode().await;
    }

    pub(super) async fn sync_agent_mode(&mut self) {
        if let Err(error) = self
            .controller()
            .configure(crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            })
            .await
        {
            self.state.push_system(error);
        }
    }

    pub(super) fn session_mode(&self) -> mimir_agent::SessionMode {
        if self.state.is_plan_mode() {
            mimir_agent::SessionMode::Plan
        } else {
            mimir_agent::SessionMode::Build
        }
    }
}

#[cfg(test)]
fn init_prompt_text(focus: &str) -> String {
    init_run_input((!focus.trim().is_empty()).then_some(focus))
        .visible_text()
        .to_string()
}

fn thinking_effort_command_message(requested: ThinkingEffort, effective: ThinkingEffort) -> String {
    if requested == effective {
        return format!("Thinking effort switched to {}", effective.as_str());
    }
    format!(
        "Thinking effort switched to {} (mapped from {})",
        effective.as_str(),
        requested.as_str()
    )
}

#[cfg(test)]
mod tests {
    use super::init_prompt_text;

    #[test]
    fn init_prompt_adds_trimmed_focus_to_project_guidelines() {
        let prompt = init_prompt_text("  api docs  ");

        assert!(prompt.starts_with("## [INIT] Project Guidelines"));
        assert!(prompt.ends_with("## User Focus\napi docs"));
    }
}
