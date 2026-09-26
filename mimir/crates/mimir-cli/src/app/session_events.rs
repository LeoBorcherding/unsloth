use crate::runtime::controller::{PromptError, PromptOutcome, SessionUpdate};
use tokio::sync::broadcast::error::{RecvError, TryRecvError};

use super::App;

impl App {
    pub(super) fn reconcile_live_session(&mut self) {
        self.session = self.controller().presentation().as_ref().clone();
        self.refresh_startup_splash_integrations();
        self.sync_input_mode_to_session_mode(self.session.mode);
        self.refresh_status_from_session();
        if self.controller().is_busy() {
            self.state.view.begin_stream();
            if let Some(request) = self
                .session
                .runtime_state
                .as_ref()
                .and_then(mimir_tools::ToolRuntimeState::pending_user_request)
            {
                self.state.transcript.restore_user_request(&request);
            }
        }
    }

    pub(super) async fn handle_session_update(
        &mut self,
        update: Result<(Option<String>, SessionUpdate), RecvError>,
    ) {
        self.apply_session_update(update).await;
        let started = std::time::Instant::now();
        for _ in 1..64 {
            if started.elapsed() >= std::time::Duration::from_millis(2) {
                break;
            }
            match self.updates.try_recv() {
                Ok(update) => self.apply_session_update(Ok(update)).await,
                Err(TryRecvError::Lagged(count)) => {
                    self.apply_session_update(Err(RecvError::Lagged(count)))
                        .await;
                }
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the session update match keeps frontend event ordering explicit"
    )]
    pub(super) async fn apply_session_update(
        &mut self,
        update: Result<(Option<String>, SessionUpdate), RecvError>,
    ) {
        let (request_id, update) = match update {
            Ok(update) => update,
            Err(RecvError::Lagged(_)) => {
                match self.controller().delivery_snapshot().await {
                    Ok((projection, receiver)) => {
                        self.updates = receiver;
                        self.session = self.controller().presentation().as_ref().clone();
                        self.refresh_startup_splash_integrations();
                        self.pending_turn_input_echo = None;
                        self.apply_session_projection(&projection);
                        self.reconcile_delivery_checkpoint(&self.updates.checkpoint());
                    }
                    Err(error) => self.state.push_system(error),
                }
                return;
            }
            Err(RecvError::Closed) => {
                self.state.fail_stream("Session controller stopped");
                return;
            }
        };
        match update {
            SessionUpdate::Checkpoint(cut) => {
                match self.controller().projection_at(cut.target.clone()).await {
                    Ok(projection) => {
                        self.pending_turn_input_echo = None;
                        self.state.view.finish_stream();
                        self.apply_session_projection(&projection);
                        self.reconcile_delivery_checkpoint(&cut);
                    }
                    Err(error) => self.state.push_system(error),
                }
            }
            SessionUpdate::State => {
                self.reconcile_live_session();
                self.state.request_redraw();
            }
            SessionUpdate::FollowUpAccepted { input, steered } => {
                self.handle_follow_up_accepted(&input, steered);
            }
            SessionUpdate::Started(input) => {
                self.last_committed_message = None;
                let continuing = self.active_agent_turn_interruption
                    == super::AgentTurnInterruption::LiveSteering;
                let started_at = self.state.view.stream_started_at;
                self.active_agent_turn_interruption = super::AgentTurnInterruption::None;
                let promoted = input
                    .prompt_command_id()
                    .is_some_and(|id| self.state.promote_optimistic_user(id));
                let automatic = input.has_boundary_updates();
                self.state.transcript.set_subagent_waiting(0);
                for completion in input.subagent_completions() {
                    self.state.push_subagent_completion(completion.clone());
                }
                // A goal resume or other hidden continuation has no user text to echo.
                if !automatic
                    && !input.visible_text().trim().is_empty()
                    && self.pending_turn_input_echo.is_none()
                {
                    let text = crate::state::TextPart::new(
                        input.visible_text(),
                        input.selected_mention_ranges().cloned(),
                    );
                    if !promoted {
                        self.state.push_user(text.clone());
                    }
                    self.pending_turn_input_echo = Some(text);
                }
                let cancelling = self.state.view.is_cancelling_stream();
                self.state.begin_parent_agent_execution();
                if automatic {
                    self.state.view.begin_stream();
                } else {
                    self.state.begin_stream();
                }
                if continuing {
                    self.state.view.stream_started_at = started_at;
                }
                if cancelling {
                    self.state.cancel_stream();
                }
            }
            SessionUpdate::Event { event, kind, plan } => {
                if let mimir_agent::events::SessionEvent::Run(
                    mimir_agent::RunEvent::MessageCommitted { entry_id },
                ) = event.as_ref()
                {
                    self.last_committed_message =
                        Some((self.session.config.id.clone(), entry_id.clone()));
                }
                if matches!(event.as_ref(), mimir_agent::events::SessionEvent::Run(
                    mimir_agent::RunEvent::Complete(output)) if output.goal_completion.is_some())
                    && let Some((session_id, entry_id)) = self.last_committed_message.take()
                    && session_id == self.session.config.id
                {
                    // Only a held answer has acceptance at its committed-message boundary.
                    // Retained answers keep the live transcript: their last message precedes
                    // tool admission/results, so projecting it would erase finished cards.
                    match self
                        .controller()
                        .projection_at(mimir_memory::SessionLeafTarget::entry(entry_id))
                        .await
                    {
                        Ok(projection) => {
                            let held_answer_is_committed =
                                projection.goal.as_ref().is_some_and(|goal| {
                                    goal.phase == mimir_types::GoalPhase::Complete
                                        && matches!(
                                            goal.proposal
                                                .as_ref()
                                                .and_then(|proposal| proposal.deliverable.as_ref()),
                                            Some(mimir_types::GoalDeliverable::FinalAnswer { .. })
                                        )
                                });
                            if held_answer_is_committed {
                                self.apply_session_projection(&projection);
                            }
                        }
                        Err(error) => self.state.push_system(error),
                    }
                }
                if self.pending_shell_command.is_some()
                    && let mimir_agent::events::SessionEvent::Tool(
                        mimir_agent::events::ToolEvent::OutputDelta(delta),
                    ) = event.as_ref()
                    && delta.tool_call_id.starts_with("user-")
                {
                    self.state.transcript.append_live_shell_output(&delta.bytes);
                    self.state.request_redraw();
                    return;
                }
                if matches!(event.as_ref(), mimir_agent::events::SessionEvent::Tool(
                    mimir_agent::events::ToolEvent::Finished(tool)) if tool.name == mimir_tools::tool_names::ASK_USER)
                    && self
                        .session
                        .runtime_state
                        .as_ref()
                        .and_then(mimir_tools::ToolRuntimeState::pending_user_request)
                        .is_none()
                {
                    self.state.transcript.settle_restored_question();
                }
                self.handle_agent_event_for_stream(Some(kind), Some(event.as_ref().clone()), plan);
            }
            SessionUpdate::ShellFinished(result) => {
                if let Some(id) = request_id.as_deref() {
                    self.handle_shell_command_finished(id, result.as_ref().clone());
                }
            }
            SessionUpdate::CompressionFinished(result) => {
                if let Some(id) = request_id.as_deref() {
                    self.handle_compression_finished(id, &self.session.config.id.clone(), result);
                }
            }
            SessionUpdate::Finished(result) => {
                self.finish_session_request(request_id.as_deref(), result);
            }
            SessionUpdate::PlanChanged(lifecycle) => {
                self.apply_plan_lifecycle_state(lifecycle);
            }
            SessionUpdate::SubagentCompletion(completion) => {
                self.state
                    .push_subagent_completion(completion.as_ref().clone());
            }
            SessionUpdate::Display(message) => self.state.push_system(message),
            SessionUpdate::Goal(record) => {
                if let Some(record) = record {
                    self.open_goal_view(record);
                } else {
                    self.state.push_system("No goal exists in this session.");
                }
            }
            SessionUpdate::ContextWindow(window) => self.state.stats.context_window = window,
            SessionUpdate::WorkerCompleted(run_id) => {
                self.handle_subagent_completed(&run_id);
                self.refresh_agents_overlay();
                self.refresh_subagent_waiting();
            }
            SessionUpdate::WorkersChanged => {
                self.refresh_agents_overlay();
                self.refresh_subagent_waiting();
            }
        }
    }

    /// History owns covered transcript content; exact retained request receipts
    /// own control settlement. Never replay a shell result or compression projection.
    pub(super) fn reconcile_delivery_checkpoint(
        &mut self,
        cut: &crate::runtime::controller::delivery::DeliveryCheckpoint,
    ) {
        self.state
            .transcript
            .restore_live_invocations(&cut.live_invocations);
        if self
            .pending_shell_command
            .as_ref()
            .is_some_and(|pending| pending.completion.is_settled_at(cut.sequence))
        {
            self.pending_shell_command = None;
        }
        if self.pending_compression.as_ref().is_some_and(|pending| {
            pending.session_id == self.session.config.id
                && pending.completion.is_settled_at(cut.sequence)
        }) {
            self.pending_compression = None;
        }
        if let Some(error) = &cut.terminal_error {
            self.state.push_system(error.clone());
        }
        if !self.controller().is_busy() {
            self.pending_turn_input_echo = None;
            self.state.view.finish_stream();
        }
    }

    fn finish_session_request(
        &mut self,
        _request_id: Option<&str>,
        result: Result<PromptOutcome, PromptError>,
    ) {
        if self.pending_compression.is_some() || self.pending_shell_command.is_some() {
            return;
        }
        if self.continue_stream_rewind_after_cancel() {
            return;
        }
        self.pending_turn_input_echo = None;
        if result.is_ok()
            && self.active_agent_turn_interruption == super::AgentTurnInterruption::LiveSteering
        {
            return;
        }
        match result {
            Err(error) => self.state.fail_stream(error.to_string()),
            Ok(outcome)
                if outcome.stop_reason == mimir_types::StopReason::Cancelled
                    && self.state.view.is_streaming =>
            {
                self.state.abort_stream();
                self.mark_agent_turn_cancelled();
            }
            Ok(_) if self.session.stream_kind.is_none() && self.state.view.is_streaming => {
                self.state.view.finish_stream();
            }
            Ok(_) => {}
        }
        self.state.request_redraw();
    }
}
