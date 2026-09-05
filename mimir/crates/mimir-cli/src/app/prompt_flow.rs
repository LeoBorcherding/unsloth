use crate::app::events::AppEvent;
use crate::commands::{
    AcceptedCommand, CommandOutcome, McpCommand, SessionCommand, TuiCommand, init_run_input,
};
use crate::state::{InputMode, SubmittedPrompt, TextPart};
use std::fmt::Write as _;

use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence, ThinkingEffort};

use super::{AgentTurnInterruption, App};

fn integration_status(completion_count: usize) -> &'static str {
    if completion_count == 1 {
        "Integrating agent result…"
    } else {
        "Integrating agent results…"
    }
}

impl App {
    pub(super) async fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.pending_compression.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.state.set_status("Waiting for context compression...");
            return;
        }

        if self.pending_session_resume.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.state.set_status("Resuming session...");
            return;
        }
        if !self.prompt_images_supported(&prompt) {
            return;
        }

        if let Some(command) = self.host.command_snapshot().accept(prompt.text()) {
            match command {
                Ok(command) => self.execute_accepted_command(command, Some(prompt)).await,
                Err(error) => {
                    self.state.push_system(error.to_string());
                    self.state.set_status("Command rejected");
                }
            }
            return;
        }

        if self.host.session.is_streaming() {
            self.enqueue_realtime_follow_up(prompt);
        } else {
            self.start_agent_prompt(prompt);
        }
    }
    pub(super) fn prompt_images_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        let Some(connection) = self.host.connected_provider.as_ref() else {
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
        self.state.set_status("Image input not supported");
        false
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() && !self.reload_current_plan() {
            return;
        }
        let input = self.agent_input_for_current_mode(prompt);
        self.start_agent_input(self.host.session.route_goal_prompt(input));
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
        let input = input.with_session_workers(self.host.subagents.session_worker_presentations());
        let pending_echo = echo_user.then(|| {
            TextPart::new(
                input.visible_text(),
                input.selected_mention_ranges().cloned(),
            )
        });
        if let Some(prompt) = pending_echo.as_ref() {
            self.state.push_user(prompt.clone());
        }
        if !self.host.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return false;
        }

        let completions = input.subagent_completions().to_vec();
        self.host.session.set_mode(self.session_mode());
        if let Err(error) = self.host.session.start(input) {
            self.state.fail_stream(error.to_string());
            return false;
        }

        self.subagent_wait_eligible = false;
        let was_waiting = self.state.transcript.set_subagent_waiting(0);
        if was_waiting && !completions.is_empty() {
            let names = completions
                .iter()
                .map(|completion| completion.run.description.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            self.state
                .transcript
                .push_subagent_notice(crate::state::SubagentNotice::Resuming(names));
        }
        let automatic_delivery = !completions.is_empty();
        for completion in completions {
            self.state.push_subagent_completion(completion);
        }
        self.pending_turn_input_echo = pending_echo;

        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        if self.state.is_plan_mode() {
            self.state.plan.mark_submit_pending();
        }
        self.state.begin_parent_agent_execution();
        if automatic_delivery {
            self.state.view.begin_stream();
        } else {
            self.state.begin_stream();
        }
        true
    }

    pub(super) fn enqueue_realtime_follow_up(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        let request_id = self.next_background_request_id();
        let command_id = format!("prompt-{request_id}");
        let session_id = self.host.session_config.id.clone();
        let input = self.agent_input_for_current_mode(prompt);
        let active_goal = self.host.session.has_active_goal();
        let steering_text = input.visible_text().to_string();
        let Some(agent) = self.host.session.agent() else {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        };

        let prompt = TextPart::new(
            input.visible_text(),
            input.selected_mention_ranges().cloned(),
        );
        self.state.push_optimistic_user(command_id.clone(), prompt);

        let steered = active_goal && self.host.session.steer_active(steering_text);
        let input = if steered {
            self.host.session.preserve_active_goal(input)
        } else {
            input.realtime_follow_up()
        }
        .with_prompt_command_id(command_id.clone());
        if steered {
            self.state.set_status("Goal steering queued");
        } else {
            self.host.session.push_follow_up(QueuedFollowUp::new(
                session_id.clone(),
                command_id.clone(),
                input.clone(),
            ));
            self.active_agent_turn_interruption = if matches!(
                self.host.session.active_stream_kind(),
                Some(crate::session::ActiveStreamKind::AgentTurn)
            ) {
                AgentTurnInterruption::LiveSteering
            } else {
                AgentTurnInterruption::None
            };
            self.state.end_parent_agent_execution();
            self.host.session.cancel();
            self.state.cancel_stream();
            self.state.set_status("Follow-up queued");
        }

        let command = input.prompt_command(
            command_id.clone(),
            if steered {
                mimir_memory::PromptCommandStatus::Completed
            } else {
                mimir_memory::PromptCommandStatus::Queued
            },
        );
        let sender = self.events.sender();
        tokio::spawn(async move {
            let event_agent = agent.clone();
            let result = agent
                .append_prompt_command(command)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpPromptPersisted {
                    session_id,
                    command_id,
                    agent: crate::app::events::FollowUpPromptAgent(event_agent),
                    result,
                },
            ));
        });
    }
    pub(super) fn handle_follow_up_prompt_persisted(
        &mut self,
        session_id: &str,
        command_id: &str,
        agent: std::sync::Arc<mimir_agent::Agent>,
        result: Result<String, String>,
    ) {
        let is_current_session = session_id == self.host.session_config.id;
        match result {
            Ok(entry_id) => {
                let persistence = self
                    .host
                    .session
                    .mark_follow_up_persisted(command_id)
                    .or_else(|| {
                        self.pending_retired_follow_up_cancellations
                            .remove(&(session_id.to_string(), command_id.to_string()))
                            .map(|follow_up| {
                                QueuedFollowUpPersistence::CancelAfterPersist(Box::new(follow_up))
                            })
                    });
                if let Some(persistence) = persistence {
                    match persistence {
                        QueuedFollowUpPersistence::Queued if is_current_session => {
                            self.state.set_status("Follow-up queued");
                            if !self.state.view.is_streaming
                                && !self.host.session.is_streaming()
                                && self.pending_agent_rebuild.is_none()
                            {
                                self.start_next_follow_up_if_idle();
                            }
                        }
                        QueuedFollowUpPersistence::Queued => {}
                        QueuedFollowUpPersistence::CancelAfterPersist(follow_up) => {
                            self.spawn_persist_follow_up_status(
                                *follow_up,
                                mimir_memory::PromptCommandStatus::Cancelled,
                                mimir_memory::SessionAppendParent::Target(
                                    mimir_memory::SessionLeafTarget::Entry(entry_id),
                                ),
                                Some(agent),
                            );
                        }
                    }
                }
            }
            Err(error) => {
                self.pending_retired_follow_up_cancellations
                    .remove(&(session_id.to_string(), command_id.to_string()));
                let removed = self.host.session.remove_follow_up(command_id).is_some();
                if is_current_session {
                    if removed {
                        self.state.discard_optimistic_user(command_id);
                    }
                    self.state
                        .push_system(format!("Error saving follow-up prompt: {error}"));
                    self.state.set_status("Follow-up not saved");
                    if !self.state.view.is_streaming
                        && !self.host.session.is_streaming()
                        && self.pending_agent_rebuild.is_none()
                    {
                        self.start_next_follow_up_if_idle();
                    }
                }
            }
        }
    }
    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        let queued = self.drain_pending_follow_ups_for_cancel();
        self.cancel_follow_ups(queued).await;
    }

    pub(super) async fn cancel_pending_goal_follow_ups(&mut self) {
        let queued = self.host.session.drain_goal_follow_ups_for_cancel();
        self.discard_cancelled_follow_up_rows(&queued);
        self.cancel_follow_ups(queued).await;
    }

    async fn cancel_follow_ups(&mut self, queued: Vec<QueuedFollowUp>) {
        for follow_up in queued {
            if !follow_up.persisted() {
                self.host.session.retain_late_cancelled_follow_up(follow_up);
                continue;
            }

            if let Err(error) = self
                .persist_follow_up_status(&follow_up, mimir_memory::PromptCommandStatus::Cancelled)
                .await
            {
                self.state
                    .push_system(format!("Error cancelling follow-up prompt: {error}"));
                self.state.set_status("Follow-up cancel not saved");
            }
        }
    }

    pub(super) fn cancel_pending_follow_ups_for_transition(&mut self) {
        let queued = self.drain_pending_follow_ups_for_cancel();
        for follow_up in queued {
            if follow_up.persisted() {
                self.spawn_persist_follow_up_status(
                    follow_up,
                    mimir_memory::PromptCommandStatus::Cancelled,
                    mimir_memory::SessionAppendParent::Active,
                    None,
                );
            } else {
                self.pending_retired_follow_up_cancellations.insert(
                    (
                        follow_up.session_id().to_string(),
                        follow_up.command_id().to_string(),
                    ),
                    follow_up,
                );
            }
        }
    }

    pub(super) fn handle_follow_up_status_persisted(
        &mut self,
        session_id: &str,
        command_id: &str,
        result: Result<(), String>,
    ) {
        if result.is_ok() {
            return;
        }
        self.host.session.remove_follow_up(command_id);
        if session_id != self.host.session_config.id {
            return;
        }
        let error = result.expect_err("error branch should carry message");
        self.state
            .push_system(format!("Error cancelling follow-up prompt: {error}"));
        self.state.set_status("Follow-up cancel not saved");
    }

    fn drain_pending_follow_ups_for_cancel(&mut self) -> Vec<QueuedFollowUp> {
        let queued = self.host.session.drain_follow_ups_for_cancel();
        self.discard_cancelled_follow_up_rows(&queued);
        queued
    }

    fn discard_cancelled_follow_up_rows(&mut self, queued: &[QueuedFollowUp]) {
        for follow_up in queued {
            if follow_up.displayed() {
                self.state.discard_optimistic_user(follow_up.command_id());
            }
        }
    }

    fn spawn_persist_follow_up_status(
        &mut self,
        follow_up: QueuedFollowUp,
        status: mimir_memory::PromptCommandStatus,
        parent: mimir_memory::SessionAppendParent,
        agent: Option<std::sync::Arc<mimir_agent::Agent>>,
    ) {
        let session_id = follow_up.session_id().to_string();
        let command_id = follow_up.command_id().to_string();
        let agent = agent.or_else(|| {
            (self.host.session_config.id == session_id)
                .then(|| self.host.session.agent())
                .flatten()
        });
        let memory = self.host.memory.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result =
                persist_follow_up_status_with_store(&memory, agent, &follow_up, status, parent)
                    .await
                    .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpPromptStatusPersisted {
                    session_id,
                    command_id,
                    result,
                },
            ));
        });
    }
    pub(super) fn refresh_subagent_waiting(&mut self) {
        let eligible = self.subagent_wait_eligible
            && !self.host.session.is_streaming()
            && self.host.session.has_agent()
            && self.pending_session_resume.is_none()
            && self.pending_compression.is_none()
            && !self.stream_control_blocks_idle_work()
            && !self.host.session.has_pending_follow_ups()
            && (self.host.session.goal_record().is_none()
                || self.host.session.goal_phase_is_active())
            && !self.state.plan.lifecycle().is_some_and(|lifecycle| {
                lifecycle.status == mimir_memory::PlanLifecycleStatus::ReviewPending
            });
        let remaining = if eligible {
            self.host
                .subagents
                .snapshots()
                .iter()
                .filter(|worker| worker.background && !worker.status.is_terminal())
                .count()
        } else {
            0
        };
        if remaining > 0 || !eligible || self.pending_subagent_completions.is_empty() {
            self.state.transcript.set_subagent_waiting(remaining);
        }
    }

    pub(super) fn start_next_follow_up_if_idle(&mut self) {
        if self.pending_session_resume.is_some()
            || self.pending_compression.is_some()
            || self.host.session.is_streaming()
            || self.stream_control_blocks_idle_work()
            || !self.host.session.has_agent()
        {
            return;
        }
        if let Some(follow_up) = self.host.session.pop_next_ready_follow_up() {
            let echo_user = if follow_up.displayed() {
                !self.state.promote_optimistic_user(follow_up.command_id())
            } else {
                true
            };
            let input = self.refresh_follow_up_plan_markdown(follow_up.into_input());
            self.start_agent_input_with_user_echo(input, echo_user);
            return;
        }
        if self.host.session.has_pending_follow_ups() {
            return;
        }

        if self.host.session.goal_record().is_some() && !self.host.session.goal_phase_is_active() {
            self.settle_stopped_goal();
            return;
        }
        if self.state.plan.lifecycle().is_some_and(|lifecycle| {
            lifecycle.status == mimir_memory::PlanLifecycleStatus::ReviewPending
        }) {
            self.persist_plan_subagent_completions();
            return;
        }
        while !self.pending_subagent_completions.is_empty() {
            let batch_len = self
                .pending_subagent_completions
                .len()
                .min(crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS);
            let run_ids = self
                .pending_subagent_completions
                .drain(..batch_len)
                .collect::<Vec<_>>();
            let completions = run_ids
                .into_iter()
                .filter(|run_id| self.host.subagents.claim_completion(run_id))
                .filter_map(|run_id| self.host.subagents.outcome(&run_id).ok().flatten())
                .filter_map(|outcome| {
                    crate::subagents::runs::completion_context(
                        &outcome,
                        crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
                    )
                })
                .collect::<Vec<_>>();
            if completions.is_empty() {
                continue;
            }
            let status = integration_status(completions.len());
            let input = mimir_agent::RunInput::subagent_completion_follow_up(completions);
            let input = if self.host.session.has_active_goal() {
                self.host.session.preserve_active_goal(input)
            } else {
                input
            };
            self.start_agent_input_with_user_echo(input, false);
            if self.host.session.is_streaming() {
                self.state.set_status(status);
            }
            return;
        }
    }

    fn persist_plan_subagent_completions(&mut self) {
        while !self.pending_subagent_completions.is_empty() {
            let batch_len = self
                .pending_subagent_completions
                .len()
                .min(crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS);
            let run_ids = self
                .pending_subagent_completions
                .drain(..batch_len)
                .collect::<Vec<_>>();
            let subagents = &self.host.subagents;
            let completions = run_ids
                .into_iter()
                .filter(|run_id| subagents.claim_completion(run_id))
                .filter_map(|run_id| subagents.outcome(&run_id).ok().flatten())
                .filter_map(|outcome| {
                    crate::subagents::runs::completion_context(
                        &outcome,
                        crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
                    )
                })
                .collect::<Vec<_>>();
            if completions.is_empty() {
                continue;
            }
            let Some(agent) = self.host.session.agent() else {
                return;
            };
            let command_id = format!("prompt-plan-{}", mimir_memory::new_session_id());
            let command = mimir_agent::RunInput::subagent_completion_follow_up(completions)
                .prompt_command(command_id, mimir_memory::PromptCommandStatus::Started);
            tokio::spawn(async move {
                if let Err(error) = agent.append_prompt_command(command).await {
                    tracing::warn!(
                        target: "mimir_cli",
                        error = %error,
                        "failed to persist plan subagent completion notice"
                    );
                }
            });
        }
    }

    pub(super) fn handle_subagent_completed(&mut self, session_id: &str, run_id: &str) {
        if session_id != self.host.session_config.id {
            return;
        }
        if !self.host.subagents.completion_is_pending(run_id)
            || self
                .pending_subagent_completions
                .iter()
                .any(|pending| pending == run_id)
        {
            return;
        }
        let Ok(Some(outcome)) = self.host.subagents.outcome(run_id) else {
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
        self.pending_subagent_completions.push(run_id.to_string());
        self.events.send(AppEvent::StartSubagentFollowUp);
    }

    fn should_reload_plan_before_prompt(&self) -> bool {
        self.host.session.has_agent()
            && self.state.is_plan_mode()
            && self.state.plan.has_document()
            && !self.state.plan.is_implementing()
    }

    fn refresh_follow_up_plan_markdown(
        &mut self,
        input: mimir_agent::RunInput,
    ) -> mimir_agent::RunInput {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        self.input_with_current_plan_markdown(input)
    }

    fn input_with_current_plan_markdown(
        &self,
        input: mimir_agent::RunInput,
    ) -> mimir_agent::RunInput {
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        let matches_plan = match input.task_intent() {
            mimir_agent::TaskIntent::PlanRefine { artifact, .. }
            | mimir_agent::TaskIntent::PlanImplement { artifact, .. } => artifact.slug == plan.slug,
            _ => false,
        };
        if matches_plan {
            input.with_plan_markdown(plan.markdown.clone())
        } else {
            input
        }
    }

    async fn persist_follow_up_status(
        &self,
        follow_up: &QueuedFollowUp,
        status: mimir_memory::PromptCommandStatus,
    ) -> color_eyre::Result<()> {
        let agent = (self.host.session_config.id == follow_up.session_id())
            .then(|| self.host.session.agent())
            .flatten();
        persist_follow_up_status_with_store(
            &self.host.memory,
            agent,
            follow_up,
            status,
            mimir_memory::SessionAppendParent::Active,
        )
        .await
    }
    pub(super) fn queue_context_compression(&mut self) {
        if !self.host.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }
        if self.host.session.is_streaming() {
            self.state
                .push_system("Finish or cancel the active task before compressing context.");
            self.state.set_status("Compression not started");
            return;
        }
        if self.pending_compression.is_some() {
            self.state
                .set_status("Context compression is already running");
            return;
        }
        let Some(agent) = self.host.session.agent() else {
            return;
        };
        let request_id = self.next_background_request_id();
        let session_id = self.host.session_config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_compression = Some(super::PendingCompression {
            request_id,
            session_id: session_id.clone(),
            cancellation: cancellation.clone(),
            started_at: std::time::Instant::now(),
        });
        self.state.set_status("Compressing…");
        let sender = self.events.sender();

        tokio::spawn(async move {
            let result = agent
                .compress_history(&cancellation)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::CompressionFinished {
                    request_id,
                    session_id,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_compression_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        result: Result<mimir_agent::HistoryCompressionOutcome, String>,
    ) {
        if !matches!(
            self.pending_compression.as_ref(),
            Some(pending)
                if pending.request_id == request_id && pending.session_id == session_id
        ) {
            return;
        }
        self.pending_compression = None;
        if session_id != self.host.session_config.id {
            return;
        }
        match result {
            Ok(mimir_agent::HistoryCompressionOutcome::Applied {
                projection,
                used_prompt_tokens,
            }) => {
                let usage = mimir_agent::context_analyzer::reconcile_projected_prompt_tokens(
                    &projection.model_messages,
                );
                debug_assert_eq!(usage.used_prompt_tokens, used_prompt_tokens);
                self.apply_live_session_projection(
                    &projection,
                    &usage,
                    self.state.stats.context_window,
                );
                self.state.set_status("The context has been compressed!");
            }
            Ok(mimir_agent::HistoryCompressionOutcome::NoCompletedHistory) => {
                self.state
                    .set_status("There is no completed history to compress");
            }
            Ok(mimir_agent::HistoryCompressionOutcome::TimeUnavailable) => {
                self.state
                    .set_status("Not enough execution time remains to compress context");
            }

            Ok(mimir_agent::HistoryCompressionOutcome::SessionChanged) => {
                self.state
                    .set_status("Session changed while compressing context");
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error compressing context: {error}"));
                self.state.set_status("Compression failed");
            }
        }
        self.start_next_follow_up_if_idle();
    }

    pub(super) fn agent_input_for_current_mode(
        &self,
        prompt: SubmittedPrompt,
    ) -> mimir_agent::RunInput {
        let input = prompt.into_agent_input();
        let Some(plan) = self.state.plan.document() else {
            return input;
        };

        let artifact = plan.identity();
        if self.state.is_plan_mode() {
            let default_new = self.state.plan.lifecycle().is_some_and(|lifecycle| {
                !matches!(
                    lifecycle.status,
                    mimir_memory::PlanLifecycleStatus::Drafting
                        | mimir_memory::PlanLifecycleStatus::ReviewPending
                )
            });
            input
                .with_task_intent(mimir_agent::TaskIntent::PlanRefine {
                    artifact,
                    default_new,
                })
                .with_prompt_intent(mimir_agent::PromptIntent::Continue)
                .with_plan_markdown(plan.markdown.as_str())
        } else if self.state.plan.is_implementing() {
            input
                .with_task_intent(mimir_agent::TaskIntent::PlanImplement {
                    artifact,
                    context: mimir_agent::AcceptedPlanContext::CurrentSession,
                })
                .with_plan_markdown(plan.markdown.as_str())
        } else {
            input
        }
    }

    pub(super) async fn execute_accepted_command(
        &mut self,
        command: AcceptedCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command.dispatch().await {
            Ok(CommandOutcome::Native(command)) => {
                let allowed_while_streaming = matches!(
                    command,
                    TuiCommand::Session(SessionCommand::Goal(_) | SessionCommand::Plan { .. })
                            if self.host.session.has_active_goal()
                );
                if self.host.session.is_streaming() && !allowed_while_streaming {
                    if let Some(prompt) = prompt {
                        self.enqueue_realtime_follow_up(prompt);
                    } else {
                        self.execute_tui_command(command, None);
                    }
                } else {
                    self.execute_tui_command(command, prompt);
                }
            }
            Ok(CommandOutcome::Display(message)) => {
                self.state.push_system(message);
                self.state.set_status("Command completed");
            }
            Ok(CommandOutcome::Prompt(text)) => {
                let prompt = SubmittedPrompt::new(text, Vec::new(), Vec::new());
                if self.host.session.is_streaming() {
                    self.enqueue_realtime_follow_up(prompt);
                } else {
                    self.start_agent_prompt(prompt);
                }
            }
            Err(message) => {
                self.state.push_system(message);
                self.state.set_status("Command rejected");
            }
        }
    }

    pub(super) fn execute_tui_command(
        &mut self,
        command: TuiCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            TuiCommand::Model => self.open_model_settings(),
            TuiCommand::Settings => self.open_settings(),
            TuiCommand::Help => self.show_help(),
            TuiCommand::Session(command) => self.execute_session_command(command, prompt),
            TuiCommand::New => self.events.send(AppEvent::NewSession),
            TuiCommand::Sessions => self.open_sessions(),
            TuiCommand::Agents => self.open_agents(),
            TuiCommand::Tree => self.events.send(AppEvent::OpenTree),

            TuiCommand::Stats => self.open_stats(),
            TuiCommand::Mcp(command) => self.run_mcp_command(command),
            TuiCommand::Effort(effort) => {
                self.handle_thinking_effort_command(effort.as_deref().unwrap_or_default());
            }
            TuiCommand::Quit => self.events.send(AppEvent::Quit),
        }
    }

    fn persist_goal_changes(&self) {
        let Some(context) = self.host.session.goal_context() else {
            return;
        };
        let memory = self.host.memory.clone();
        let session_id = self.host.session_config.id.clone();
        tokio::spawn(async move {
            if let Err(error) = crate::goal::persist_changes(&memory, &session_id, &context).await {
                tracing::warn!(%error, "failed to persist goal command");
            }
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the session command dispatcher keeps frontend command behavior in one exhaustive match"
    )]
    pub(super) fn execute_session_command(
        &mut self,
        command: SessionCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            SessionCommand::Compress => self.queue_context_compression(),

            SessionCommand::Goal(command) => {
                let input = command.start_objective().map(|objective| {
                    prompt
                        .expect("inline goal start has a submitted prompt")
                        .lower_command_argument(objective, "")
                        .expect("parsed goal objective is the submitted prompt suffix")
                        .into_agent_input()
                });
                match self.host.session.lower_goal(command, input, None) {
                    Ok(crate::goal::GoalAction::Start(goal)) => {
                        self.close_goal_view();
                        self.set_input_mode(InputMode::Chat);
                        self.state.set_status_items(Vec::new());
                        if self.start_agent_input(goal.input()) {
                            self.host.session.commit_goal(goal);
                        }
                    }
                    Ok(crate::goal::GoalAction::Resume(goal)) => {
                        self.close_goal_view();
                        self.set_input_mode(InputMode::Chat);
                        self.state.set_status_items(Vec::new());
                        if self.start_agent_input_with_user_echo(goal.input(), false) {
                            self.host.session.commit_goal(goal);
                        }
                    }
                    Ok(crate::goal::GoalAction::Show(Some(record))) => {
                        self.open_goal_view(record);
                    }
                    Ok(crate::goal::GoalAction::Show(None)) => {
                        self.state.push_system("No goal exists in this session.");
                        self.state.set_status("No goal");
                    }
                    Ok(crate::goal::GoalAction::Changed(record)) => {
                        self.persist_goal_changes();
                        self.settle_stopped_goal();
                        let status = if record.cause == mimir_types::GoalCause::Edited
                            && matches!(
                                record.phase,
                                mimir_types::GoalPhase::Paused | mimir_types::GoalPhase::Blocked
                            ) {
                            "Goal updated · resume to continue"
                        } else if record.phase == mimir_types::GoalPhase::Paused {
                            "Goal paused"
                        } else {
                            "Goal updated"
                        };
                        self.state.push_system(crate::goal::render(&record));
                        self.state.set_status(status);
                    }
                    Ok(crate::goal::GoalAction::Cleared(record)) => {
                        self.persist_goal_changes();
                        self.host.subagents.settle_goal(&record.id);
                        self.host.session.settle_terminal_goal();
                        self.state.push_system("Goal cleared.");
                        self.state.set_status("Goal cleared");
                    }
                    Err(message) => {
                        self.state.push_system(message);
                        self.state.set_status("Command rejected");
                    }
                }
            }
            SessionCommand::Init { focus } => {
                let input = if let Some(focus) = focus {
                    let template = init_run_input(Some(&focus));
                    let prefix = template
                        .visible_text()
                        .strip_suffix(&focus)
                        .expect("init template ends with user focus");
                    prompt
                        .expect("inline init focus has a submitted prompt")
                        .lower_command_argument(&focus, prefix)
                        .expect("parsed init focus is the submitted prompt suffix")
                        .into_agent_input()
                        .with_task_intent(mimir_agent::TaskIntent::CodeTask)
                } else {
                    init_run_input(None)
                };
                self.submit_init_input(input);
            }
            SessionCommand::Plan { task } => {
                if self.host.session.has_active_goal() {
                    self.state.push_system(
                        "Clear the active goal with /goal clear before entering Plan mode.",
                    );
                    self.state.set_status("Command rejected");
                    return;
                }
                self.set_input_mode(InputMode::Plan);
                if !self.state.plan.review_is_pending() {
                    self.state.plan.begin_planning();
                }
                if let Some(task) = task {
                    let prompt = prompt
                        .expect("inline plan task has a submitted prompt")
                        .lower_command_argument(&task, "")
                        .expect("parsed plan task is the submitted prompt suffix");
                    self.start_agent_prompt(prompt);
                }
            }
        }
    }

    fn run_mcp_command(&mut self, command: McpCommand) {
        let request_id = self.next_background_request_id();
        let session_id = self.host.session_config.id.clone();
        self.pending_mcp_command = Some(super::PendingMcpCommand {
            request_id,
            session_id: session_id.clone(),
        });
        let mcp = self.host.mcp.clone();
        let sender = self.events.sender();
        self.state.set_status("MCP");
        tokio::spawn(async move {
            let (action, reload_catalog, warnings, result) = match command {
                McpCommand::Status => ("MCP status", false, Vec::new(), Ok(mcp.status())),
                McpCommand::Reload => {
                    let warnings = mcp.reload().await;
                    ("MCP reloaded", true, warnings, Ok(mcp.status()))
                }
                McpCommand::Reconnect(server) => (
                    "MCP reconnected",
                    false,
                    Vec::new(),
                    mcp.reconnect(server.as_deref()).await,
                ),
            };
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::McpCommandFinished {
                    request_id,
                    session_id,
                    action,
                    reload_catalog,
                    warnings,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_mcp_command_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        action: &'static str,
        reload_catalog: bool,
        mut warnings: Vec<String>,
        result: Result<Vec<crate::mcp::McpServerStatus>, String>,
    ) {
        let current = self.pending_mcp_command.as_ref().is_some_and(|pending| {
            pending.request_id == request_id && pending.session_id == session_id
        });
        if !current || self.host.session_config.id != session_id {
            return;
        }
        self.pending_mcp_command = None;
        self.startup_splash
            .set_mcp_server_names(self.host.mcp.configured_names());
        if reload_catalog && let Some(subagent_warnings) = self.reconfigure_subagents() {
            warnings.extend(subagent_warnings);
        }
        match result {
            Ok(statuses) => {
                let mut message = format_mcp_statuses(&statuses);
                if !warnings.is_empty() {
                    let _ = write!(message, "\nWarnings:\n• {}", warnings.join("\n• "));
                }
                self.state.push_system(message);
                self.state.set_status(action);
            }
            Err(error) => {
                self.state.push_system(format!("{action} failed: {error}"));
                self.state.set_status("MCP command failed");
            }
        }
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
            self.state.set_status(message);
            return;
        };

        self.set_thinking_effort_from_command(requested);
    }

    fn cycle_thinking_effort_from_command(&mut self) {
        let effort = self.next_thinking_effort_for_current_model();
        self.set_thinking_effort_from_command(effort);
    }

    fn set_thinking_effort_from_command(&mut self, requested: ThinkingEffort) {
        let effort = self.clamp_thinking_effort_for_current_model(requested);
        self.set_thinking_effort(effort);
        let message = thinking_effort_command_message(requested, effort);
        self.state.push_system(message.clone());
        if !self.state.view.status.contains("save error") {
            self.state.set_status(message);
        }
    }

    fn next_thinking_effort_for_current_model(&self) -> ThinkingEffort {
        let current = self.host.session_config.thinking_effort;
        let Some(connection) = self.host.connected_provider.as_ref() else {
            return current.next();
        };
        current.next_for_model(
            connection.model_supports_thinking(),
            connection.resolved().model.thinking_level_map.as_ref(),
        )
    }

    fn clamp_thinking_effort_for_current_model(&self, effort: ThinkingEffort) -> ThinkingEffort {
        let Some(connection) = self.host.connected_provider.as_ref() else {
            return effort;
        };
        effort.clamp_for_model(
            connection.model_supports_thinking(),
            connection.resolved().model.thinking_level_map.as_ref(),
        )
    }

    fn submit_init_input(&mut self, input: mimir_agent::RunInput) {
        self.set_input_mode(InputMode::Chat);
        self.state.plan.finish_planning();
        self.start_agent_input(input);
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.sync_agent_mode();
        match mode {
            InputMode::Plan => self.state.plan.begin_planning(),
            InputMode::Chat | InputMode::Shell => self.state.plan.finish_planning(),
        }
        self.refresh_plan_status();
    }

    pub(super) fn set_input_mode(&mut self, mode: InputMode) {
        self.state.set_input_mode(mode);
        self.sync_agent_mode();
        self.refresh_plan_status();
    }

    pub(super) fn sync_agent_mode(&mut self) {
        let mode = self.session_mode();
        self.host.mode = mode;
        self.host.session.set_mode(mode);
        self.host.refresh_persistence_context();
    }

    pub(super) fn session_mode(&self) -> mimir_agent::SessionMode {
        if self.state.is_plan_mode() {
            mimir_agent::SessionMode::Plan
        } else {
            mimir_agent::SessionMode::Build
        }
    }
}

fn format_mcp_statuses(statuses: &[crate::mcp::McpServerStatus]) -> String {
    if statuses.is_empty() {
        return "MCP: no servers configured".to_string();
    }
    let lines = statuses
        .iter()
        .map(|status| {
            let mut line = format!(
                "• {}: {} · {}",
                status.name,
                status.state.as_str(),
                status.transport
            );
            if let Some(tool_count) = status.tool_count {
                let _ = write!(line, " · {tool_count} tools");
            }
            if let Some(error) = &status.error {
                let _ = write!(line, " · {error}");
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("MCP servers\n{lines}")
}

async fn persist_follow_up_status_with_store(
    memory: &mimir_memory::JsonlSessionStore,
    agent: Option<std::sync::Arc<mimir_agent::Agent>>,
    follow_up: &QueuedFollowUp,
    status: mimir_memory::PromptCommandStatus,
    parent: mimir_memory::SessionAppendParent,
) -> color_eyre::Result<()> {
    let command = follow_up
        .input()
        .prompt_command(follow_up.command_id().to_string(), status);
    if let Some(agent) = agent {
        agent.append_prompt_command(command).await?;
        return Ok(());
    }

    memory
        .append_entries(
            follow_up.session_id(),
            parent,
            &[mimir_memory::SessionAppendItem::PromptCommand(command)],
        )
        .await
        .map_err(color_eyre::Report::from)?;
    Ok(())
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
    use super::{format_mcp_statuses, init_prompt_text, integration_status};

    #[test]
    fn init_prompt_adds_trimmed_focus_to_project_guidelines() {
        let prompt = init_prompt_text("  api docs  ");

        assert!(prompt.starts_with("## [INIT] Project Guidelines"));
        assert!(prompt.ends_with("## User Focus\napi docs"));
    }

    #[test]
    fn integration_status_distinguishes_one_and_many_results() {
        assert_eq!(integration_status(1), "Integrating agent result…");
        assert_eq!(integration_status(2), "Integrating agent results…");
    }

    #[test]
    fn mcp_status_format_is_compact_and_includes_failures() {
        let statuses = [crate::mcp::McpServerStatus {
            name: "docs".to_string(),
            transport: "http",
            state: crate::mcp::McpConnectionState::Failed,
            tool_count: Some(3),
            error: Some("request timed out".to_string()),
        }];

        let message = format_mcp_statuses(&statuses);

        assert_eq!(
            message,
            "MCP servers\n• docs: failed · http · 3 tools · request timed out"
        );
        assert_eq!(format_mcp_statuses(&[]), "MCP: no servers configured");
    }
}
