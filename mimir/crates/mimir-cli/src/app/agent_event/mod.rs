mod context;
mod lifecycle;
mod stream;

use mimir_agent::events::{LifecycleEvent, SessionEvent};

use super::App;
use crate::events::EventOutcome;
use crate::session::ActiveStreamKind;

impl App {
    #[cfg(test)]
    pub(super) fn handle_agent_event(&mut self, event: Option<SessionEvent>) {
        self.handle_agent_event_for_stream(Some(ActiveStreamKind::AgentTurn), event, None);
    }

    pub(super) fn handle_agent_event_for_stream(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        event: Option<SessionEvent>,
        plan: Option<crate::plan::PlanDocument>,
    ) {
        let Some(event) = event else {
            self.handle_agent_stream_closed(stream_kind);
            return;
        };

        self.handle_event_outcome(stream_kind, EventOutcome::from_event(&event), plan);
    }

    // This intentionally flat match is the single exhaustive SessionEvent projection boundary.
    // Cohesive handlers own all effects; keeping every variant here makes enum growth a compile error.
    #[expect(
        clippy::too_many_lines,
        reason = "the event outcome dispatcher preserves frontend effect ordering across all variants"
    )]
    fn handle_event_outcome(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        outcome: EventOutcome<'_>,
        document: Option<crate::plan::PlanDocument>,
    ) {
        match outcome {
            EventOutcome::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => self.apply_content_block_start(
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            ),
            EventOutcome::TextDelta { index, text } => self.apply_text_delta(index, text),
            EventOutcome::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.apply_thinking_delta(index, thinking, kind),
            EventOutcome::InputJsonDelta {
                index,
                partial_json,
            } => self.apply_input_json_delta(index, partial_json),
            EventOutcome::ContentBlockStop { index } => self.apply_content_block_stop(index),
            EventOutcome::UserRequestReady {
                tool_call_id,
                request,
            } => {
                self.state
                    .transcript
                    .user_request_ready(tool_call_id, &request.id);
                self.state.request_redraw();
            }
            EventOutcome::ToolStarted(tool) => self.handle_tool_started(tool),
            EventOutcome::ToolApprovalRequested {
                id,
                name,
                questions,
            } => {
                self.state
                    .transcript
                    .start_tool_approval(id, name, questions);
                self.state.request_redraw();
            }
            EventOutcome::ToolApprovalSettled { id } => {
                self.state.transcript.settle_tool_approval(id);
                self.state.request_redraw();
            }
            EventOutcome::ToolFinished(tool) => self.handle_tool_finished(tool),

            EventOutcome::ToolCompletionStatus { id, is_error } => {
                self.state.update_tool_completion_status(id, is_error);
            }

            EventOutcome::ModelRequestStarted(_) => self.state.transcript.begin_model_request(),
            EventOutcome::ToolTerminalAttached { .. }
            | EventOutcome::CacheDecision(_)
            | EventOutcome::TokenWarning
            | EventOutcome::Lifecycle(
                LifecycleEvent::Loaded { .. } | LifecycleEvent::Saved { .. },
            ) => {}

            EventOutcome::ToolOutputDelta(delta) => self
                .state
                .append_tool_output(&delta.tool_call_id, &delta.bytes),
            EventOutcome::ToolProgress { id, text } => self.state.update_tool_progress(id, text),
            EventOutcome::ToolStyled { id, style } => self.state.style_tool(id, style),
            EventOutcome::ToolResultCompacted(compaction) => {
                self.state.apply_tool_result_compaction(compaction.clone());
            }
            EventOutcome::PlanSubmitted(plan) => {
                self.handle_plan_proposal(
                    plan.id,
                    plan.session_id,
                    mimir_memory::PlanNoticeKind::Submitted,
                    document,
                );
            }
            EventOutcome::PlanUpdated(plan) => {
                self.handle_plan_proposal(
                    plan.id,
                    plan.session_id,
                    mimir_memory::PlanNoticeKind::Updated,
                    document,
                );
            }
            EventOutcome::ModeSelected { selected, .. } => {
                self.sync_input_mode_to_session_mode(selected.session_mode());
            }

            EventOutcome::InputAccepted { visible_text } => {
                if let Some(original) = self.pending_turn_input_echo.take()
                    && original.content() != visible_text
                {
                    self.state
                        .replace_last_user_text(original.content(), visible_text);
                }
            }
            EventOutcome::SteeringApplied {
                command_id,
                visible_text,
            } => self.handle_steering_applied(command_id, visible_text),
            EventOutcome::PluginNoticesDelivered(notices) => {
                // Like steering, delivery follows the preceding model/tool work.
                if self.state.transcript.commit_assistant() {
                    self.state.stats.record_assistant_turn();
                }
                self.state
                    .transcript
                    .push_plugin_notices(notices.iter().map(Into::into).collect());
            }
            EventOutcome::TurnCompleted { usage, .. } => self.handle_turn_completed(usage),
            EventOutcome::ContextSnapshot(snapshot) => self.handle_context_snapshot(snapshot),
            EventOutcome::HistoryCheckpoint(checkpoint) => {
                self.handle_history_checkpoint(checkpoint);
            }

            EventOutcome::HistoryCheckpointMeasurement(measurement) => {
                self.handle_history_checkpoint_measurement(measurement);
            }
            EventOutcome::ContextProjection {
                projection,
                usage,
                context_window,
            } => self.handle_context_projection(projection, usage, context_window),
            EventOutcome::TreeNavigationFinished(outcome) => {
                self.handle_tree_navigation_finished(outcome);
            }
            EventOutcome::CumulativeUsage(usage) => self.handle_cumulative_usage(usage),
            EventOutcome::MessageCommitted { .. } => {}
            EventOutcome::RunStatus(status) => self.state.set_status(status),
            EventOutcome::ModelAttemptReset(_) => {
                self.state.transcript.reset_model_attempt();
                self.state.request_redraw();
            }

            EventOutcome::ModelRetryScheduled(retry) => {
                self.state
                    .view
                    .set_model_retry(retry.attempt, retry.max_attempts, retry.delay);
            }
            EventOutcome::ExecutionFinished(_) => self.handle_execution_finished(stream_kind),
            EventOutcome::ExecutionStarted(snapshot) => self.handle_execution_started(snapshot),
            EventOutcome::RunError(message) => {
                self.pending_turn_input_echo = None;
                self.handle_run_error(stream_kind, message);
            }
            EventOutcome::RunComplete(output) => {
                self.pending_turn_input_echo = None;
                self.handle_run_complete(stream_kind, output);
            }
            EventOutcome::ModelResponseStarted { .. } => {
                self.state.transcript.begin_model_attempt();
                self.state.view.clear_model_retry();
            }
            EventOutcome::TurnStarted { .. } => self.refresh_status_from_session(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use mimir_agent::HistoryCheckpointPhase;
    use mimir_agent::events::{
        ContextEvent, ContextSnapshot, HistoryCheckpointEvent, SessionEvent, StreamEvent,
        ToolEvent, ToolResultCompaction, TreeEvent, TreeNavigationOutcome, TurnEvent, UsageEvent,
    };
    use mimir_tools::{ToolOutputProfile, ToolPresentation};
    use mimir_types::{StopReason, Usage};

    use super::super::events::EventHandler;
    use crate::app::AgentTurnInterruption;
    use crate::state::ToolStartedUpdate;

    use super::*;

    fn output(stop_reason: StopReason) -> mimir_agent::AgentOutput {
        let terminal_cause = if stop_reason == StopReason::Deadline {
            mimir_agent::ExecutionTerminalCause::Deadline
        } else {
            mimir_agent::ExecutionTerminalCause::Completed
        };
        mimir_agent::AgentOutput {
            message: mimir_types::Message::assistant("done"),
            usage: Usage::default(),
            stop_reason,
            turns: 1,
            tool_calls: Vec::new(),
            execution: mimir_agent::ExecutionController::new(None).finish(terminal_cause),

            goal_completion: None,
        }
    }
    use crate::state::{TextPart, ToolCall, ToolStatus, TurnPart};

    #[tokio::test]
    async fn goal_steering_commits_at_application_boundary_in_either_receipt_order() {
        for receipt_first in [true, false] {
            let mut app = app();
            app.state.push_user("original goal");
            app.state.begin_stream();
            app.apply_text_delta(0, "work before guidance");
            let input =
                mimir_agent::RunInput::new("correct the scope").with_prompt_command_id("steer-1");
            if receipt_first {
                app.handle_follow_up_accepted(&input, true);
                assert_eq!(app.state.transcript.turns.len(), 1);
                assert_eq!(app.state.transcript.optimistic_user_turns().len(), 1);
            }
            app.handle_steering_applied(Some("steer-1"), input.visible_text());
            if !receipt_first {
                app.handle_follow_up_accepted(&input, true);
            }
            assert_eq!(app.state.transcript.turns.len(), 3);
            assert_eq!(
                app.state.transcript.turns[1].text_content(),
                "work before guidance"
            );
            assert_eq!(
                app.state.transcript.turns[2].text_content(),
                "correct the scope"
            );
            assert!(app.state.transcript.optimistic_user_turns().is_empty());
            assert!(app.applied_steering_before_receipt.is_empty());
            assert!(app.state.view.is_streaming);
        }
    }

    #[tokio::test]
    async fn live_steering_keeps_working_indicator_timer_and_cache_until_next_request() {
        let mut app = app();
        app.state.begin_stream();
        let started_at = app.state.view.stream_started_at;
        app.state.stats.record_turn_usage(&Usage {
            input_tokens: 100,
            cache_read_tokens: 80,
            ..Usage::default()
        });
        app.active_agent_turn_interruption = AgentTurnInterruption::LiveSteering;
        app.apply_text_delta(0, "partial work");
        app.handle_turn_completed(&Usage::default());
        app.handle_run_complete(
            Some(ActiveStreamKind::AgentTurn),
            &output(StopReason::Cancelled),
        );
        app.handle_execution_finished(Some(ActiveStreamKind::AgentTurn));
        app.handle_session_update(Ok((
            None,
            crate::runtime::controller::SessionUpdate::Finished(Ok(
                crate::runtime::controller::PromptOutcome {
                    stop_reason: StopReason::Cancelled,
                    interaction: None,
                },
            )),
        )))
        .await;
        assert!(app.state.view.is_streaming);
        assert!(!app.state.view.is_cancelling_stream());
        assert_eq!(app.state.view.status, "Updating request");
        assert_eq!(app.state.view.stream_started_at, started_at);
        assert_eq!(app.state.stats.last_cache_read_tokens, 80);
        let input = mimir_agent::RunInput::new("corrected scope");
        app.handle_session_update(Ok((
            None,
            crate::runtime::controller::SessionUpdate::Started(std::sync::Arc::new(input)),
        )))
        .await;
        assert!(app.state.view.is_streaming);
        assert_eq!(app.state.view.stream_started_at, started_at);
        assert_eq!(
            app.active_agent_turn_interruption,
            AgentTurnInterruption::None
        );
    }

    fn app() -> App {
        App::new_with_events(EventHandler::new_for_test())
    }

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::SubagentNotice(_)
            | TurnPart::PluginSnapshot(_)
            | TurnPart::PluginNotices(_)
            | TurnPart::BranchSummary(_) => {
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
        duration: Option<Duration>,
    ) -> mimir_agent::FinishedTool {
        crate::state::finished_tool_for_test(
            id,
            name,
            output,
            is_error,
            ToolOutputProfile::default(),
            presentation,
            duration,
        )
    }

    #[tokio::test]
    async fn subagent_wait_does_not_resume_after_unsuccessful_parent_stop() {
        for reason in [
            StopReason::Cancelled,
            StopReason::Deadline,
            StopReason::Error,
        ] {
            let mut app = app();
            app.subagent_wait_eligible = true;
            app.state.transcript.set_subagent_waiting(2);
            app.handle_run_complete(None, &output(reason));
            app.refresh_subagent_waiting();
            assert!(!app.subagent_wait_eligible);
            assert!(!app.state.transcript.has_progressing_parts());
            assert!(
                app.state
                    .transcript
                    .turns
                    .iter()
                    .flat_map(|turn| &turn.parts)
                    .all(|part| !matches!(part, TurnPart::SubagentNotice(_)))
            );
        }
    }

    #[tokio::test]
    async fn deadline_agent_completion_keeps_visible_terminal_status() {
        let mut app = app();
        app.state.begin_stream();
        app.state.apply_stream_event(&StreamEvent::TextDelta {
            index: 0,
            text: "done".to_string(),
        });

        app.handle_run_complete(None, &output(StopReason::Deadline));

        assert_eq!(app.state.view.status, "Deadline reached");
        assert!(!app.state.view.is_streaming);
        assert_eq!(app.state.transcript.turns.len(), 1);
    }

    #[tokio::test]
    async fn accepted_goal_keeps_earlier_answer_without_repeating_it() {
        let mut app = app();
        app.state.begin_stream();
        app.apply_text_delta(0, "ABC");
        app.state.commit_assistant();
        app.apply_text_delta(0, "Verification notes");
        let mut output = output(StopReason::EndTurn);
        output.message = mimir_types::Message::assistant("ABC");
        output.goal_completion = Some(mimir_types::GoalCompletion {
            outcome: "shipped".to_string(),
            verification: "tests passed".to_string(),
        });

        app.handle_run_complete(None, &output);

        assert_eq!(app.state.view.status, "Goal completed");
        assert_eq!(app.state.transcript.turns.len(), 2);
        assert_eq!(app.state.transcript.turns[0].text_content(), "ABC");
        assert_eq!(
            app.state.transcript.turns[1].text_content(),
            "Verification notes"
        );
        assert_goal_answer_rendered_once(&mut app);
    }

    fn delivery_goal() -> mimir_types::GoalContext {
        let mut runtime = crate::goal::GoalRuntime::default();
        let prepared = runtime
            .prepare(mimir_agent::RunInput::new("Deliver the answer"), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.context().unwrap()
    }

    #[tokio::test]
    async fn retained_goal_completion_preserves_finished_tool_card() {
        use crate::runtime::controller::SessionUpdate;
        use mimir_agent::RunEvent;
        use mimir_memory::{SessionAppendItem, SessionAppendParent};
        use mimir_types::{GoalCompletionProposal, GoalDeliverable, Message};

        let mut app = app();
        let session_id = app.session.config.id.clone();
        app.memory
            .checkpoint(
                &session_id,
                &[
                    Message::user("Deliver the answer"),
                    Message::assistant("ABC"),
                ],
                &[],
            )
            .await
            .unwrap();
        let goal = delivery_goal();
        app.memory
            .append_goal_changes(&session_id, &goal)
            .await
            .unwrap();
        let projection = app.controller().projection().await.unwrap();
        app.apply_session_projection(&projection);
        app.state.begin_stream();
        let presentation =
            ToolPresentation::new(mimir_tools::ToolDisplayKind::Generic, "Finish goal");
        let start = mimir_types::ToolInvocationStart {
            tool_call_id: "finish".into(),
            tool_name: mimir_tools::tool_names::FINISH_GOAL.into(),
            input: serde_json::json!({"outcome":"shipped", "verification":"tests passed",
                "deliverable":{"kind":"existing_assistant", "messages_back":1}}),
            invocation: mimir_types::ToolInvocation {
                id: "finish".into(),
                start: presentation.clone(),
            },
        };
        let mut call = start.message();
        if let Some(mimir_types::MessageContent::Blocks(blocks)) = call.content_mut()
            && let mimir_types::ContentBlock::ToolCall { invocation, .. } = &mut blocks[0]
        {
            *invocation = None;
        }
        let committed = app
            .memory
            .append_entries(
                &session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(call)],
            )
            .await
            .unwrap();
        let mut result = Message::tool_result(
            "finish",
            mimir_tools::tool_names::FINISH_GOAL,
            "Ready for verification",
            false,
        );
        let Message::ToolResult(saved) = &mut result else {
            unreachable!()
        };
        saved.invocation_id = Some("finish".into());
        saved.presentation = Some(presentation.clone());
        app.memory
            .append_entries(
                &session_id,
                SessionAppendParent::Active,
                &[
                    SessionAppendItem::ToolStarted(start.clone()),
                    SessionAppendItem::Message(result),
                ],
            )
            .await
            .unwrap();
        let terminal = finished(
            "finish",
            mimir_tools::tool_names::FINISH_GOAL,
            "Ready for verification",
            false,
            presentation.clone(),
            None,
        );
        for event in [
            SessionEvent::Run(RunEvent::MessageCommitted {
                entry_id: committed.entry_ids[0].clone(),
            }),
            SessionEvent::Tool(ToolEvent::Started {
                invocation_id: "finish".into(),
                name: start.tool_name,
                id: start.tool_call_id,
                input: start.input,
                presentation,
            }),
            SessionEvent::Tool(ToolEvent::Finished(terminal)),
        ] {
            app.apply_session_update(Ok((
                None,
                SessionUpdate::Event {
                    event: std::sync::Arc::new(event),
                    kind: ActiveStreamKind::AgentTurn,
                    plan: None,
                },
            )))
            .await;
        }
        let checking = goal
            .controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "shipped".into(),
                    verification: "tests passed".into(),
                    deliverable: Some(GoalDeliverable::ExistingAssistant { messages_back: 1 }),
                },
            )
            .unwrap();
        app.memory
            .accept_goal_completion(&session_id, &goal, checking.revision, None)
            .await
            .unwrap()
            .unwrap();
        let mut output = output(StopReason::EndTurn);
        output.message = Message::assistant("ABC");
        output.goal_completion = goal.controller.snapshot().unwrap().completion;
        app.apply_session_update(Ok((
            None,
            SessionUpdate::Event {
                event: std::sync::Arc::new(SessionEvent::Run(RunEvent::Complete(Box::new(output)))),
                kind: ActiveStreamKind::AgentTurn,
                plan: None,
            },
        )))
        .await;
        let tools: Vec<_> = app
            .state
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .filter_map(|part| {
                if let TurnPart::Tool(tool) = part {
                    Some(tool)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            tools.len(),
            1,
            "completion must retain the admitted finish_goal card"
        );
        assert_eq!(tools[0].id, "finish");
        assert_eq!(tools[0].status, ToolStatus::Done);
        assert_goal_answer_rendered_once(&mut app);
        for (width, height) in [(80, 24), (120, 40)] {
            let area = ratatui::layout::Rect::new(0, 0, width, height);
            let mut buffer = ratatui::buffer::Buffer::empty(area);
            crate::ui::render_app_for_test(&mut app, area, &mut buffer);
            let rendered: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
            assert!(rendered.contains("Finish goal"), "{rendered}");
        }
    }

    #[tokio::test]
    async fn held_goal_answer_is_rendered_once_from_durable_transcript() {
        use crate::runtime::controller::SessionUpdate;
        use mimir_agent::RunEvent;
        use mimir_memory::{SessionAppendItem, SessionAppendParent};
        use mimir_types::Message;

        let mut app = app();
        let session_id = app.session.config.id.clone();
        app.memory
            .checkpoint(&session_id, &[Message::user("Deliver the answer")], &[])
            .await
            .unwrap();
        let projection = app.controller().projection().await.unwrap();
        app.apply_session_projection(&projection);
        app.state.begin_stream();
        let goal = delivery_goal();
        let checking = goal
            .controller
            .propose(
                1,
                mimir_types::GoalCompletionProposal {
                    outcome: "shipped".into(),
                    verification: "tests passed".into(),
                    deliverable: Some(mimir_types::GoalDeliverable::FinalAnswer {
                        text: "ABC".into(),
                    }),
                },
            )
            .unwrap();
        let committed = app
            .memory
            .accept_goal_completion(
                &session_id,
                &goal,
                checking.revision,
                Some(&Message::assistant("ABC")),
            )
            .await
            .unwrap()
            .unwrap();
        app.apply_session_update(Ok((
            None,
            SessionUpdate::Event {
                event: std::sync::Arc::new(SessionEvent::Run(RunEvent::MessageCommitted {
                    entry_id: committed.entry_ids.last().unwrap().clone(),
                })),
                kind: ActiveStreamKind::AgentTurn,
                plan: None,
            },
        )))
        .await;
        // The controller may already have persisted a queued request before the
        // frontend consumes this run's completion. It must not render that early.
        app.memory
            .append_entries(
                &session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::user("next request"))],
            )
            .await
            .unwrap();

        let mut output = output(StopReason::EndTurn);
        output.message = Message::assistant("ABC");
        output.goal_completion = Some(mimir_types::GoalCompletion {
            outcome: "shipped".to_string(),
            verification: "tests passed".to_string(),
        });
        for _ in 0..2 {
            app.apply_session_update(Ok((
                None,
                SessionUpdate::Event {
                    event: std::sync::Arc::new(SessionEvent::Run(RunEvent::Complete(Box::new(
                        output.clone(),
                    )))),
                    kind: ActiveStreamKind::AgentTurn,
                    plan: None,
                },
            )))
            .await;
            assert_eq!(app.state.view.status, "Goal completed");
            assert_eq!(app.state.transcript.turns.len(), 2);
            assert_eq!(app.state.transcript.turns[1].text_content(), "ABC");
            assert_goal_answer_rendered_once(&mut app);
        }
        let projection = app.controller().projection().await.unwrap();
        app.apply_session_projection(&projection);
        assert_eq!(app.state.transcript.turns.len(), 3);
        assert_goal_answer_rendered_once(&mut app);
    }

    fn assert_goal_answer_rendered_once(app: &mut App) {
        for (width, height) in [(80, 24), (120, 40)] {
            let area = ratatui::layout::Rect::new(0, 0, width, height);
            let mut buffer = ratatui::buffer::Buffer::empty(area);
            crate::ui::render_app_for_test(app, area, &mut buffer);
            let rendered: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
            assert_eq!(
                rendered.matches("ABC").count(),
                1,
                "{width}x{height}: {rendered}"
            );
            assert!(!rendered.contains("closing response"));
        }
    }

    #[tokio::test]
    async fn deadline_tree_navigation_completion_keeps_visible_terminal_status() {
        let mut app = app();
        app.state.begin_stream();

        app.handle_run_complete(
            Some(ActiveStreamKind::TreeNavigation),
            &output(StopReason::Deadline),
        );

        assert_eq!(app.state.view.status, "Deadline reached");
        assert!(!app.state.view.is_streaming);
    }

    #[tokio::test]
    async fn agent_text_delta_starts_streaming() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
            index: 0,
            text: "hello".to_string(),
        })));

        assert!(app.state.view.is_streaming);
        assert_eq!(
            app.state.transcript.progressing_parts(),
            [TurnPart::Text("hello".into())]
        );
        assert_eq!(app.state.view.status, "Streaming");
    }

    #[tokio::test]
    #[expect(
        clippy::single_range_in_vec_init,
        reason = "this is one selected mention span, intentionally an array containing a range"
    )]
    async fn accepted_turn_input_is_the_authoritative_user_echo() {
        let mut app = app();
        app.pending_turn_input_echo = Some(TextPart::new("original", [0..8]));

        app.state.push_user(TextPart::new("original", [0..8]));

        app.handle_agent_event(Some(SessionEvent::Turn(TurnEvent::InputAccepted {
            visible_text: "effective".to_string(),
        })));

        assert!(app.pending_turn_input_echo.is_none());
        assert_eq!(app.state.transcript.turns.len(), 1);
        assert_eq!(app.state.transcript.turns[0].text_content(), "effective");
    }

    #[tokio::test]
    async fn unexpected_agent_stream_close_commits_partial_turn() {
        let mut app = app();
        app.state.begin_stream();
        app.state.apply_stream_event(&StreamEvent::TextDelta {
            index: 0,
            text: "partial".to_string(),
        });

        app.handle_agent_event(None);

        assert!(!app.state.view.is_streaming);
        assert_eq!(app.state.view.status, "Ready");
        assert_eq!(app.state.transcript.turns.len(), 1);
        assert_eq!(app.state.transcript.turns[0].text_content(), "partial");
    }

    #[tokio::test]
    async fn tree_navigation_terminal_failures_finish_stream() {
        let mut cancelled = app();
        cancelled.state.begin_stream();
        cancelled.handle_agent_event(Some(SessionEvent::Tree(TreeEvent::NavigationFinished(
            TreeNavigationOutcome::Cancelled,
        ))));

        assert!(!cancelled.state.view.is_streaming);
        assert_eq!(cancelled.state.view.status, "Operation aborted");

        let mut failed = app();
        failed.state.begin_stream();
        failed.handle_agent_event(Some(SessionEvent::Tree(TreeEvent::NavigationFinished(
            TreeNavigationOutcome::Failed("navigation failed".to_string()),
        ))));

        assert!(!failed.state.view.is_streaming);
        assert_eq!(failed.state.view.status, "Error");
        assert_eq!(
            failed.state.transcript.turns[0].text_content(),
            "Error: navigation failed"
        );
    }

    #[tokio::test]
    async fn usage_events_keep_cumulative_usage_after_turn_completion() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Usage(UsageEvent::Cumulative {
            request: mimir_types::Usage::default(),
            cumulative: mimir_types::Usage {
                input_tokens: 104_000,
                output_tokens: 3_300,
                reasoning_tokens: 1_100,
                cache_read_tokens: 21_000,
                ..Default::default()
            },
        })));
        app.handle_agent_event(Some(SessionEvent::Turn(TurnEvent::Completed {
            turn: 3,
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 10_000,
                output_tokens: 1_800,
                reasoning_tokens: 0,
                cache_read_tokens: 9_500,
                total_tokens: 11_800,
                provider_usage: serde_json::Value::Null,
                ..Default::default()
            },
        })));

        assert_eq!(app.state.stats.cumulative_input_tokens, 104_000);
        assert_eq!(app.state.stats.cumulative_output_tokens, 3_300);
        assert_eq!(app.state.stats.cumulative_reasoning_tokens, 1_100);
        assert_eq!(app.state.stats.cache_read_tokens, 21_000);
        assert_eq!(app.state.stats.cache_prompt_tokens, 104_000);
        assert_eq!(app.state.stats.last_cache_read_tokens, 9_500);
        assert_eq!(app.state.stats.last_cache_prompt_tokens, 10_000);
    }

    #[tokio::test]
    async fn context_snapshot_updates_footer_stats() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                turn: 2,
                message_count: 11,
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 15_700,
                    confirmed_prompt_tokens: 13_200,
                    estimated_tail_tokens: 2_500,
                    provider_confirmed: true,
                },

                system_prompt_tokens: 8_000,
                tool_definitions_tokens: 2_000,
                conversation_history_tokens: 4_500,
                tool_results_tokens: 1_200,
                attachments_tokens: 0,
                context_window: 200_000,
                tool_result_chars: 49_800,
                tool_results_by_tool: Vec::new(),
            },
        ))));

        assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 15_700);
        assert_eq!(
            app.state.stats.context_usage.confirmed_prompt_tokens,
            13_200
        );
        assert_eq!(app.state.stats.context_usage.estimated_tail_tokens, 2_500);
        assert_eq!(app.state.stats.context_message_count, 11);
        assert_eq!(app.state.stats.context_window, 200_000);
        assert_eq!(app.state.stats.tool_result_chars, 49_800);
    }

    #[tokio::test]
    async fn completed_turn_usage_does_not_replace_active_context_snapshot() {
        let mut app = app();
        app.state.stats.context_window = 1_000;
        app.state.stats.context_usage.used_prompt_tokens = 999;
        app.handle_agent_event(Some(SessionEvent::Turn(
            mimir_agent::events::TurnEvent::Completed {
                turn: 1,
                stop_reason: mimir_types::StopReason::EndTurn,
                usage: mimir_types::Usage {
                    input_tokens: 700,
                    ..Default::default()
                },
            },
        )));
        assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 999);

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                turn: 2,
                message_count: 1,
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 720,
                    confirmed_prompt_tokens: 700,
                    estimated_tail_tokens: 20,
                    provider_confirmed: true,
                },
                context_window: 1_000,
                ..ContextSnapshot::default()
            },
        ))));
        assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 720);
    }

    #[tokio::test]
    async fn checkpoint_events_update_one_typed_notice_and_clear_active_state() {
        let mut app = app();
        let event = |phase| HistoryCheckpointEvent {
            checkpoint_id: (phase == HistoryCheckpointPhase::Applied)
                .then(|| "checkpoint-1".to_string()),
            trigger: mimir_memory::SessionCompactionTrigger::Manual,
            phase,
            reason: None,

            duration_ms: None,
            execution: None,
        };

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Checkpoint(
            event(HistoryCheckpointPhase::Running),
        ))));
        assert!(app.state.checkpoint.active().is_some());
        assert_eq!(app.state.transcript.turns.len(), 1);

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Checkpoint(
            event(HistoryCheckpointPhase::Applied),
        ))));
        assert!(app.state.checkpoint.active().is_none());
        assert_eq!(app.state.transcript.turns.len(), 1);
        assert!(matches!(
            app.state.transcript.turns[0].parts[0],
            TurnPart::Checkpoint(ref notice) if notice.phase == HistoryCheckpointPhase::Applied
        ));
    }

    #[tokio::test]
    async fn tool_result_compaction_attaches_to_progressing_tool_by_id() {
        let mut app = app();
        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        ));

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                mimir_agent::events::ToolResultCompactionStage::OutputCap,
                "Read",
                12_000,
                1_200,
                "generic-char-cap",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        ))));

        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].tool_call_id.as_deref(),
            Some("tool-1")
        );
    }

    #[tokio::test]
    async fn tool_result_compaction_attaches_to_committed_tool_by_id() {
        let mut app = app();
        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        ));
        app.state.finish_tool(&finished(
            "tool-1",
            "Read",
            "1  fn main() {}",
            false,
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
            None,
        ));
        app.state.commit_assistant();

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                mimir_agent::events::ToolResultCompactionStage::OutputCap,
                "Read",
                12_000,
                1_200,
                "structured-cap-profile",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        ))));

        let tool = tool_part(&app.state.transcript.turns[0].parts[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].stage,
            mimir_agent::events::ToolResultCompactionStage::OutputCap
        );
    }

    #[tokio::test]
    async fn tool_finished_event_matches_by_id() {
        let mut app = app();

        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        ));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(finished(
            "tool-1",
            "OtherName",
            "done",
            false,
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
            Some(Duration::from_millis(12)),
        )))));

        assert_eq!(app.state.transcript.progressing_parts().len(), 1);
        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output(), Some("done".into()));
    }

    #[tokio::test]
    async fn tool_finished_event_uses_typed_output_profile() {
        let mut app = app();
        let output_profile = ToolOutputProfile::FileRead(mimir_tools::FileReadProfile {
            files: vec![mimir_tools::FileReadEntry {
                path: "src/main.rs".to_string(),
                include_anchors: false,
                file_hash: "file-hash".to_string(),
                start_line: Some(1),
                end_line: Some(2),
                total_lines: 10,
                lines_returned: 2,
                requested_start_line: Some(1),
                requested_end_line: Some(2),
                content_fingerprint: "file-fingerprint".to_string(),
            }],
            content_fingerprint: "result-fingerprint".to_string(),
        });

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
            invocation_id: "invocation-1".into(),
            id: "tool-1".to_string(),
            name: "read_file".to_string(),
            input: serde_json::json!({ "paths": ["src/main.rs"] }),
            presentation: ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(
            crate::state::finished_tool_for_test(
                "tool-1",
                "read_file",
                "file body",
                false,
                output_profile.clone(),
                ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
                Some(Duration::from_millis(3)),
            ),
        ))));

        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.output_profile.as_ref(), Some(&output_profile));
    }

    #[tokio::test]
    async fn capability_tool_approval_projects_before_execution_and_settles_without_fake_tool() {
        use mimir_tools::ask_user::{AskUserOption, AskUserQuestion};
        let mut app = app();
        for (index, answer) in [true, false].into_iter().enumerate() {
            let id = format!("approval:call-{index}");
            app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ApprovalRequested {
                id: id.clone(),
                name: "diagnostics".into(),
                questions: vec![AskUserQuestion {
                    id: "approve_tool_execution".into(),
                    prompt: "Allow diagnostics for src/main.rs?".into(),
                    allow_multiple: false,
                    options: vec![
                        AskUserOption {
                            label: "Approve".into(),
                            description: "Run once".into(),
                        },
                        AskUserOption {
                            label: "Deny".into(),
                            description: "Do not run".into(),
                        },
                    ],
                }],
            })));
            assert_eq!(app.state.transcript.active_requests().len(), 1);
            assert!(
                app.state
                    .transcript
                    .active_user_request()
                    .unwrap()
                    .current_question_prompt()
                    .unwrap()
                    .contains("src/main.rs")
            );
            assert!(app.state.transcript.progressing_parts().is_empty());
            if answer {
                app.state
                    .transcript
                    .select_highlighted_user_request_option();
                app.state.transcript.commit_current_user_request_answer();
                let response = app
                    .state
                    .transcript
                    .selected_user_request_response()
                    .unwrap();
                app.state.transcript.promote_answered_user_request(response);
                assert!(app.state.transcript.active_requests().is_empty());
            }
            for _ in 0..2 {
                app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ApprovalSettled {
                    id: id.clone(),
                })));
                assert!(app.state.transcript.active_requests().is_empty());
                assert!(app.state.transcript.progressing_parts().is_empty());
            }
        }
    }
    #[tokio::test]
    async fn provisional_completion_changes_only_status_until_finished_hydrates_row() {
        let mut app = app();
        for (id, name) in [
            ("fast", "read_file"),
            ("blocked", "search_contents_by_grep"),
        ] {
            app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
                invocation_id: "invocation-2".into(),
                id: id.to_string(),
                name: name.to_string(),
                input: serde_json::json!({ "path": "src" }),
                presentation: ToolPresentation::new(
                    mimir_types::ToolDisplayKind::Generic,
                    "Test tool",
                ),
            })));
        }

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::CompletionStatus {
            id: "fast".to_string(),
            is_error: false,
        })));

        let parts = app.state.transcript.progressing_parts();
        assert_eq!(tool_part(&parts[0]).status, ToolStatus::Done);
        assert_eq!(tool_part(&parts[0]).output(), None);
        assert_eq!(tool_part(&parts[1]).status, ToolStatus::Running);
        assert_eq!(app.state.stats.tool_count, 2);

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(finished(
            "fast",
            "read_file",
            "hydrated output",
            false,
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
            Some(Duration::from_millis(7)),
        )))));

        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output(), Some("hydrated output".into()));
        assert_eq!(tool.duration_ms, Some(7));
        assert_eq!(app.state.stats.tool_count, 2);
    }

    #[tokio::test]
    async fn duplicate_tool_events_by_id_do_not_duplicate_progressing_blocks() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
            invocation_id: "invocation-3".into(),
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input: serde_json::json!({ "file_path": "src/main.rs" }),
            presentation: ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
            invocation_id: "invocation-4".into(),
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input: serde_json::json!({ "file_path": "src/lib.rs" }),
            presentation: ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(finished(
            "tool-1",
            "Read",
            "first",
            false,
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
            Some(Duration::from_millis(12)),
        )))));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(finished(
            "tool-1",
            "Read",
            "second",
            true,
            ToolPresentation::new(mimir_types::ToolDisplayKind::Generic, "Test tool"),
            Some(Duration::from_millis(20)),
        )))));

        assert_eq!(app.state.transcript.progressing_parts().len(), 1);
        assert_eq!(app.state.stats.tool_count, 1);
        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output(), Some("first".into()));
    }
}
