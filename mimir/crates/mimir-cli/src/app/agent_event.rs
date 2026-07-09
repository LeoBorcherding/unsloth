use cersei_agent::events::{LifecycleEvent, SessionEvent, StreamEvent, TreeNavigationOutcome};
use cersei_tools::ToolDisplayKind;

use super::{AgentTurnInterruption, App};
use crate::events::{
    CumulativeUsage as EventCumulativeUsage, EventOutcome, ToolFinished, ToolStarted,
};
use crate::session::ActiveStreamKind;
use crate::state::{CumulativeUsage, InputMode, ToolFinishedUpdate, ToolStartedUpdate};

impl App {
    #[cfg(test)]
    pub(super) fn handle_agent_event(&mut self, event: Option<SessionEvent>) {
        block_on_ready(
            self.handle_agent_event_for_stream(Some(ActiveStreamKind::AgentTurn), event),
        );
    }

    pub(super) async fn handle_agent_event_for_stream(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        event: Option<SessionEvent>,
    ) {
        let Some(event) = event else {
            self.handle_agent_stream_closed(stream_kind);
            return;
        };

        self.handle_event_outcome(stream_kind, EventOutcome::from_event(&event))
            .await;
    }

    fn handle_agent_stream_closed(&mut self, stream_kind: Option<ActiveStreamKind>) {
        let stream_kind = stream_kind.unwrap_or(ActiveStreamKind::AgentTurn);
        if stream_kind == ActiveStreamKind::AgentTurn && self.continue_stream_rewind_after_cancel()
        {
            return;
        }
        if !self.state.view.is_streaming {
            return;
        }
        match stream_kind {
            ActiveStreamKind::AgentTurn => {
                self.finish_agent_turn();
                self.mark_agent_turn_cancelled();
            }
            ActiveStreamKind::ContextCompaction => {
                self.state.view.finish_stream("Ready");
            }
            ActiveStreamKind::TreeNavigation => {
                let status = if self.take_stream_rewind_prompt().is_some() {
                    "Operation aborted"
                } else {
                    "Ready"
                };
                self.state.view.finish_stream(status);
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "event routing stays centralized to keep outcome handling exhaustive"
    )]
    async fn handle_event_outcome(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        outcome: EventOutcome<'_>,
    ) {
        match outcome {
            EventOutcome::ContentBlockStart {
                index,
                block_type,
                id,
                name,
                presentation,
                provider_data,
            } => self
                .state
                .apply_stream_event(&StreamEvent::ContentBlockStart {
                    index,
                    block_type: block_type.to_string(),
                    id: id.map(ToString::to_string),
                    name: name.map(ToString::to_string),
                    presentation: presentation.cloned(),
                    provider_data: provider_data.clone(),
                }),
            EventOutcome::TextDelta { index, text } => {
                self.state.apply_stream_event(&StreamEvent::TextDelta {
                    index,
                    text: text.to_string(),
                });
            }
            EventOutcome::ThinkingDelta {
                index,
                thinking,
                kind,
            } => self.state.apply_stream_event(&StreamEvent::ThinkingDelta {
                index,
                thinking: thinking.to_string(),
                kind,
            }),
            EventOutcome::InputJsonDelta {
                index,
                partial_json,
            } => self.state.apply_stream_event(&StreamEvent::InputJsonDelta {
                index,
                partial_json: partial_json.to_string(),
            }),
            EventOutcome::ContentBlockStop { index } => self
                .state
                .apply_stream_event(&StreamEvent::ContentBlockStop { index }),
            EventOutcome::ToolStarted(tool) => self.handle_tool_started(tool),
            EventOutcome::ToolFinished(tool) => self.handle_tool_finished(tool),
            EventOutcome::ToolResultCompacted(compaction) => {
                self.state.apply_tool_result_compaction(compaction.clone());
            }
            EventOutcome::PlanSubmitted(plan) | EventOutcome::PlanUpdated(plan) => {
                self.handle_plan_proposal(plan.id, plan.session_id, plan.plan)
                    .await;
            }
            EventOutcome::ModeSelected { mode_selection, .. } => {
                self.sync_input_mode_to_session_mode(mode_selection.session_mode());
            }
            EventOutcome::TurnCompleted { usage, .. } => self.handle_turn_completed(usage),
            EventOutcome::ContextSnapshot(snapshot) => {
                self.state.stats.update_context_snapshot(snapshot);
                self.state.request_redraw();
            }
            EventOutcome::ContextCompactionStarted(_) => self.state.begin_context_compaction(),
            EventOutcome::ContextCompactionCompleted(outcome) => {
                self.state.complete_context_compaction(outcome.clone());
            }
            EventOutcome::ContextProjection(projection) => {
                if let Err(error) = self.apply_session_projection(projection) {
                    self.state.fail_stream(error.to_string());
                } else {
                    self.state.set_status("Context compacted");
                }
            }
            EventOutcome::TreeNavigationFinished(outcome) => {
                self.handle_tree_navigation_finished(outcome);
            }
            EventOutcome::CumulativeUsage(usage) => self.handle_cumulative_usage(usage),
            EventOutcome::RunStatus(status) => self.state.set_status(status),
            EventOutcome::ModelRetryScheduled(retry) => {
                self.state
                    .view
                    .set_model_retry(retry.attempt, retry.max_attempts, retry.delay);
            }
            EventOutcome::RunError(message) => {
                if stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) == ActiveStreamKind::AgentTurn
                {
                    self.active_agent_turn_interruption = AgentTurnInterruption::None;
                    if self.continue_stream_rewind_after_cancel() {
                        return;
                    }
                    if self.finish_agent_turn_cancel() {
                        return;
                    }
                    self.mark_agent_turn_cancelled();
                }
                self.restore_plan_review_after_refinement_failure();
                self.state.fail_stream(message);
            }
            EventOutcome::RunComplete(output) => {
                self.handle_run_complete(stream_kind, output).await;
            }
            EventOutcome::ModelResponseStarted { .. } => self.state.view.clear_model_retry(),
            EventOutcome::TurnStarted { .. }
            | EventOutcome::ModelRequestStarted(_)
            | EventOutcome::TokenWarning
            | EventOutcome::Lifecycle(
                LifecycleEvent::Loaded { .. } | LifecycleEvent::Saved { .. },
            ) => {}
        }
    }

    fn handle_tool_started(&mut self, tool: ToolStarted<'_>) {
        self.state.start_tool(ToolStartedUpdate::from_arguments(
            tool.id,
            tool.name,
            tool.input,
            tool.presentation.clone(),
        ));
    }

    fn handle_tool_finished(&mut self, tool: ToolFinished<'_>) {
        let refresh_status = tool.presentation.display_kind == ToolDisplayKind::Status;
        let update = ToolFinishedUpdate::from_event(
            tool.id,
            tool.name,
            tool.result,
            tool.is_error,
            tool.output_profile.clone(),
            tool.presentation.clone(),
            Some(tool.duration),
        )
        .with_persisted_details(tool.details);
        self.state.finish_tool(&update);
        if refresh_status {
            self.refresh_status_from_session();
        }
    }

    pub(super) fn sync_input_mode_to_session_mode(
        &mut self,
        session_mode: cersei_agent::SessionMode,
    ) {
        match session_mode {
            cersei_agent::SessionMode::Plan if !self.state.is_plan_mode() => {
                self.set_input_mode(InputMode::Plan);
                self.state.plan.begin_planning();
                self.state.request_redraw();
            }
            cersei_agent::SessionMode::Build if self.state.is_plan_mode() => {
                self.set_input_mode(InputMode::Chat);
                self.state.plan.finish_planning();
                self.state.request_redraw();
            }
            cersei_agent::SessionMode::Plan | cersei_agent::SessionMode::Build => {}
        }
    }

    fn handle_turn_completed(&mut self, usage: &cersei_types::Usage) {
        self.state.stats.record_turn_usage(usage);
        self.state.request_redraw();
    }

    fn handle_cumulative_usage(&mut self, usage: EventCumulativeUsage) {
        self.state.stats.update_cumulative_usage(CumulativeUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            cache_prompt_tokens: usage.cache_prompt_tokens,
            cost_usd: usage.cumulative_cost,
        });
        self.state.request_redraw();
    }

    fn handle_tree_navigation_finished(&mut self, outcome: &TreeNavigationOutcome) {
        let stream_rewind_prompt = self.take_stream_rewind_prompt();
        let was_stream_rewind = stream_rewind_prompt.is_some();
        match outcome {
            TreeNavigationOutcome::Succeeded {
                projection,
                editor_text,
            } => {
                if let Err(error) = self.apply_session_projection(projection) {
                    self.state.fail_stream(error.to_string());
                    return;
                }
                if let Some(editor_text) =
                    editor_text.as_deref().or(stream_rewind_prompt.as_deref())
                {
                    self.state.restore_prompt_text(editor_text);
                }
                let status = if was_stream_rewind {
                    "Stream rewound"
                } else {
                    "Tree branch selected"
                };
                self.state.view.finish_stream(status);
                self.state.set_status(status);
            }
            TreeNavigationOutcome::Cancelled => {
                self.state.view.finish_stream("Operation aborted");
                self.state.set_status("Operation aborted");
            }
            TreeNavigationOutcome::Failed(message) => {
                self.state.fail_stream(message);
            }
        }
    }

    async fn handle_run_complete(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        output: &cersei_agent::AgentOutput,
    ) {
        match stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) {
            ActiveStreamKind::AgentTurn => {
                if self.continue_stream_rewind_after_cancel() {
                    return;
                }
                let cancelled = output.stop_reason == cersei_types::StopReason::Cancelled;
                if output.stop_reason == cersei_types::StopReason::EndTurn {
                    self.complete_implementing_plan().await;
                }
                self.finish_agent_turn();
                if cancelled {
                    self.state.set_status("Operation aborted");
                    self.mark_agent_turn_cancelled();
                } else {
                    self.clear_stream_control();
                }
            }
            ActiveStreamKind::ContextCompaction | ActiveStreamKind::TreeNavigation => {
                if output.stop_reason == cersei_types::StopReason::Cancelled {
                    self.state.view.finish_stream("Operation aborted");
                } else {
                    self.state.view.finish_stream("Ready");
                }
            }
        }
    }

    fn finish_agent_turn(&mut self) {
        let work_duration = self.state.stream_elapsed();
        let append_work_duration =
            self.active_agent_turn_interruption == AgentTurnInterruption::None;
        if self.state.commit_assistant() && append_work_duration {
            self.state
                .transcript
                .append_work_duration_to_latest_assistant(work_duration);
        }
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        self.handle_assistant_completion();
        self.session_active_leaf = cersei_memory::SessionLeafTarget::Default;
    }

    fn restore_plan_review_after_refinement_failure(&mut self) {
        if self.state.plan.restore_review_pending_after_refinement() {
            self.sync_runtime_plan_artifact();
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_agent_turn_for_test(&mut self) {
        self.finish_agent_turn();
    }
}

#[cfg(test)]
fn block_on_ready<F>(future: F) -> F::Output
where
    F: std::future::Future,
{
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    struct NoopWake;

    impl Wake for NoopWake {
        fn wake(self: Arc<Self>) {}
    }

    let waker = Waker::from(Arc::new(NoopWake));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("test event handler future unexpectedly yielded"),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cersei_agent::events::{
        ContextCompactionOutcome, ContextCompactionStart, ContextEvent, ContextSnapshot,
        SessionEvent, StreamEvent, ToolEvent, ToolResultCompaction, TurnEvent, UsageEvent,
    };
    use cersei_agent::{ContextCompactionStatus, ContextCompactionStrategy, ContextTokenBreakdown};
    use cersei_tools::{ToolOutputProfile, ToolPresentation};
    use cersei_types::{StopReason, Usage};

    use super::super::events::EventHandler;
    use super::*;
    use crate::state::{ToolCall, ToolStatus, TurnPart, TurnRole};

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
            | TurnPart::Compaction(_)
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
    ) -> ToolFinishedUpdate {
        ToolFinishedUpdate::from_event(
            id,
            name,
            output,
            is_error,
            ToolOutputProfile::default(),
            presentation,
            duration,
        )
    }

    #[test]
    fn agent_text_delta_starts_streaming() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
            index: 0,
            text: "hello".to_string(),
        })));

        assert!(app.state.view.is_streaming);
        assert_eq!(
            app.state.transcript.progressing_parts(),
            [TurnPart::Text("hello".to_string())]
        );
        assert_eq!(app.state.view.status, "Streaming");
    }

    #[test]
    fn usage_events_keep_cumulative_usage_after_turn_completion() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Usage(UsageEvent::Cumulative {
            turn_cost: 0.4,
            cumulative_cost: 1.2,
            input_tokens: 104_000,
            output_tokens: 3_300,
            reasoning_tokens: 1_100,
            cache_read_tokens: 21_000,
            cache_write_tokens: 0,
            cache_prompt_tokens: 100_000,
        })));
        app.handle_agent_event(Some(SessionEvent::Turn(TurnEvent::Completed {
            turn: 3,
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 15_700,
                output_tokens: 1_800,
                reasoning_tokens: 0,
                total_tokens: 17_500,
                cost_usd: None,
                provider_usage: serde_json::json!({
                    "cache_read_tokens": 9_500,
                    "cache_prompt_tokens": 10_000,
                }),
            },
        })));

        assert_eq!(app.state.stats.cumulative_input_tokens, 104_000);
        assert_eq!(app.state.stats.cumulative_output_tokens, 3_300);
        assert_eq!(app.state.stats.cumulative_reasoning_tokens, 1_100);
        assert_eq!(app.state.stats.cache_read_tokens, 21_000);
        assert_eq!(app.state.stats.cache_prompt_tokens, 100_000);
        assert_eq!(app.state.stats.last_cache_read_tokens, 9_500);
        assert_eq!(app.state.stats.last_cache_prompt_tokens, 10_000);
        assert_eq!(app.state.stats.last_cache_hit_rate_tenths(), Some(950));
        assert!((app.state.stats.cost_usd - 1.2).abs() < f64::EPSILON);
    }

    #[test]
    fn context_snapshot_updates_footer_stats() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                turn: 2,
                message_count: 11,
                token_estimate: 15_700,

                request_token_estimate: 17_000,
                output_reserve_tokens: 1_300,
                system_prompt_tokens: 8_000,
                tool_definitions_tokens: 2_000,
                conversation_history_tokens: 4_500,
                tool_results_tokens: 1_200,
                attachments_tokens: 0,
                input_token_estimate: 13_200,
                output_token_estimate: 2_500,
                context_window: 200_000,
                tool_result_chars: 49_800,
                tool_results_by_tool: Vec::new(),
            },
        ))));

        assert_eq!(app.state.stats.context_token_estimate, 15_700);
        assert_eq!(app.state.stats.context_input_token_estimate, 13_200);
        assert_eq!(app.state.stats.context_output_token_estimate, 2_500);
        assert_eq!(app.state.stats.context_message_count, 11);
        assert_eq!(app.state.stats.context_window, 200_000);
        assert_eq!(app.state.stats.tool_result_chars, 49_800);
    }

    #[test]
    fn compaction_events_show_activity_and_insert_notice() {
        let mut app = app();

        app.state.apply_stream_event(&StreamEvent::TextDelta {
            index: 0,
            text: "answer before compaction".to_string(),
        });
        app.handle_agent_event(Some(SessionEvent::Context(
            ContextEvent::CompactionStarted(ContextCompactionStart {
                turn: 2,
                tokens_before: 233_509,
                messages_before: 44,
                context_window: 200_000,
            }),
        )));

        assert!(app.state.view.is_streaming);
        assert!(app.state.view.compacting_context);
        assert_eq!(app.state.view.status, "Compacting context");

        app.handle_agent_event(Some(SessionEvent::Context(
            ContextEvent::CompactionCompleted(ContextCompactionOutcome {
                turn: 2,
                tokens_before: 233_509,
                tokens_after: 21_004,
                input_token_estimate: 18_000,
                output_token_estimate: 3_004,
                messages_before: 44,
                messages_after: 11,
                context_window: 200_000,
                kept_message_count: 2,
                kept_token_estimate: 512,
                status: ContextCompactionStatus::Succeeded,
                reason: None,
                strategy: Some(ContextCompactionStrategy::LlmSummary),

                compact_start: 3,
                first_kept_entry_id: Some("entry-10".to_string()),
                summary_only: false,
                previous_summary: true,
                session_state: true,
                before_breakdown: ContextTokenBreakdown {
                    total_tokens: 233_509,
                    system_prompt_tokens: 8_000,
                    tool_definitions_tokens: 6_000,
                    conversation_history_tokens: 200_000,
                    tool_results_tokens: 19_509,
                    attachments_tokens: 0,

                    output_reserve_tokens: 0,
                },
                after_breakdown: ContextTokenBreakdown {
                    total_tokens: 21_004,
                    system_prompt_tokens: 8_000,
                    tool_definitions_tokens: 6_000,
                    conversation_history_tokens: 7_004,
                    tool_results_tokens: 0,
                    attachments_tokens: 0,

                    output_reserve_tokens: 0,
                },
                summary: "Kept the important context.".to_string(),
            }),
        )));

        assert!(app.state.view.is_streaming);
        assert!(!app.state.view.compacting_context);
        assert_eq!(app.state.transcript.turns.len(), 2);
        assert_eq!(app.state.transcript.turns[0].role, TurnRole::Assistant);
        assert!(matches!(
            app.state.transcript.turns[1].parts[0],
            TurnPart::Compaction(_)
        ));
        assert_eq!(app.state.stats.context_token_estimate, 21_004);
        assert_eq!(app.state.stats.context_input_token_estimate, 18_000);
        assert_eq!(app.state.stats.context_output_token_estimate, 3_004);
        assert_eq!(app.state.stats.context_message_count, 11);
        assert_eq!(app.state.stats.context_window, 200_000);

        app.handle_agent_event(Some(SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                turn: 2,
                message_count: 12,
                token_estimate: 22_000,

                request_token_estimate: 24_000,
                output_reserve_tokens: 2_000,
                system_prompt_tokens: 8_000,
                tool_definitions_tokens: 6_000,
                conversation_history_tokens: 8_000,
                tool_results_tokens: 0,
                attachments_tokens: 0,
                input_token_estimate: 19_000,
                output_token_estimate: 3_000,
                context_window: 200_000,
                tool_result_chars: 0,
                tool_results_by_tool: Vec::new(),
            },
        ))));

        assert_eq!(app.state.stats.context_token_estimate, 22_000);
        assert_eq!(app.state.stats.context_input_token_estimate, 19_000);
        assert_eq!(app.state.stats.context_output_token_estimate, 3_000);
        assert_eq!(app.state.stats.context_message_count, 12);
    }

    #[test]
    fn tool_result_compaction_attaches_to_progressing_tool_by_id() {
        let mut app = app();
        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        ));

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                cersei_agent::events::ToolResultCompactionStage::OutputCap,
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

    #[test]
    fn tool_result_compaction_attaches_to_committed_tool_by_id() {
        let mut app = app();
        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        ));
        app.state.finish_tool(&finished(
            "tool-1",
            "Read",
            "1  fn main() {}",
            false,
            ToolPresentation::default(),
            None,
        ));
        app.state.commit_assistant();

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                cersei_agent::events::ToolResultCompactionStage::OutputCap,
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
            cersei_agent::events::ToolResultCompactionStage::OutputCap
        );
    }

    #[test]
    fn tool_finished_event_matches_by_id() {
        let mut app = app();

        app.state.start_tool(started(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        ));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished {
            id: "tool-1".to_string(),
            name: "OtherName".to_string(),
            result: "done".to_string(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::default(),
            duration: Duration::from_millis(12),
        })));

        assert_eq!(app.state.transcript.progressing_parts().len(), 1);
        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output_full(), Some("done"));
    }

    #[test]
    fn tool_finished_event_uses_typed_output_profile() {
        let mut app = app();
        let output_profile = ToolOutputProfile::FileRead(cersei_tools::FileReadProfile {
            files: vec![cersei_tools::FileReadEntry {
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
            id: "tool-1".to_string(),
            name: "read_file".to_string(),
            input: serde_json::json!({ "paths": ["src/main.rs"] }),
            presentation: ToolPresentation::default(),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished {
            id: "tool-1".to_string(),
            name: "read_file".to_string(),
            result: "file body".to_string(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: output_profile.clone(),
            presentation: ToolPresentation::default(),
            duration: Duration::from_millis(3),
        })));

        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.output_profile.as_ref(), Some(&output_profile));
    }

    #[test]
    fn duplicate_tool_events_by_id_do_not_duplicate_progressing_blocks() {
        let mut app = app();

        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input: serde_json::json!({ "file_path": "src/main.rs" }),
            presentation: ToolPresentation::default(),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input: serde_json::json!({ "file_path": "src/lib.rs" }),
            presentation: ToolPresentation::default(),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            result: "first".to_string(),
            is_error: false,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::default(),
            duration: Duration::from_millis(12),
        })));
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            result: "second".to_string(),
            is_error: true,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::default(),
            duration: Duration::from_millis(20),
        })));

        assert_eq!(app.state.transcript.progressing_parts().len(), 1);
        assert_eq!(app.state.stats.tool_count, 1);
        let tool = tool_part(&app.state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output_full(), Some("first"));
    }
}
