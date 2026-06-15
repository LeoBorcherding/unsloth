use cersei::events::{
    ContextEvent, LifecycleEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent,
    TurnEvent, UsageEvent,
};
use cersei::tools::ToolDisplayKind;
use cersei::types::PlanProposal;

use super::AppState;

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct AppliedSessionEvent {
    pub(crate) completed: bool,
    pub(crate) plan_proposal: Option<SessionPlanProposal>,
    pub(crate) todos_changed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SessionPlanProposal {
    pub(crate) session_id: String,
    pub(crate) plan: PlanProposal,
}

impl AppState {
    pub(crate) fn apply_session_event(&mut self, event: SessionEvent) -> AppliedSessionEvent {
        let mut applied = AppliedSessionEvent::default();

        match event {
            SessionEvent::Stream(StreamEvent::TextDelta(text)) => self.push_text_delta(&text),
            SessionEvent::Stream(StreamEvent::ThinkingDelta(text)) => {
                self.push_thinking_delta(&text);
            }
            SessionEvent::Tool(ToolEvent::Started {
                name,
                id,
                input,
                presentation,
            }) => {
                self.start_tool(id, name, &input, presentation);
            }
            SessionEvent::Tool(ToolEvent::Finished {
                name,
                id,
                result,
                is_error,
                details,
                presentation,
                duration,
            }) => {
                applied.todos_changed = presentation.display_kind == ToolDisplayKind::Todo;
                self.finish_tool(
                    &id,
                    &name,
                    &result,
                    is_error,
                    &details,
                    presentation,
                    Some(duration),
                );
            }
            SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => {
                self.apply_tool_result_compaction(compaction);
            }
            SessionEvent::Run(RunEvent::Status(status)) => self.set_status(status),
            SessionEvent::Usage(UsageEvent::Cumulative {
                cumulative_cost,
                input_tokens,
                output_tokens,
                ..
            }) => self.update_cumulative_usage(input_tokens, output_tokens, cumulative_cost),
            SessionEvent::Turn(TurnEvent::Completed { usage, .. }) => {
                self.update_last_turn_usage(usage.input_tokens, usage.output_tokens);
            }
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => {
                self.update_context_snapshot(&snapshot);
            }
            SessionEvent::Context(ContextEvent::CompactionStarted(_)) => {
                self.begin_context_compaction();
            }
            SessionEvent::Context(ContextEvent::CompactionFinished(result)) => {
                self.finish_context_compaction(result);
            }
            SessionEvent::Run(RunEvent::Error(message)) => self.fail_stream(message),
            SessionEvent::Run(RunEvent::Complete(_)) => {
                applied.completed = true;
                self.commit_assistant();
            }
            SessionEvent::Plan(
                PlanEvent::Submitted {
                    session_id, plan, ..
                }
                | PlanEvent::Updated {
                    session_id, plan, ..
                },
            ) => {
                applied.plan_proposal = Some(SessionPlanProposal { session_id, plan });
            }
            SessionEvent::Plan(PlanEvent::ModeNudged(_))
            | SessionEvent::Turn(
                TurnEvent::Started { .. }
                | TurnEvent::ModelRequestStarted { .. }
                | TurnEvent::ModelResponseStarted { .. },
            )
            | SessionEvent::Context(ContextEvent::TokenWarning { .. })
            | SessionEvent::Lifecycle(
                LifecycleEvent::Loaded { .. } | LifecycleEvent::Saved { .. },
            ) => {}
        }

        applied
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cersei::events::{
        ContextCompactionResult, ContextCompactionStart, ContextEvent, ContextSnapshot, PlanEvent,
        SessionEvent, StreamEvent, ToolEvent, ToolResultCompaction, TurnEvent, UsageEvent,
    };
    use cersei::tools::ToolPresentation;
    use cersei::types::{PlanProposal, StopReason, Usage};

    use crate::state::{AppState, ToolCall, ToolStatus, TurnPart, TurnRole};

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
    fn agent_text_delta_starts_streaming() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::Stream(StreamEvent::TextDelta(
            "hello".to_string(),
        )));

        assert!(state.view.is_streaming);
        assert_eq!(
            state.transcript.progressing_parts(),
            [TurnPart::Text("hello".to_string())]
        );
        assert_eq!(state.view.status, "Streaming");
    }

    #[test]
    fn usage_events_keep_cumulative_and_last_turn_separate() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::Usage(UsageEvent::Cumulative {
            turn_cost: 0.4,
            cumulative_cost: 1.2,
            input_tokens: 104_000,
            output_tokens: 3_300,
        }));
        state.apply_session_event(SessionEvent::Turn(TurnEvent::Completed {
            turn: 3,
            stop_reason: StopReason::EndTurn,
            usage: Usage {
                input_tokens: 15_700,
                output_tokens: 1_800,
                total_tokens: 17_500,
                cost_usd: None,
                provider_usage: serde_json::Value::Null,
            },
        }));

        assert_eq!(state.stats.cumulative_input_tokens, 104_000);
        assert_eq!(state.stats.cumulative_output_tokens, 3_300);
        assert_eq!(state.stats.last_input_tokens, 15_700);
        assert_eq!(state.stats.last_output_tokens, 1_800);
        assert!((state.stats.cost_usd - 1.2).abs() < f64::EPSILON);
    }

    #[test]
    fn context_snapshot_updates_footer_stats() {
        let mut state = AppState::new();

        state.apply_session_event(SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                turn: 2,
                message_count: 11,
                token_estimate: 15_700,
                context_window: 200_000,
                tool_result_chars: 49_800,
                tool_result_budget: 50_000,
                compression_level: "off".to_string(),
                tool_results_by_tool: Vec::new(),
            },
        )));

        assert_eq!(state.stats.context_token_estimate, 15_700);
        assert_eq!(state.stats.context_message_count, 11);
        assert_eq!(state.stats.context_window, 200_000);
        assert_eq!(state.stats.tool_result_chars, 49_800);
        assert_eq!(state.stats.tool_result_budget, 50_000);
        assert_eq!(state.stats.compression_level, "off");
    }

    #[test]
    fn plan_session_event_reports_review_boundary() {
        let mut state = AppState::new();
        let plan = PlanProposal {
            name: "Structured plan".to_string(),
            tabs: Vec::new(),
            delivery_steps: Vec::new(),
        };

        let applied = state.apply_session_event(SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan,
        }));

        let plan_proposal = applied
            .plan_proposal
            .expect("plan events should report review boundary data");
        assert_eq!(plan_proposal.session_id, "session-a");
        assert_eq!(plan_proposal.plan.name, "Structured plan");
    }

    #[test]
    fn todo_refresh_effect_uses_typed_presentation_kind() {
        let mut state = AppState::new();

        let applied = state.apply_session_event(SessionEvent::Tool(ToolEvent::Finished {
            id: "todo-1".to_string(),
            name: "custom_todo_runtime_tool".to_string(),
            result: "updated".to_string(),
            is_error: false,
            details: serde_json::Value::Null,
            presentation: ToolPresentation::new(cersei::tools::ToolDisplayKind::Todo),
            duration: Duration::ZERO,
        }));

        assert!(applied.todos_changed);
    }

    #[test]
    fn compaction_events_show_activity_and_insert_notice() {
        let mut state = AppState::new();

        state.push_text_delta("answer before compaction");
        state.apply_session_event(SessionEvent::Context(ContextEvent::CompactionStarted(
            ContextCompactionStart {
                turn: 2,
                tokens_before: 233_509,
                messages_before: 44,
            },
        )));

        assert!(state.view.is_streaming);
        assert!(state.view.compacting_context);
        assert_eq!(state.view.status, "Compacting context");

        state.apply_session_event(SessionEvent::Context(ContextEvent::CompactionFinished(
            ContextCompactionResult {
                turn: 2,
                tokens_before: 233_509,
                tokens_after: 21_004,
                messages_before: 44,
                messages_after: 11,
                strategy: cersei::events::ContextCompactionStrategy::LlmSummary,
                summary: "Kept the important context.".to_string(),
            },
        )));

        assert!(state.view.is_streaming);
        assert!(!state.view.compacting_context);
        assert_eq!(state.transcript.turns.len(), 2);
        assert_eq!(state.transcript.turns[0].role, TurnRole::Assistant);
        assert!(matches!(
            state.transcript.turns[1].parts[0],
            TurnPart::Compaction(_)
        ));
    }

    #[test]
    fn tool_result_compaction_attaches_to_progressing_tool_by_id() {
        let mut state = AppState::new();
        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );

        state.apply_session_event(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                cersei::events::ToolResultCompactionStage::PreContextCap,
                "Read",
                12_000,
                1_200,
                "generic-line-cap",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        )));

        let tool = tool_part(&state.transcript.progressing_parts()[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].tool_call_id.as_deref(),
            Some("tool-1")
        );
    }

    #[test]
    fn tool_result_compaction_attaches_to_committed_tool_by_id() {
        let mut state = AppState::new();
        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        state.finish_tool(
            "tool-1",
            "Read",
            "1  fn main() {}",
            false,
            &serde_json::Value::Null,
            ToolPresentation::default(),
            None,
        );
        state.commit_assistant();

        state.apply_session_event(SessionEvent::Tool(ToolEvent::ResultCompacted(
            ToolResultCompaction::new(
                cersei::events::ToolResultCompactionStage::Budget,
                "Read",
                12_000,
                1_200,
                "structured-budget-profile",
                "file_read",
            )
            .with_tool_call_id("tool-1"),
        )));

        let tool = tool_part(&state.transcript.turns[0].parts[0]);
        assert_eq!(tool.model_compactions.len(), 1);
        assert_eq!(
            tool.model_compactions[0].stage,
            cersei::events::ToolResultCompactionStage::Budget
        );
    }

    #[test]
    fn tool_finished_event_matches_by_id() {
        let mut state = AppState::new();

        state.start_tool(
            "tool-1",
            "Read",
            &serde_json::json!({ "file_path": "src/main.rs" }),
            ToolPresentation::default(),
        );
        state.apply_session_event(SessionEvent::Tool(ToolEvent::Finished {
            id: "tool-1".to_string(),
            name: "OtherName".to_string(),
            result: "done".to_string(),
            is_error: false,
            details: serde_json::Value::Null,
            presentation: ToolPresentation::default(),
            duration: Duration::from_millis(12),
        }));

        assert_eq!(state.transcript.progressing_parts().len(), 1);
        let tool = tool_part(&state.transcript.progressing_parts()[0]);
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.duration_ms, Some(12));
        assert_eq!(tool.output_full(), Some("done"));
    }
}
