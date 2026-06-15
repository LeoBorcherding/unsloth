use std::path::PathBuf;

use cersei::{
    AgentOutput, SessionMode,
    events::{
        ContextEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent,
        ToolResultCompactionStage, TurnEvent, UsageEvent,
    },
    types::{PlanProposal, Usage},
};
use color_eyre::eyre::Result;
use serde_json::{Value, json};

use crate::{
    codebase::CodebaseStatus, llm::connection::Connection, plan::PlanStore, session::SessionConfig,
};

use super::{mode_name, path_string};

#[derive(Debug, Default)]
pub(super) struct RunState {
    text: String,
    output: Option<AgentOutput>,
    usage: Option<Usage>,
    error: Option<String>,
    plan: Option<PlanProposal>,
    plan_path: Option<PathBuf>,
    tools: Vec<ToolSummary>,
    stats: RunStats,
}

impl RunState {
    pub(super) fn new() -> Self {
        Self {
            text: String::new(),
            output: None,
            usage: None,
            error: None,
            plan: None,
            plan_path: None,
            tools: Vec::new(),
            stats: RunStats::default(),
        }
    }

    pub(super) fn record_event(
        &mut self,
        event: &SessionEvent,
        session: &SessionConfig,
        plan_store: &PlanStore,
        mode: SessionMode,
    ) -> Result<()> {
        self.stats.record_event(event);
        match event {
            SessionEvent::Stream(StreamEvent::TextDelta(text)) => self.text.push_str(text),
            SessionEvent::Tool(ToolEvent::Finished {
                name,
                is_error,
                duration,
                result,
                ..
            }) => self.tools.push(ToolSummary {
                name: name.clone(),
                is_error: *is_error,
                duration_ms: millis_u64(duration.as_millis()),
                result_bytes: result.len(),
            }),
            SessionEvent::Plan(
                PlanEvent::Submitted {
                    session_id, plan, ..
                }
                | PlanEvent::Updated {
                    session_id, plan, ..
                },
            ) if mode == SessionMode::Plan && session_id == &session.id => {
                let document = plan_store.save_submitted(&session.id, plan)?;
                self.plan = Some(plan.clone());
                self.plan_path = Some(document.path);
            }
            SessionEvent::Turn(TurnEvent::Completed { usage, .. }) => {
                self.usage.get_or_insert_with(|| usage.clone());
            }
            SessionEvent::Usage(UsageEvent::Cumulative {
                cumulative_cost,
                input_tokens,
                output_tokens,
                ..
            }) => {
                self.usage = Some(Usage {
                    input_tokens: *input_tokens,
                    output_tokens: *output_tokens,
                    total_tokens: input_tokens.saturating_add(*output_tokens),
                    cost_usd: Some(*cumulative_cost),
                    provider_usage: Value::Null,
                });
            }
            SessionEvent::Run(RunEvent::Error(message)) => self.error = Some(message.clone()),
            SessionEvent::Run(RunEvent::Complete(output)) => {
                self.usage = Some(output.usage.clone());
                self.output = Some(output.as_ref().clone());
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn final_text(&self) -> String {
        self.output
            .as_ref()
            .map_or_else(|| self.text.clone(), |output| output.text().to_string())
    }

    pub(super) fn streamed_text(&self) -> &str {
        self.text.as_str()
    }

    pub(super) fn plan_path(&self) -> Option<&PathBuf> {
        self.plan_path.as_ref()
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(super) fn is_complete(&self) -> bool {
        self.output.is_some()
    }
}

#[derive(Debug, Default)]
struct RunStats {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    plan_nudge_count: u64,
    tool_error_count: u64,
    codebase_tool_usage_count: u64,
    fallback_classic_tool_usage_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

impl RunStats {
    fn record_event(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Tool(ToolEvent::Finished {
                name,
                result,
                is_error,
                details,
                ..
            }) => {
                let bytes = result.len();
                self.observed_tool_result_bytes = self
                    .observed_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.original_tool_result_bytes = self
                    .original_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.compacted_tool_result_bytes = self
                    .compacted_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.record_largest_tool_result(name, bytes);
                if *is_error {
                    self.tool_error_count = self.tool_error_count.saturating_add(1);
                }
                if cersei::tools::tool_names::is_codebase_tool(name) {
                    self.codebase_tool_usage_count =
                        self.codebase_tool_usage_count.saturating_add(1);
                } else if cersei::tools::tool_names::is_classic_codebase_fallback_tool(name) {
                    self.fallback_classic_tool_usage_count =
                        self.fallback_classic_tool_usage_count.saturating_add(1);
                }
                self.evidence_anchor_count = self
                    .evidence_anchor_count
                    .saturating_add(evidence_anchor_count(details));
            }
            SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => {
                self.compaction_count = self.compaction_count.saturating_add(1);
                let saved = compaction
                    .original_bytes
                    .saturating_sub(compaction.compacted_bytes);
                match compaction.stage {
                    ToolResultCompactionStage::PreContextCap => {
                        self.original_tool_result_bytes =
                            self.original_tool_result_bytes.saturating_add(saved);
                    }
                    ToolResultCompactionStage::Budget => {
                        self.compacted_tool_result_bytes =
                            self.compacted_tool_result_bytes.saturating_sub(saved);
                    }
                }
            }
            SessionEvent::Plan(PlanEvent::ModeNudged(_)) => {
                self.plan_nudge_count = self.plan_nudge_count.saturating_add(1);
            }
            SessionEvent::Turn(TurnEvent::ModelRequestStarted { token_estimate, .. }) => {
                self.max_token_estimate = self.max_token_estimate.max(*token_estimate);
                self.record_turn(event_turn(event));
            }
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => {
                self.max_token_estimate = self.max_token_estimate.max(snapshot.token_estimate);
                self.record_turn(Some(snapshot.turn));
            }
            SessionEvent::Context(ContextEvent::CompactionStarted(start)) => {
                self.max_token_estimate = self.max_token_estimate.max(start.tokens_before);
                self.record_turn(Some(start.turn));
            }
            SessionEvent::Context(ContextEvent::CompactionFinished(result)) => {
                self.max_token_estimate = self.max_token_estimate.max(result.tokens_before);
                self.record_turn(Some(result.turn));
            }
            SessionEvent::Run(RunEvent::Complete(output)) => {
                self.final_output_length = output.text().len();
                self.record_turn(Some(output.turns));
            }
            SessionEvent::Stream(_)
            | SessionEvent::Tool(ToolEvent::Started { .. })
            | SessionEvent::Plan(PlanEvent::Submitted { .. } | PlanEvent::Updated { .. })
            | SessionEvent::Turn(
                TurnEvent::Started { .. }
                | TurnEvent::Completed { .. }
                | TurnEvent::ModelResponseStarted { .. },
            )
            | SessionEvent::Context(ContextEvent::TokenWarning { .. })
            | SessionEvent::Usage(_)
            | SessionEvent::Lifecycle(_)
            | SessionEvent::Run(RunEvent::Status(_) | RunEvent::Error(_)) => {
                self.record_turn(event_turn(event));
            }
        }
    }

    fn finish(&self, final_text: &str) -> RunStatsSummary {
        RunStatsSummary {
            max_token_estimate: self.max_token_estimate,
            observed_tool_result_bytes: self.observed_tool_result_bytes,
            original_tool_result_bytes: self.original_tool_result_bytes,
            compacted_tool_result_bytes: self.compacted_tool_result_bytes,
            compaction_count: self.compaction_count,
            plan_nudge_count: self.plan_nudge_count,
            tool_error_count: self.tool_error_count,
            codebase_tool_usage_count: self.codebase_tool_usage_count,
            fallback_classic_tool_usage_count: self.fallback_classic_tool_usage_count,
            evidence_anchor_count: self.evidence_anchor_count,
            largest_tool_result: self.largest_tool_result.clone(),
            final_output_length: self.final_output_length.max(final_text.len()),
            observed_turns: self.observed_turns,
        }
    }

    fn record_turn(&mut self, turn: Option<u32>) {
        if let Some(turn) = turn {
            self.observed_turns = Some(self.observed_turns.map_or(turn, |last| last.max(turn)));
        }
    }

    fn record_largest_tool_result(&mut self, name: &str, bytes: usize) {
        let bytes = usize_to_u64(bytes);
        if self
            .largest_tool_result
            .as_ref()
            .is_some_and(|largest| largest.bytes >= bytes)
        {
            return;
        }

        self.largest_tool_result = Some(LargestToolResult {
            name: name.to_string(),
            bytes,
        });
    }
}

#[derive(Debug, Clone)]
struct LargestToolResult {
    name: String,
    bytes: u64,
}

#[derive(Debug)]
struct RunStatsSummary {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    plan_nudge_count: u64,
    tool_error_count: u64,
    codebase_tool_usage_count: u64,
    fallback_classic_tool_usage_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

#[derive(Debug)]
struct ToolSummary {
    name: String,
    is_error: bool,
    duration_ms: u64,
    result_bytes: usize,
}

#[expect(
    clippy::too_many_lines,
    reason = "keeping the event-to-json schema in one exhaustive match is easier to audit"
)]
pub(super) fn event_record(event: &SessionEvent, state: &RunState) -> Value {
    match event {
        SessionEvent::Stream(StreamEvent::TextDelta(text)) => json!({
            "event": "text_delta",
            "text": text,
        }),
        SessionEvent::Stream(StreamEvent::ThinkingDelta(text)) => json!({
            "event": "thinking_delta",
            "bytes": text.len(),
            "preview": preview(text),
        }),
        SessionEvent::Tool(ToolEvent::Started { name, id, .. }) => json!({
            "event": "tool_start",
            "name": name,
            "id": id,
        }),
        SessionEvent::Tool(ToolEvent::Finished {
            name,
            id,
            result,
            is_error,
            details,
            duration,
            ..
        }) => json!({
            "event": "tool_end",
            "name": name,
            "id": id,
            "is_error": is_error,
            "duration_ms": millis_u64(duration.as_millis()),
            "result_bytes": result.len(),
            "evidence_anchor_count": evidence_anchor_count(details),
            "result_preview": preview(result),
        }),
        SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => json!({
            "event": "tool_result_compacted",
            "stage": compaction.stage.as_str(),
            "tool_name": &compaction.tool_name,
            "original_bytes": compaction.original_bytes,
            "compacted_bytes": compaction.compacted_bytes,
            "saved_bytes": compaction.original_bytes.saturating_sub(compaction.compacted_bytes),
            "strategy": &compaction.strategy,
            "profile_kind": &compaction.profile_kind,
            "tool_call_id": &compaction.tool_call_id,
        }),
        SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) => json!({
            "event": "plan_submitted",
            "name": &plan.name,
            "plan_path": state.plan_path.as_ref().map(path_string),
        }),
        SessionEvent::Plan(PlanEvent::Updated { plan, .. }) => json!({
            "event": "plan_updated",
            "name": &plan.name,
            "plan_path": state.plan_path.as_ref().map(path_string),
        }),
        SessionEvent::Plan(PlanEvent::ModeNudged(nudge)) => json!({
            "event": "plan_mode_nudged",
            "kind": nudge.kind.as_str(),
            "count": nudge.count,
            "max": nudge.max,
        }),
        SessionEvent::Turn(TurnEvent::Started { turn }) => json!({
            "event": "turn_start",
            "turn": turn,
        }),
        SessionEvent::Turn(TurnEvent::Completed {
            turn,
            stop_reason,
            usage,
        }) => json!({
            "event": "turn_complete",
            "turn": turn,
            "stop_reason": stop_reason,
            "usage": usage,
        }),
        SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            turn,
            message_count,
            token_estimate,
        }) => json!({
            "event": "model_request_start",
            "turn": turn,
            "message_count": message_count,
            "token_estimate": token_estimate,
        }),
        SessionEvent::Turn(TurnEvent::ModelResponseStarted { turn, model }) => json!({
            "event": "model_response_start",
            "turn": turn,
            "model": model,
        }),
        SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => json!({
            "event": "context_snapshot",
            "turn": snapshot.turn,
            "message_count": snapshot.message_count,
            "token_estimate": snapshot.token_estimate,
            "context_window": snapshot.context_window,
            "tool_result_chars": snapshot.tool_result_chars,
            "tool_result_budget": snapshot.tool_result_budget,
            "compression_level": snapshot.compression_level,
        }),
        SessionEvent::Context(ContextEvent::CompactionStarted(start)) => json!({
            "event": "context_compaction_started",
            "turn": start.turn,
            "tokens_before": start.tokens_before,
            "messages_before": start.messages_before,
        }),
        SessionEvent::Context(ContextEvent::CompactionFinished(result)) => json!({
            "event": "context_compaction_finished",
            "turn": result.turn,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "messages_before": result.messages_before,
            "messages_after": result.messages_after,
            "strategy": result.strategy.as_str(),
            "summary_preview": preview(&result.summary),
        }),
        SessionEvent::Run(RunEvent::Status(status)) => json!({
            "event": "status",
            "status": status,
        }),
        SessionEvent::Run(RunEvent::Error(message)) => json!({
            "event": "error",
            "message": message,
        }),
        SessionEvent::Run(RunEvent::Complete(output)) => json!({
            "event": "complete",
            "turns": output.turns,
            "stop_reason": &output.stop_reason,
            "usage": &output.usage,
            "tool_calls": output.tool_calls.len(),
        }),
        SessionEvent::Context(ContextEvent::TokenWarning { .. })
        | SessionEvent::Usage(_)
        | SessionEvent::Lifecycle(_) => json!({
            "event": "diagnostic",
            "kind": format!("{event:?}"),
        }),
    }
}

pub(super) fn summary_record(
    event: &str,
    session: &SessionConfig,
    mode: SessionMode,
    connection: &Connection,
    codebase_status: &CodebaseStatus,
    state: &RunState,
) -> Value {
    let final_text = state.final_text();
    let run_stats = state.stats.finish(&final_text);
    let turns = state
        .output
        .as_ref()
        .map(|output| {
            run_stats
                .observed_turns
                .map_or(output.turns, |turns| output.turns.max(turns))
        })
        .or(run_stats.observed_turns);
    let tool_call_count = state.output.as_ref().map_or(state.tools.len(), |output| {
        output.tool_calls.len().max(state.tools.len())
    });
    json!({
        "schema": "mimir.run.v1",
        "event": event,
        "session_id": &session.id,
        "mode": mode_name(mode),
        "provider": connection.display_label(),
        "codebase": {
            "enabled": session.codebase.enabled,
            "sidecar": codebase_status.sidecar.to_string(),
            "index": codebase_status.index.to_string(),
            "project": codebase_status.project.as_deref(),
            "repo_root": codebase_status.repo_root.as_ref().map(path_string),
            "error": codebase_status.error.as_deref(),
        },
        "trace_path": path_string(session.trace_path()),
        "plan_path": state.plan_path.as_ref().map(path_string),
        "plan": &state.plan,
        "output_text": final_text,
        "usage": &state.usage,
        "turns": turns,
        "stop_reason": state.output.as_ref().map(|output| &output.stop_reason),
        "tool_calls": tool_call_count,
        "tools": state.tools.iter().map(tool_summary).collect::<Vec<_>>(),
        "max_token_estimate": run_stats.max_token_estimate,
        "observed_tool_result_bytes": run_stats.observed_tool_result_bytes,
        "original_tool_result_bytes": run_stats.original_tool_result_bytes,
        "compacted_tool_result_bytes": run_stats.compacted_tool_result_bytes,
        "compaction_count": run_stats.compaction_count,
        "plan_nudge_count": run_stats.plan_nudge_count,
        "tool_error_count": run_stats.tool_error_count,
        "codebase_tool_usage_count": run_stats.codebase_tool_usage_count,
        "fallback_classic_tool_usage_count": run_stats.fallback_classic_tool_usage_count,
        "evidence_anchor_count": run_stats.evidence_anchor_count,
        "largest_tool_result": run_stats.largest_tool_result.as_ref().map(largest_tool_result),
        "final_output_length": run_stats.final_output_length,
        "error": state.error.as_deref(),
    })
}

fn tool_summary(tool: &ToolSummary) -> Value {
    json!({
        "name": &tool.name,
        "is_error": tool.is_error,
        "duration_ms": tool.duration_ms,
        "result_bytes": tool.result_bytes,
    })
}

fn largest_tool_result(largest: &LargestToolResult) -> Value {
    json!({
        "name": &largest.name,
        "bytes": largest.bytes,
    })
}

fn preview(text: &str) -> String {
    const MAX_PREVIEW_BYTES: usize = 512;
    if text.len() <= MAX_PREVIEW_BYTES {
        return text.to_string();
    }

    let mut end = MAX_PREVIEW_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn millis_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn evidence_anchor_count(details: &Value) -> u64 {
    details
        .get("anchor_count")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

fn event_turn(event: &SessionEvent) -> Option<u32> {
    match event {
        SessionEvent::Turn(
            TurnEvent::Started { turn }
            | TurnEvent::Completed { turn, .. }
            | TurnEvent::ModelRequestStarted { turn, .. }
            | TurnEvent::ModelResponseStarted { turn, .. },
        ) => Some(*turn),
        SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => Some(snapshot.turn),
        SessionEvent::Context(ContextEvent::CompactionStarted(start)) => Some(start.turn),
        SessionEvent::Context(ContextEvent::CompactionFinished(result)) => Some(result.turn),
        SessionEvent::Run(RunEvent::Complete(output)) => Some(output.turns),
        SessionEvent::Stream(_)
        | SessionEvent::Tool(_)
        | SessionEvent::Plan(_)
        | SessionEvent::Context(ContextEvent::TokenWarning { .. })
        | SessionEvent::Usage(_)
        | SessionEvent::Lifecycle(_)
        | SessionEvent::Run(RunEvent::Status(_) | RunEvent::Error(_)) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "summary fixture covers many metrics in one behavior-level assertion"
    )]
    fn run_summary_exposes_behavior_metrics_from_events() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.trace.enabled = true;
        session.codebase.enabled = true;
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();

        let events = vec![
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                turn: 1,
                message_count: 3,
                token_estimate: 1_100,
            }),
            SessionEvent::Context(ContextEvent::Snapshot(cersei::events::ContextSnapshot {
                turn: 1,
                message_count: 3,
                token_estimate: 1_500,
                context_window: 200_000,
                tool_result_chars: 30_000,
                tool_result_budget: 50_000,
                compression_level: "off".to_string(),
                tool_results_by_tool: Vec::new(),
            })),
            SessionEvent::Tool(ToolEvent::ResultCompacted(
                cersei::events::ToolResultCompaction::new(
                    ToolResultCompactionStage::PreContextCap,
                    "find_code",
                    1_000,
                    100,
                    "structured-cap-profile",
                    "retrieval:search",
                ),
            )),
            SessionEvent::Tool(ToolEvent::Finished {
                name: "find_code".to_string(),
                id: "tool-a".to_string(),
                result: "a".repeat(100),
                is_error: false,
                details: json!({ "anchor_count": 3 }),
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("find_code"),
                ),
                duration: Duration::from_millis(12),
            }),
            SessionEvent::Tool(ToolEvent::Finished {
                name: "Bash".to_string(),
                id: "tool-b".to_string(),
                result: "not allowed".to_string(),
                is_error: true,
                details: Value::Null,
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("Bash"),
                ),
                duration: Duration::from_millis(2),
            }),
            SessionEvent::Tool(ToolEvent::ResultCompacted(
                cersei::events::ToolResultCompaction::new(
                    ToolResultCompactionStage::Budget,
                    "find_code",
                    100,
                    30,
                    "structured-budget-profile",
                    "retrieval:search",
                ),
            )),
            SessionEvent::Plan(PlanEvent::ModeNudged(cersei::events::PlanModeNudgeEvent {
                kind: cersei::events::PlanModeNudgeKind::SubmitPlan,
                count: 1,
                max: 2,
            })),
            SessionEvent::Run(RunEvent::Complete(Box::new(AgentOutput {
                message: cersei::types::Message::assistant("final"),
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    total_tokens: 15,
                    cost_usd: None,
                    provider_usage: Value::Null,
                },
                stop_reason: cersei::types::StopReason::EndTurn,
                turns: 2,
                tool_calls: Vec::new(),
            }))),
        ];

        for event in events {
            state
                .record_event(&event, &session, &plan_store, SessionMode::Plan)
                .expect("event should record");
        }

        let summary = summary_record(
            "run_complete",
            &session,
            SessionMode::Plan,
            &Connection::Registry {
                provider_id: "test".to_string(),
                auth: cersei::provider::router::RegistryAuth::NoAuth,
                model: "model-a".to_string(),
            },
            &CodebaseStatus {
                sidecar: crate::codebase::SidecarState::Connected,
                index: crate::codebase::IndexState::Ready,
                project: Some("project-a".to_string()),
                repo_root: Some(temp.path().to_path_buf()),
                error: None,
            },
            &state,
        );

        assert_eq!(summary["event"], "run_complete");
        assert_eq!(summary["mode"], "plan");
        assert_eq!(summary["provider"], "test/model-a");
        assert_eq!(summary["output_text"], "final");
        assert_eq!(summary["max_token_estimate"], 1_500);
        assert_eq!(summary["observed_tool_result_bytes"], 111);
        assert_eq!(summary["original_tool_result_bytes"], 1_011);
        assert_eq!(summary["compacted_tool_result_bytes"], 41);
        assert_eq!(summary["compaction_count"], 2);
        assert_eq!(summary["plan_nudge_count"], 1);
        assert_eq!(summary["tool_error_count"], 1);
        assert_eq!(summary["codebase_tool_usage_count"], 1);
        assert_eq!(summary["fallback_classic_tool_usage_count"], 1);
        assert_eq!(summary["evidence_anchor_count"], 3);
        assert_eq!(summary["largest_tool_result"]["name"], "find_code");
        assert_eq!(summary["largest_tool_result"]["bytes"], 100);
        assert_eq!(summary["final_output_length"], 5);
        assert_eq!(summary["codebase"]["enabled"], true);
        assert_eq!(summary["codebase"]["project"], "project-a");
        assert_eq!(summary["turns"], 2);
        assert_eq!(summary["tool_calls"], 2);
        assert_eq!(
            summary["tools"]
                .as_array()
                .expect("tools should be an array")
                .len(),
            2
        );
    }

    #[test]
    fn run_summary_uses_observed_metrics_when_run_errors_before_complete() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.trace.enabled = true;
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();

        for event in [
            SessionEvent::Turn(TurnEvent::Started { turn: 3 }),
            SessionEvent::Usage(UsageEvent::Cumulative {
                turn_cost: 0.1,
                cumulative_cost: 1.2,
                input_tokens: 104_000,
                output_tokens: 3_300,
            }),
            SessionEvent::Tool(ToolEvent::Finished {
                name: "Read".to_string(),
                id: "tool-a".to_string(),
                result: "abc".to_string(),
                is_error: false,
                details: Value::Null,
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("Read"),
                ),
                duration: Duration::from_millis(1),
            }),
            SessionEvent::Run(RunEvent::Error(
                "Plan Mode stopped without SubmitPlan".to_string(),
            )),
        ] {
            state
                .record_event(&event, &session, &plan_store, SessionMode::Plan)
                .expect("event should record");
        }

        let summary = summary_record(
            "run_complete",
            &session,
            SessionMode::Plan,
            &Connection::Registry {
                provider_id: "test".to_string(),
                auth: cersei::provider::router::RegistryAuth::NoAuth,
                model: "model-a".to_string(),
            },
            &CodebaseStatus::disabled(),
            &state,
        );

        assert_eq!(summary["turns"], 3);
        assert_eq!(summary["tool_calls"], 1);
        assert_eq!(summary["usage"]["input_tokens"], 104_000);
        assert_eq!(summary["usage"]["output_tokens"], 3_300);
        assert_eq!(summary["usage"]["total_tokens"], 107_300);
        assert_eq!(summary["error"], "Plan Mode stopped without SubmitPlan");
    }
}
