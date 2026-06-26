use cersei_agent::{
    SessionMode,
    events::{ContextEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, TurnEvent},
};
use serde_json::{Value, json};

use crate::{llm::connection::Connection, session::SessionConfig};

use super::super::{mode_name, path_string};
use super::{
    state::{RunState, ToolSummary},
    stats::LargestToolResult,
    util::{evidence_anchor_count, millis_u64},
};

#[expect(
    clippy::too_many_lines,
    reason = "keeping the event-to-json schema in one exhaustive match is easier to audit"
)]
pub(in crate::headless) fn event_record(event: &SessionEvent, state: &RunState) -> Value {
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
            "artifact_path": &compaction.artifact_path,
            "artifact_strategy": &compaction.artifact_strategy,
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
        SessionEvent::Turn(TurnEvent::ModeSelected {
            selected_mode,
            mode_family,
            allowed_modes,
            origin,
        }) => json!({
            "event": "mode_selected",
            "selected_mode": selected_mode.as_str(),
            "mode_family": mode_family.as_str(),
            "allowed_modes": allowed_modes.iter().map(|mode| mode.as_str()).collect::<Vec<_>>(),
            "origin": origin.as_str(),
        }),
        SessionEvent::Turn(TurnEvent::ModeSwitched {
            from,
            to,
            mode_family,
            reason,
        }) => json!({
            "event": "mode_switched",
            "from": from.as_str(),
            "to": to.as_str(),
            "mode_family": mode_family.as_str(),
            "reason": reason,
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
            system_prompt_tokens,
            tool_definitions_tokens,
            conversation_history_tokens,
            tool_results_tokens,
            attachments_tokens,
            request_local_guidance,
        }) => json!({
            "event": "model_request_start",
            "turn": turn,
            "message_count": message_count,
            "token_estimate": token_estimate,
            "system_prompt_tokens": system_prompt_tokens,
            "tool_definitions_tokens": tool_definitions_tokens,
            "conversation_history_tokens": conversation_history_tokens,
            "tool_results_tokens": tool_results_tokens,
            "attachments_tokens": attachments_tokens,
            "request_local_guidance": request_local_guidance,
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
            "system_prompt_tokens": snapshot.system_prompt_tokens,
            "tool_definitions_tokens": snapshot.tool_definitions_tokens,
            "conversation_history_tokens": snapshot.conversation_history_tokens,
            "tool_results_tokens": snapshot.tool_results_tokens,
            "attachments_tokens": snapshot.attachments_tokens,
            "input_token_estimate": snapshot.input_token_estimate,
            "output_token_estimate": snapshot.output_token_estimate,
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
            "context_window": start.context_window,
        }),
        SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)) => json!({
            "event": "context_compaction_completed",
            "turn": outcome.turn,
            "tokens_before": outcome.tokens_before,
            "tokens_after": outcome.tokens_after,
            "input_token_estimate": outcome.input_token_estimate,
            "output_token_estimate": outcome.output_token_estimate,
            "messages_before": outcome.messages_before,
            "messages_after": outcome.messages_after,
            "context_window": outcome.context_window,
            "kept_message_count": outcome.kept_message_count,
            "kept_token_estimate": outcome.kept_token_estimate,
            "status": outcome.status.as_str(),
            "reason": outcome.reason.map(cersei_agent::ContextCompactionReason::as_str),
            "strategy": outcome.strategy.map(cersei_agent::ContextCompactionStrategy::as_str),
            "before_breakdown": outcome.before_breakdown,
            "after_breakdown": outcome.after_breakdown,
            "summary_preview": preview(&outcome.summary),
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

pub(in crate::headless) fn summary_record(
    event: &str,
    session: &SessionConfig,
    initial_mode: SessionMode,
    connection: &Connection,
    state: &RunState,
) -> Value {
    let mode = state.mode().unwrap_or(initial_mode);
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
        "schema": "mimir.run.v2",
        "event": event,
        "session_id": &session.id,
        "mode": mode_name(mode),
        "provider": connection.display_label(),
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
