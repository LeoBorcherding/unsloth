use cersei_agent::{
    AgentOutput,
    events::{
        ContextEvent, ContextSnapshot, LifecycleEvent, PlanEvent, RunEvent, SessionEvent,
        StreamEvent, ToolEvent, ToolResultStats, TreeEvent, TreeNavigationOutcome, TurnEvent,
        UsageEvent, WarningState,
    },
};
use serde_json::{Map, Value, json};

const TEXT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_FIELD_PREVIEW_BYTES: usize = 512;
const TOOL_DETAILS_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_DETAILS_ANCHOR_LIMIT: usize = 8;

pub(super) fn event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::Stream(event) => stream_event_payload(event),
        SessionEvent::Tool(event) => tool_event_payload(event),
        SessionEvent::Plan(event) => plan_event_payload(event),
        SessionEvent::Turn(event) => turn_event_payload(event),
        SessionEvent::Context(event) => context_event_payload(event),
        SessionEvent::Tree(event) => tree_event_payload(event),
        SessionEvent::Usage(event) => usage_event_payload(event),
        SessionEvent::Lifecycle(event) => lifecycle_event_payload(event),
        SessionEvent::Run(event) => run_event_payload(event),
    }
}

fn stream_event_payload(event: &StreamEvent) -> (&'static str, Value) {
    match event {
        StreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            presentation,
            provider_data,
        } => (
            "content_block_start",
            content_block_start_payload(
                *index,
                block_type,
                id.as_deref(),
                name.as_deref(),
                presentation.as_ref(),
                provider_data,
            ),
        ),
        StreamEvent::TextDelta { index, text } => {
            ("text_delta", indexed_text_capture(*index, text))
        }
        StreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => {
            let mut payload = indexed_text_capture(*index, thinking);
            if let Value::Object(fields) = &mut payload {
                fields.insert("kind".to_string(), json!(kind));
            }
            ("thinking_delta", payload)
        }
        StreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => (
            "input_json_delta",
            indexed_text_capture(*index, partial_json),
        ),
        StreamEvent::ContentBlockStop { index } => {
            ("content_block_stop", json!({ "index": index }))
        }
    }
}

fn content_block_start_payload(
    index: usize,
    block_type: &str,
    id: Option<&str>,
    name: Option<&str>,
    presentation: Option<&cersei_tools::ToolPresentation>,
    provider_data: &Value,
) -> Value {
    let mut fields = Map::new();
    fields.insert("index".to_string(), Value::from(index));
    fields.insert(
        "block_type".to_string(),
        Value::String(block_type.to_string()),
    );
    if let Some(id) = id {
        fields.insert("id".to_string(), Value::String(id.to_string()));
    }
    if let Some(name) = name {
        fields.insert("name".to_string(), Value::String(name.to_string()));
    }
    if let Some(presentation) = presentation {
        fields.insert("presentation".to_string(), json!(presentation));
    }
    if !provider_data.is_null() {
        fields.insert("provider_data".to_string(), provider_data.clone());
    }
    Value::Object(fields)
}

fn tool_event_payload(event: &ToolEvent) -> (&'static str, Value) {
    match event {
        ToolEvent::Started {
            name, id, input, ..
        } => (
            "tool_start",
            json!({
                "name": name,
                "id": id,
                "input": tool_input_capture(input),
                "otel_operation": "execute_tool",
            }),
        ),
        ToolEvent::Finished {
            name,
            id,
            result,
            is_error,
            details,
            duration,
            ..
        } => (
            "tool_end",
            json!({
                "name": name,
                "id": id,
                "is_error": is_error,
                "duration_ms": duration.as_millis(),
                "result": text_capture(result),
                "details": tool_details_capture(details),
                "otel_operation": "execute_tool",
            }),
        ),
        ToolEvent::ResultCompacted(compaction) => (
            "tool_result_compacted",
            json!({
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
        ),
    }
}

fn plan_event_payload(event: &PlanEvent) -> (&'static str, Value) {
    match event {
        PlanEvent::Submitted {
            id,
            session_id,
            plan,
        } => (
            "plan_submitted",
            json!({
                "id": id,
                "session_id": session_id,
                "plan": plan,
            }),
        ),
        PlanEvent::Updated {
            id,
            session_id,
            plan,
        } => (
            "plan_updated",
            json!({
                "id": id,
                "session_id": session_id,
                "plan": plan,
            }),
        ),
    }
}

fn turn_event_payload(event: &TurnEvent) -> (&'static str, Value) {
    match event {
        TurnEvent::ModeSelected {
            mode_selection,
            origin,
        } => (
            "mode_selected",
            json!({
                "mode": mode_selection.session_mode().as_str(),
                "modes": mode_selection.mode_labels(),
                "origin": origin.as_str(),
            }),
        ),
        TurnEvent::Started { turn } => ("turn_start", json!({ "turn": turn })),
        TurnEvent::Completed {
            turn,
            stop_reason,
            usage,
        } => (
            "turn_complete",
            json!({
                "turn": turn,
                "stop_reason": stop_reason,
                "usage": usage,
            }),
        ),
        TurnEvent::ModelRequestStarted {
            turn,
            message_count,
            token_estimate,
            system_prompt_tokens,
            tool_definitions_tokens,
            conversation_history_tokens,
            tool_results_tokens,
            attachments_tokens,
            request_local_guidance,
        } => (
            "model_request_start",
            json!({
                "turn": turn,
                "message_count": message_count,
                "token_estimate": token_estimate,
                "system_prompt_tokens": system_prompt_tokens,
                "tool_definitions_tokens": tool_definitions_tokens,
                "conversation_history_tokens": conversation_history_tokens,
                "tool_results_tokens": tool_results_tokens,
                "attachments_tokens": attachments_tokens,
                "request_local_guidance": request_local_guidance,
                "otel_operation": "chat",
            }),
        ),
        TurnEvent::ModelResponseStarted { turn, model } => (
            "model_response_start",
            json!({
                "turn": turn,
                "model": model,
                "otel_operation": "chat",
            }),
        ),
    }
}

fn context_event_payload(event: &ContextEvent) -> (&'static str, Value) {
    match event {
        ContextEvent::Snapshot(snapshot) => ("context_snapshot", context_snapshot(snapshot)),
        ContextEvent::CompactionStarted(start) => (
            "context_compaction_started",
            json!({
                "turn": start.turn,
                "tokens_before": start.tokens_before,
                "messages_before": start.messages_before,
                "context_window": start.context_window,
            }),
        ),
        ContextEvent::CompactionCompleted(outcome) => (
            "context_compaction_completed",
            json!({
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

                "compact_start": outcome.compact_start,
                "first_kept_entry_id": &outcome.first_kept_entry_id,
                "summary_only": outcome.summary_only,
                "previous_summary": outcome.previous_summary,
                "session_state": outcome.session_state,
                "before_breakdown": outcome.before_breakdown,
                "after_breakdown": outcome.after_breakdown,
                "summary": text_capture(&outcome.summary),
            }),
        ),
        ContextEvent::Projection(projection) => (
            "context_projection",
            json!({
                "session_id": projection.session_id,
                "generation": projection.generation,
                "active_leaf": format!("{:?}", projection.active_leaf),
                "projected_entry_count": projection.projected_entries.len(),
                "model_message_count": projection.model_messages.len(),
                "assistant_turns": projection.transcript_counts.assistant_turns,
                "tool_results": projection.transcript_counts.tool_results,
            }),
        ),
        ContextEvent::TokenWarning { pct_used, state } => (
            "token_warning",
            json!({
                "pct_used": pct_used,
                "state": warning_state(*state),
            }),
        ),
    }
}

fn tree_event_payload(event: &TreeEvent) -> (&'static str, Value) {
    match event {
        TreeEvent::NavigationFinished(outcome) => (
            "tree_navigation_finished",
            match outcome {
                TreeNavigationOutcome::Succeeded {
                    projection,
                    editor_text,
                } => json!({
                    "status": "succeeded",
                    "session_id": projection.session_id,
                    "generation": projection.generation,
                    "active_leaf": format!("{:?}", projection.active_leaf),
                    "editor_text_restored": editor_text.is_some(),
                }),
                TreeNavigationOutcome::Cancelled => json!({
                    "status": "cancelled",
                }),
                TreeNavigationOutcome::Failed(message) => json!({
                    "status": "failed",
                    "message": message,
                }),
            },
        ),
    }
}

fn lifecycle_event_payload(event: &LifecycleEvent) -> (&'static str, Value) {
    match event {
        LifecycleEvent::Loaded {
            session_id,
            message_count,
        } => (
            "session_loaded",
            json!({
                "session_id": session_id,
                "message_count": message_count,
            }),
        ),
        LifecycleEvent::Saved { session_id } => {
            ("session_saved", json!({ "session_id": session_id }))
        }
    }
}

fn usage_event_payload(event: &UsageEvent) -> (&'static str, Value) {
    match event {
        UsageEvent::Cumulative {
            turn_cost,
            cumulative_cost,
            input_tokens,
            output_tokens,
            reasoning_tokens,
            cache_read_tokens,
            cache_write_tokens,
            cache_prompt_tokens,
        } => (
            "cost_update",
            json!({
                "turn_cost": turn_cost,
                "cumulative_cost": cumulative_cost,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
                "cache_prompt_tokens": cache_prompt_tokens,
            }),
        ),
    }
}

fn run_event_payload(event: &RunEvent) -> (&'static str, Value) {
    match event {
        RunEvent::Status(status) => ("status", text_capture(status)),
        RunEvent::ModelRetryScheduled(retry) => (
            "model_retry_scheduled",
            serde_json::json!({
                "attempt": retry.attempt,
                "maxAttempts": retry.max_attempts,
                "delayMs": retry.delay.as_millis(),
                "retryAfterMs": retry.retry_after.map(|delay| delay.as_millis()),
                "reason": retry.reason,

                "removedFromActiveContext": retry.removed_from_active_context,
            }),
        ),
        RunEvent::Error(message) => ("error", text_capture(message)),
        RunEvent::Complete(output) => ("complete", agent_output(output)),
    }
}

fn context_snapshot(snapshot: &ContextSnapshot) -> Value {
    json!({
        "turn": snapshot.turn,
        "message_count": snapshot.message_count,
        "token_estimate": snapshot.token_estimate,

        "request_token_estimate": snapshot.request_token_estimate,
        "output_reserve_tokens": snapshot.output_reserve_tokens,
        "system_prompt_tokens": snapshot.system_prompt_tokens,
        "tool_definitions_tokens": snapshot.tool_definitions_tokens,
        "conversation_history_tokens": snapshot.conversation_history_tokens,
        "tool_results_tokens": snapshot.tool_results_tokens,
        "attachments_tokens": snapshot.attachments_tokens,
        "input_token_estimate": snapshot.input_token_estimate,
        "output_token_estimate": snapshot.output_token_estimate,
        "context_window": snapshot.context_window,
        "tool_result_chars": snapshot.tool_result_chars,
        "tool_results_by_tool": snapshot
            .tool_results_by_tool
            .iter()
            .map(tool_result_stats)
            .collect::<Vec<_>>(),
    })
}

fn tool_result_stats(stats: &ToolResultStats) -> Value {
    json!({
        "tool_name": stats.tool_name,
        "count": stats.count,
        "chars": stats.chars,
    })
}

fn agent_output(output: &AgentOutput) -> Value {
    json!({
        "turns": output.turns,
        "stop_reason": output.stop_reason,
        "usage": output.usage,
        "tool_calls": output.tool_calls.len(),
    })
}

fn text_capture(text: &str) -> Value {
    let preview = text_preview(text, TEXT_PREVIEW_BYTES);
    json!({
        "bytes": text.len(),
        "preview": preview,
        "truncated": preview.len() < text.len(),
    })
}

fn indexed_text_capture(index: usize, text: &str) -> Value {
    let mut payload = text_capture(text);
    if let Value::Object(fields) = &mut payload {
        fields.insert("index".to_string(), Value::from(index));
    }
    payload
}

fn tool_input_capture(input: &Value) -> Value {
    let redacted = redact_value(input);
    let rendered = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
    let preview = text_preview(&rendered, TOOL_INPUT_PREVIEW_BYTES);
    json!({
        "bytes": rendered.len(),
        "preview": preview,
        "truncated": preview.len() < rendered.len(),
        "fields": common_tool_input_fields(input),
    })
}

fn tool_details_capture(details: &Value) -> Value {
    let redacted = redact_value(details);
    let rendered = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
    let preview = text_preview(&rendered, TOOL_DETAILS_PREVIEW_BYTES);
    let mut capture = Map::new();
    capture.insert("bytes".to_string(), Value::from(rendered.len()));
    capture.insert("preview".to_string(), Value::String(preview.clone()));
    capture.insert(
        "truncated".to_string(),
        Value::Bool(preview.len() < rendered.len()),
    );

    if let Some(object) = redacted.as_object() {
        copy_detail_fields(object, &mut capture);
    }

    Value::Object(capture)
}

fn copy_detail_fields(details: &Map<String, Value>, capture: &mut Map<String, Value>) {
    const DETAIL_FIELDS: [&str; 16] = [
        "source",
        "mcp_tool",
        "tool",
        "format",
        "project",
        "total",
        "shown",
        "matches",
        "has_more",
        "zero_result",
        "anchor_count",
        "path_filter",
        "retry_policy",
        "profile_kind",
        "start_line",
        "end_line",
    ];

    for field in DETAIL_FIELDS {
        if let Some(value) = details.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }

    if let Some(arguments) = details.get("arguments") {
        capture.insert("arguments".to_string(), common_tool_input_fields(arguments));
    }

    if let Some(profile) = details.get("output_profile") {
        capture.insert(
            "output_profile".to_string(),
            output_profile_capture(profile),
        );
    }
}

fn output_profile_capture(profile: &Value) -> Value {
    let Some(object) = profile.as_object() else {
        return profile.clone();
    };

    let mut capture = Map::new();
    for field in [
        "kind",
        "profile",
        "shown",
        "subject",
        "total",
        "start_line",
        "end_line",
        "total_lines",
        "lines_returned",
        "requested_offset",
        "requested_limit",
    ] {
        if let Some(value) = object.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }

    if let Some(anchors) = object.get("anchors").and_then(Value::as_array) {
        capture.insert("anchor_count".to_string(), Value::from(anchors.len()));
        capture.insert(
            "anchors".to_string(),
            Value::Array(
                anchors
                    .iter()
                    .take(TOOL_DETAILS_ANCHOR_LIMIT)
                    .map(anchor_capture)
                    .collect(),
            ),
        );
        capture.insert(
            "anchors_truncated".to_string(),
            Value::Bool(anchors.len() > TOOL_DETAILS_ANCHOR_LIMIT),
        );
    }

    Value::Object(capture)
}

fn anchor_capture(anchor: &Value) -> Value {
    let Some(object) = anchor.as_object() else {
        return anchor.clone();
    };

    let mut capture = Map::new();
    for field in ["label", "read_path", "start_line", "end_line"] {
        if let Some(value) = object.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }
    Value::Object(capture)
}

fn common_tool_input_fields(input: &Value) -> Value {
    const COMMON_FIELDS: [&str; 12] = [
        "command",
        "file_path",
        "paths",
        "path",
        "path_filter",
        "query",
        "pattern",
        "name",
        "qualified_name",
        "function_name",
        "mode",
        "limit",
    ];

    let Some(object) = input.as_object() else {
        return Value::Object(Map::new());
    };

    let fields = COMMON_FIELDS
        .into_iter()
        .filter_map(|field| {
            object
                .get(field)
                .map(|value| (field.to_string(), redact_common_field(field, value)))
        })
        .collect();

    Value::Object(fields)
}

fn redact_common_field(field: &str, value: &Value) -> Value {
    if is_sensitive_key(field) {
        return Value::String("[redacted]".to_string());
    }

    match redact_value(value) {
        Value::String(text) => Value::String(text_preview(&text, TOOL_INPUT_FIELD_PREVIEW_BYTES)),
        redacted => redacted,
    }
}

fn redact_value(value: &Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| {
                    let value = if is_sensitive_key(key) {
                        Value::String("[redacted]".to_string())
                    } else {
                        redact_value(value)
                    };
                    (key.clone(), value)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(redact_value).collect()),
        Value::String(text) if looks_secret_like(text) => Value::String("[redacted]".to_string()),
        other => other.clone(),
    }
}

fn is_sensitive_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    key.contains("api_key")
        || key.contains("apikey")
        || key.contains("authorization")
        || key.contains("credential")
        || key.contains("password")
        || key.contains("secret")
        || key.contains("token")
}

fn looks_secret_like(text: &str) -> bool {
    let lowered = text.to_ascii_lowercase();
    lowered.starts_with("sk-")
        || lowered.contains("api_key=")
        || lowered.contains("apikey=")
        || lowered.contains("authorization:")
        || lowered.contains("bearer ")
        || lowered.contains("password=")
        || lowered.contains("token=")
}

fn text_preview(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let boundary = char_boundary_at_or_before(text, max_bytes);
    text[..boundary].to_string()
}

fn char_boundary_at_or_before(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn warning_state(state: WarningState) -> &'static str {
    match state {
        WarningState::Normal => "normal",
        WarningState::Warning => "warning",
        WarningState::Critical => "critical",
    }
}

#[cfg(test)]
mod tests {
    use cersei_agent::ContextTokenBreakdown;
    use serde_json::json;

    use super::*;

    #[test]
    fn text_preview_keeps_utf8_boundary() {
        assert_eq!(text_preview("abc", 8), "abc");
        assert_eq!(text_preview("aéb", 2), "a");
    }

    #[test]
    fn thinking_delta_payload_keeps_text_capture_shape() {
        let event = SessionEvent::Stream(StreamEvent::ThinkingDelta {
            index: 2,
            thinking: "summary".to_string(),
            kind: cersei_types::ThinkingKind::Summary,
        });

        let (name, payload) = event_payload(&event);

        assert_eq!(name, "thinking_delta");
        assert_eq!(payload["index"], 2);
        assert_eq!(payload["bytes"], 7);
        assert_eq!(payload["preview"], "summary");
        assert_eq!(payload["kind"], "summary");
        assert!(payload.get("text").is_none());
    }

    #[test]
    fn input_json_delta_payload_keeps_text_capture_shape() {
        let event = SessionEvent::Stream(StreamEvent::InputJsonDelta {
            index: 3,
            partial_json: "{\"query\"".to_string(),
        });

        let (name, payload) = event_payload(&event);

        assert_eq!(name, "input_json_delta");
        assert_eq!(payload["index"], 3);
        assert_eq!(payload["bytes"], 8);
        assert_eq!(payload["preview"], "{\"query\"");
        assert!(payload.get("partial_json").is_none());
    }

    #[test]
    fn compaction_completed_payload_includes_outcome_breakdowns() {
        let breakdown = ContextTokenBreakdown {
            total_tokens: 11_133,
            system_prompt_tokens: 4_000,
            tool_definitions_tokens: 4_500,
            conversation_history_tokens: 2_000,
            tool_results_tokens: 633,
            attachments_tokens: 0,

            output_reserve_tokens: 0,
        };
        let event = SessionEvent::Context(ContextEvent::CompactionCompleted(
            cersei_agent::events::ContextCompactionOutcome {
                turn: 3,
                tokens_before: 11_133,
                tokens_after: 11_133,
                input_token_estimate: 9_800,
                output_token_estimate: 1_150,
                messages_before: 12,
                messages_after: 4,
                context_window: 10_000,
                kept_message_count: 1,
                kept_token_estimate: 128,
                status: cersei_agent::ContextCompactionStatus::Ineffective,
                reason: Some(cersei_agent::ContextCompactionReason::NoTokenSavings),
                strategy: Some(cersei_agent::ContextCompactionStrategy::LlmSummary),

                compact_start: 2,
                first_kept_entry_id: Some("entry-9".to_string()),
                summary_only: false,
                previous_summary: true,
                session_state: true,
                before_breakdown: breakdown,
                after_breakdown: ContextTokenBreakdown {
                    total_tokens: 11_133,
                    conversation_history_tokens: 2_000,
                    ..breakdown
                },
                summary: "Kept current task state.".to_string(),
            },
        ));

        let (name, payload) = event_payload(&event);

        assert_eq!(name, "context_compaction_completed");
        assert_eq!(payload["status"], "ineffective");
        assert_eq!(payload["reason"], "no_token_savings");
        assert_eq!(payload["strategy"], "llm_summary");
        assert_eq!(payload["input_token_estimate"], 9_800);
        assert_eq!(payload["output_token_estimate"], 1_150);
        assert_eq!(payload["before_breakdown"]["total_tokens"], 11_133);
        assert_eq!(payload["after_breakdown"]["total_tokens"], 11_133);

        assert_eq!(payload["compact_start"], 2);
        assert_eq!(payload["first_kept_entry_id"], "entry-9");
        assert_eq!(payload["summary_only"], false);
        assert_eq!(payload["previous_summary"], true);
        assert_eq!(payload["session_state"], true);
    }

    #[test]
    fn tool_input_capture_redacts_sensitive_fields_and_preserves_common_fields() {
        let capture = tool_input_capture(&json!({
            "command": "curl -H 'Authorization: Bearer secret-token' https://example.test",
            "file_path": "src/lib.rs",
            "pattern": "reconnect",
            "qualified_name": "project.src.Symbol",
            "api_key": "sk-secret",
            "nested": {
                "password": "secret"
            }
        }));

        assert_eq!(capture["fields"]["file_path"], "src/lib.rs");
        assert_eq!(capture["fields"]["pattern"], "reconnect");
        assert_eq!(capture["fields"]["qualified_name"], "project.src.Symbol");
        assert_eq!(capture["fields"]["command"], "[redacted]");
        let preview = capture["preview"].as_str().expect("preview should be text");
        assert!(preview.contains("src/lib.rs"));
        assert!(preview.contains("[redacted]"));
        assert!(!preview.contains("sk-secret"));
        assert!(!preview.contains("secret-token"));
    }

    #[test]
    fn tool_details_capture_preserves_metadata_without_dumping_full_profiles() {
        let anchors = (0..12)
            .map(|index| {
                json!({
                    "label": format!("symbol-{index}"),
                    "read_path": format!("src/file_{index}.rs"),
                    "start_line": index + 1,
                    "end_line": index + 3,
                    "ignored": "large field"
                })
            })
            .collect::<Vec<_>>();
        let capture = tool_details_capture(&json!({
            "source": "local_search",
            "tool": "search_contents_by_grep",
            "project": "cersei",
            "total": 12,
            "shown": 12,
            "has_more": false,
            "arguments": {
                "query": "tool output",
                "api_key": "sk-secret"
            },
            "output_profile": {
                "kind": "retrieval",
                "profile": "search",
                "shown": 12,
                "total": 12,
                "anchors": anchors,
                "raw": "x".repeat(10_000)
            }
        }));

        assert_eq!(capture["source"], "local_search");
        assert_eq!(capture["tool"], "search_contents_by_grep");
        assert_eq!(capture["project"], "cersei");
        assert_eq!(capture["total"], 12);
        assert_eq!(capture["arguments"]["query"], "tool output");
        assert!(capture["arguments"].get("api_key").is_none());

        let profile = &capture["output_profile"];
        assert_eq!(profile["kind"], "retrieval");
        assert_eq!(profile["anchor_count"], 12);
        assert_eq!(profile["anchors_truncated"], true);
        assert_eq!(
            profile["anchors"]
                .as_array()
                .expect("anchors should be captured")
                .len(),
            8
        );
        assert_eq!(profile["anchors"][0]["label"], "symbol-0");
        assert!(profile["anchors"][0].get("ignored").is_none());
        assert!(
            capture["preview"]
                .as_str()
                .expect("preview should be text")
                .contains("[redacted]")
        );
        assert!(
            !capture["preview"]
                .as_str()
                .expect("preview should be text")
                .contains("sk-secret")
        );
    }
}
