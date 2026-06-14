use cersei::{
    AgentOutput,
    events::{ContextSnapshot, SessionEvent, ToolResultStats, WarningState},
};
use serde_json::{Map, Value, json};

const TEXT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_INPUT_FIELD_PREVIEW_BYTES: usize = 512;
const TOOL_DETAILS_PREVIEW_BYTES: usize = 4 * 1024;
const TOOL_DETAILS_ANCHOR_LIMIT: usize = 8;

pub(super) fn event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::TextDelta(_) | SessionEvent::ThinkingDelta(_) => stream_event_payload(event),
        SessionEvent::ToolStarted { .. }
        | SessionEvent::ToolFinished { .. }
        | SessionEvent::ToolResultCompacted(_) => tool_event_payload(event),
        SessionEvent::PlanSubmitted { .. }
        | SessionEvent::PlanUpdated { .. }
        | SessionEvent::PlanModeNudged(_) => plan_event_payload(event),
        SessionEvent::TurnStart { .. }
        | SessionEvent::TurnComplete { .. }
        | SessionEvent::ModelRequestStart { .. }
        | SessionEvent::ModelResponseStart { .. }
        | SessionEvent::ContextSnapshot(_)
        | SessionEvent::ContextCompactionStarted(_)
        | SessionEvent::ContextCompactionFinished(_)
        | SessionEvent::TokenWarning { .. } => turn_event_payload(event),
        SessionEvent::SessionLoaded { .. }
        | SessionEvent::SessionSaved { .. }
        | SessionEvent::CumulativeUsage { .. } => session_event_payload(event),
        SessionEvent::Status(_) | SessionEvent::Error(_) | SessionEvent::Complete(_) => {
            terminal_event_payload(event)
        }
    }
}

fn stream_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::TextDelta(text) => ("text_delta", text_capture(text)),
        SessionEvent::ThinkingDelta(text) => ("thinking_delta", text_capture(text)),
        _ => unreachable!("stream_event_payload only handles stream events"),
    }
}

fn tool_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::ToolStarted {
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
        SessionEvent::ToolFinished {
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
        SessionEvent::ToolResultCompacted(compaction) => (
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
            }),
        ),
        _ => unreachable!("tool_event_payload only handles tool events"),
    }
}

fn plan_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::PlanSubmitted {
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
        SessionEvent::PlanUpdated {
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
        SessionEvent::PlanModeNudged(nudge) => (
            "plan_mode_nudged",
            json!({
                "kind": nudge.kind.as_str(),
                "count": nudge.count,
                "max": nudge.max,
            }),
        ),
        _ => unreachable!("plan_event_payload only handles plan events"),
    }
}

fn turn_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::TurnStart { turn } => ("turn_start", json!({ "turn": turn })),
        SessionEvent::TurnComplete {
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
        SessionEvent::ModelRequestStart {
            turn,
            message_count,
            token_estimate,
        } => (
            "model_request_start",
            json!({
                "turn": turn,
                "message_count": message_count,
                "token_estimate": token_estimate,
                "otel_operation": "chat",
            }),
        ),
        SessionEvent::ModelResponseStart { turn, model } => (
            "model_response_start",
            json!({
                "turn": turn,
                "model": model,
                "otel_operation": "chat",
            }),
        ),
        SessionEvent::ContextSnapshot(snapshot) => ("context_snapshot", context_snapshot(snapshot)),
        SessionEvent::ContextCompactionStarted(start) => (
            "context_compaction_started",
            json!({
                "turn": start.turn,
                "tokens_before": start.tokens_before,
                "messages_before": start.messages_before,
            }),
        ),
        SessionEvent::ContextCompactionFinished(result) => (
            "context_compaction_finished",
            json!({
                "turn": result.turn,
                "tokens_before": result.tokens_before,
                "tokens_after": result.tokens_after,
                "messages_before": result.messages_before,
                "messages_after": result.messages_after,
                "strategy": result.strategy.as_str(),
                "summary": text_capture(&result.summary),
            }),
        ),
        SessionEvent::TokenWarning { pct_used, state } => (
            "token_warning",
            json!({
                "pct_used": pct_used,
                "state": warning_state(*state),
            }),
        ),
        _ => unreachable!("turn_event_payload only handles turn events"),
    }
}

fn session_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::SessionLoaded {
            session_id,
            message_count,
        } => (
            "session_loaded",
            json!({
                "session_id": session_id,
                "message_count": message_count,
            }),
        ),
        SessionEvent::SessionSaved { session_id } => {
            ("session_saved", json!({ "session_id": session_id }))
        }
        SessionEvent::CumulativeUsage {
            turn_cost,
            cumulative_cost,
            input_tokens,
            output_tokens,
        } => (
            "cost_update",
            json!({
                "turn_cost": turn_cost,
                "cumulative_cost": cumulative_cost,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }),
        ),
        _ => unreachable!("session_event_payload only handles session events"),
    }
}

fn terminal_event_payload(event: &SessionEvent) -> (&'static str, Value) {
    match event {
        SessionEvent::Status(status) => ("status", text_capture(status)),
        SessionEvent::Error(message) => ("error", text_capture(message)),
        SessionEvent::Complete(output) => ("complete", agent_output(output)),
        _ => unreachable!("terminal_event_payload only handles terminal events"),
    }
}

fn context_snapshot(snapshot: &ContextSnapshot) -> Value {
    json!({
        "turn": snapshot.turn,
        "message_count": snapshot.message_count,
        "token_estimate": snapshot.token_estimate,
        "context_window": snapshot.context_window,
        "tool_result_chars": snapshot.tool_result_chars,
        "tool_result_budget": snapshot.tool_result_budget,
        "compression_level": snapshot.compression_level,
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
    const DETAIL_FIELDS: [&str; 15] = [
        "source",
        "mcp_tool",
        "tool",
        "format",
        "project",
        "total",
        "shown",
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
    for field in [
        "label",
        "read_path",
        "open_handle",
        "start_line",
        "end_line",
    ] {
        if let Some(value) = object.get(field) {
            capture.insert(field.to_string(), value.clone());
        }
    }
    Value::Object(capture)
}

fn common_tool_input_fields(input: &Value) -> Value {
    const COMMON_FIELDS: [&str; 11] = [
        "command",
        "file_path",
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
    use serde_json::json;

    use super::*;

    #[test]
    fn text_preview_keeps_utf8_boundary() {
        assert_eq!(text_preview("abc", 8), "abc");
        assert_eq!(text_preview("aéb", 2), "a");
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
                    "open_handle": format!("crate::symbol_{index}"),
                    "start_line": index + 1,
                    "end_line": index + 3,
                    "ignored": "large field"
                })
            })
            .collect::<Vec<_>>();
        let capture = tool_details_capture(&json!({
            "source": "codebase_memory",
            "mcp_tool": "search_graph",
            "project": "home-alice-code-cersei",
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

        assert_eq!(capture["source"], "codebase_memory");
        assert_eq!(capture["mcp_tool"], "search_graph");
        assert_eq!(capture["project"], "home-alice-code-cersei");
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
