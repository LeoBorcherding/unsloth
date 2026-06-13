use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use cersei::{
    AgentOutput,
    events::{AgentEvent, ContextSnapshot, ToolResultStats, WarningState},
};
use color_eyre::eyre::{Context, Result};
use serde_json::{Value, json};

use crate::session::SessionConfig;

const TRACE_ENV: &str = "MIMIR_AGENT_TRACE";
const TRACE_SCHEMA: &str = "mimir.agent_trace.v1";
const TEXT_PREVIEW_BYTES: usize = 4 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTraceSettings {
    pub enabled: bool,
}

impl AgentTraceSettings {
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var(TRACE_ENV)
                .ok()
                .is_some_and(|value| trace_enabled_value(&value)),
        }
    }

    pub const fn disabled() -> Self {
        Self { enabled: false }
    }
}

impl Default for AgentTraceSettings {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Clone)]
pub struct AgentTraceRecorder {
    inner: Arc<Mutex<TraceWriter>>,
}

impl AgentTraceRecorder {
    pub fn start(session: &SessionConfig) -> Result<Option<Self>> {
        if !session.trace.enabled {
            return Ok(None);
        }

        let path = session.trace_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).wrap_err_with(|| {
                format!("failed to create trace directory {}", parent.display())
            })?;
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .wrap_err_with(|| format!("failed to open agent trace {}", path.display()))?;

        let mut writer = TraceWriter::new(file, session, path);
        let trace_path = writer.path.display().to_string();
        let payload = json!({
            "cwd": session.cwd.display().to_string(),
            "codebase_enabled": session.codebase.enabled,
            "trace_env": TRACE_ENV,
            "trace_path": trace_path,
        });
        writer
            .write_record("trace_start", &payload)
            .wrap_err("failed to write trace_start record")?;

        Ok(Some(Self {
            inner: Arc::new(Mutex::new(writer)),
        }))
    }

    pub fn record(&self, event: &AgentEvent) {
        let (event_name, payload) = event_payload(event);
        if let Ok(mut writer) = self.inner.lock() {
            let _ = writer.write_record(event_name, &payload);
        }
    }
}

struct TraceWriter {
    file: File,
    path: PathBuf,
    session_id: String,
    sequence: u64,
}

impl TraceWriter {
    fn new(file: File, session: &SessionConfig, path: PathBuf) -> Self {
        Self {
            file,
            path,
            session_id: session.id.clone(),
            sequence: 0,
        }
    }

    fn write_record(&mut self, event_name: &str, payload: &Value) -> io::Result<()> {
        self.sequence = self.sequence.saturating_add(1);
        let record = json!({
            "schema": TRACE_SCHEMA,
            "sequence": self.sequence,
            "timestamp_ms": unix_timestamp_ms(),
            "session_id": &self.session_id,
            "event": event_name,
            "payload": payload,
        });
        serde_json::to_writer(&mut self.file, &record)?;
        self.file.write_all(b"\n")?;
        self.file.flush()
    }
}

fn event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::TextDelta(_) | AgentEvent::ThinkingDelta(_) => stream_event_payload(event),
        AgentEvent::ToolStart { .. }
        | AgentEvent::ToolEnd { .. }
        | AgentEvent::ToolResultCompacted { .. } => tool_event_payload(event),
        AgentEvent::PlanSubmitted { .. } | AgentEvent::PlanUpdated { .. } => {
            plan_event_payload(event)
        }
        AgentEvent::TurnStart { .. }
        | AgentEvent::TurnComplete { .. }
        | AgentEvent::ModelRequestStart { .. }
        | AgentEvent::ModelResponseStart { .. }
        | AgentEvent::ContextSnapshot(_)
        | AgentEvent::TokenWarning { .. } => turn_event_payload(event),
        AgentEvent::SessionLoaded { .. }
        | AgentEvent::SessionSaved { .. }
        | AgentEvent::CostUpdate { .. } => session_event_payload(event),
        AgentEvent::Status(_) | AgentEvent::Error(_) | AgentEvent::Complete(_) => {
            terminal_event_payload(event)
        }
    }
}

fn stream_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::TextDelta(text) => ("text_delta", text_capture(text)),
        AgentEvent::ThinkingDelta(text) => ("thinking_delta", text_capture(text)),
        _ => ("unknown", Value::Null),
    }
}

fn tool_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::ToolStart { name, id, input } => (
            "tool_start",
            json!({
                "name": name,
                "id": id,
                "input": input,
                "otel_operation": "execute_tool",
            }),
        ),
        AgentEvent::ToolEnd {
            name,
            id,
            result,
            is_error,
            details,
            duration,
        } => (
            "tool_end",
            json!({
                "name": name,
                "id": id,
                "is_error": is_error,
                "duration_ms": duration.as_millis(),
                "result": text_capture(result),
                "details": details,
                "otel_operation": "execute_tool",
            }),
        ),
        AgentEvent::ToolResultCompacted {
            name,
            original_len,
            compacted_len,
            strategy,
            profile_kind,
        } => (
            "tool_result_compacted",
            json!({
                "name": name,
                "original_len": original_len,
                "compacted_len": compacted_len,
                "strategy": strategy,
                "profile_kind": profile_kind,
            }),
        ),
        _ => ("unknown", Value::Null),
    }
}

fn plan_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::PlanSubmitted {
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
        AgentEvent::PlanUpdated {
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
        _ => ("unknown", Value::Null),
    }
}

fn turn_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::TurnStart { turn } => ("turn_start", json!({ "turn": turn })),
        AgentEvent::TurnComplete {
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
        AgentEvent::ModelRequestStart {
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
        AgentEvent::ModelResponseStart { turn, model } => (
            "model_response_start",
            json!({
                "turn": turn,
                "model": model,
                "otel_operation": "chat",
            }),
        ),
        AgentEvent::ContextSnapshot(snapshot) => ("context_snapshot", context_snapshot(snapshot)),
        AgentEvent::TokenWarning { pct_used, state } => (
            "token_warning",
            json!({
                "pct_used": pct_used,
                "state": warning_state(*state),
            }),
        ),
        _ => ("unknown", Value::Null),
    }
}

fn session_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::SessionLoaded {
            session_id,
            message_count,
        } => (
            "session_loaded",
            json!({
                "session_id": session_id,
                "message_count": message_count,
            }),
        ),
        AgentEvent::SessionSaved { session_id } => {
            ("session_saved", json!({ "session_id": session_id }))
        }
        AgentEvent::CostUpdate {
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
        _ => ("unknown", Value::Null),
    }
}

fn terminal_event_payload(event: &AgentEvent) -> (&'static str, Value) {
    match event {
        AgentEvent::Status(status) => ("status", text_capture(status)),
        AgentEvent::Error(message) => ("error", text_capture(message)),
        AgentEvent::Complete(output) => ("complete", agent_output(output)),
        _ => ("unknown", Value::Null),
    }
}

fn context_snapshot(snapshot: &ContextSnapshot) -> Value {
    json!({
        "turn": snapshot.turn,
        "message_count": snapshot.message_count,
        "token_estimate": snapshot.token_estimate,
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

fn unix_timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}

fn trace_enabled_value(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cersei::events::ToolResultStats;

    use super::*;

    #[test]
    fn trace_env_parser_requires_explicit_truthy_value() {
        assert!(trace_enabled_value("1"));
        assert!(trace_enabled_value("true"));
        assert!(trace_enabled_value("YES"));
        assert!(!trace_enabled_value(""));
        assert!(!trace_enabled_value("0"));
        assert!(!trace_enabled_value("maybe"));
    }

    #[test]
    fn text_preview_keeps_utf8_boundary() {
        assert_eq!(text_preview("abc", 8), "abc");
        assert_eq!(text_preview("aéb", 2), "a");
    }

    #[test]
    fn trace_recorder_writes_ordered_jsonl_records() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.trace.enabled = true;

        let recorder = AgentTraceRecorder::start(&session)
            .expect("trace should start")
            .expect("trace should be enabled");
        recorder.record(&AgentEvent::ToolStart {
            name: "Read".to_string(),
            id: "tool-1".to_string(),
            input: json!({ "file_path": "src/lib.rs" }),
        });
        recorder.record(&AgentEvent::ToolEnd {
            name: "Read".to_string(),
            id: "tool-1".to_string(),
            result: "hello".to_string(),
            is_error: false,
            details: json!({ "duration_ms": 12 }),
            duration: Duration::from_millis(12),
        });
        recorder.record(&AgentEvent::ContextSnapshot(ContextSnapshot {
            turn: 1,
            message_count: 4,
            token_estimate: 120,
            tool_result_chars: 32,
            tool_result_budget: 10_000,
            compression_level: "minimal".to_string(),
            tool_results_by_tool: vec![ToolResultStats {
                tool_name: "Read".to_string(),
                count: 1,
                chars: 32,
            }],
        }));

        let contents =
            std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
        let records = contents
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("trace line should be JSON"))
            .collect::<Vec<_>>();

        assert_eq!(records.len(), 4);
        assert_eq!(records[0]["event"], "trace_start");
        assert_eq!(records[1]["sequence"], 2);
        assert_eq!(records[1]["event"], "tool_start");
        assert_eq!(records[2]["payload"]["result"]["preview"], "hello");
        assert_eq!(
            records[3]["payload"]["tool_results_by_tool"][0]["tool_name"],
            "Read"
        );
    }
}
