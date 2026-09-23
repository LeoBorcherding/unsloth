use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use color_eyre::eyre::{Context, Result};
#[cfg(test)]
use mimir_agent::events::SessionEvent;
use serde_json::{Value, json};
use tracing_subscriber::{layer::SubscriberExt as _, util::SubscriberInitExt as _};

use crate::session::SessionConfig;

mod trace_payload;

pub(crate) use trace_payload::{event_payload, redact_text, redact_value};

const TRACE_ENV: &str = "MIMIR_AGENT_TRACE";
const HOST_LOG_ENV: &str = "MIMIR_LOG";
const HOST_LOG_ROTATE_BYTES: u64 = 8 * 1024 * 1024;

/// Route host `tracing` events to `<agent_dir>/logs/mimir.log` at the level
/// named by `MIMIR_LOG` (`off`, `error`, `warn`, `info` (default), `debug`,
/// `trace`). Best effort: a missing log never stops Mimir.
pub(crate) fn install_host_log(agent_dir: &std::path::Path) {
    let level = std::env::var(HOST_LOG_ENV)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(tracing::level_filters::LevelFilter::INFO);
    if level == tracing::level_filters::LevelFilter::OFF {
        return;
    }
    let directory = agent_dir.join("logs");
    let path = directory.join("mimir.log");
    if fs::metadata(&path).is_ok_and(|metadata| metadata.len() >= HOST_LOG_ROTATE_BYTES) {
        let _ = fs::rename(&path, path.with_extension("log.1"));
    }
    let Ok(file) = fs::create_dir_all(&directory)
        .and_then(|()| OpenOptions::new().create(true).append(true).open(&path))
    else {
        return;
    };
    // Mimir's crates log at `level`; dependencies (wasmtime, hyper, ...) only
    // their warnings, so debug and trace stay readable.
    let filter = tracing_subscriber::filter::Targets::new()
        .with_target("mimir", level)
        .with_default(level.min(tracing::level_filters::LevelFilter::WARN));
    let _ = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(Mutex::new(file))
                .with_ansi(false),
        )
        .with(filter)
        .try_init();
}
const TRACE_SCHEMA: &str = "mimir.agent_trace.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTraceSettings {
    pub enabled: bool,
    pub dir: Option<PathBuf>,
}

impl AgentTraceSettings {
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var(TRACE_ENV).is_ok_and(|value| trace_enabled_value(&value)),
            dir: None,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            dir: None,
        }
    }
}

impl Default for AgentTraceSettings {
    fn default() -> Self {
        Self::disabled()
    }
}

#[derive(Debug, Clone)]
pub struct AgentTraceRecorder {
    session_id: String,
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
            "trace_env": TRACE_ENV,
            "trace_path": trace_path,
        });
        writer
            .write_record("trace_start", &payload)
            .wrap_err("failed to write trace_start record")?;

        Ok(Some(Self {
            session_id: session.id.clone(),
            inner: Arc::new(Mutex::new(writer)),
        }))
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn record_observation(
        &self,
        observation: &mimir_agent::SessionObservation,
    ) -> io::Result<()> {
        let (event_name, event) = event_payload(&observation.event);
        let payload = json!({
            "observation_sequence": observation.sequence,
            "source": {
                "session_id": &observation.source.session_id,
                "run_id": &observation.source.run_id,
                "agent_id": &observation.source.agent_id,
                "parent_agent_id": &observation.source.parent_agent_id,
                "turn": observation.source.turn,
                "model_attempt": observation.source.model_attempt,
                "tool_call_id": &observation.source.tool_call_id,
            },
            "event": event,
        });
        self.record_internal(event_name, &payload)
    }

    #[cfg(test)]
    fn record(&self, event: &SessionEvent) {
        let (event_name, payload) = event_payload(event);
        let _ = self.record_internal(event_name, &payload);
    }

    pub fn record_agent_rebuilt(&self, active_tools: &[String], available_tools: &[String]) {
        let payload = json!({
            "active_tools": active_tools,
            "available_tools": available_tools,
        });
        let _ = self.record_internal("agent_rebuilt", &payload);
    }

    pub fn record_run_finished(&self, payload: &Value) -> io::Result<()> {
        self.record_internal("run_finished", payload)
    }

    pub fn record_plugin_model_request(
        &self,
        plugin_id: &str,
        activation_id: &str,
        operation_id: &str,
        request: &mimir_provider::CompletionRequest,
    ) {
        let _ = self.record_internal(
            "plugin_model_request_start",
            &json!({
                "plugin_id": plugin_id,
                "activation_id": activation_id,
                "operation_id": operation_id,
                "model": request.model,
                "reasoning_effort": request.options.reasoning_effort,
            }),
        );
    }

    fn record_internal(&self, event_name: &str, payload: &Value) -> io::Result<()> {
        self.inner
            .lock()
            .map_err(|_| io::Error::other("agent trace writer lock poisoned"))?
            .write_record(event_name, payload)
    }
}

#[derive(Debug)]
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

    use mimir_agent::events::{
        ContextSnapshot, ToolResultCompaction, ToolResultCompactionStage, ToolResultStats,
    };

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
    fn trace_recorder_writes_ordered_jsonl_records() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.dir = temp.path().join("sessions");
        session.trace.enabled = true;

        let recorder = AgentTraceRecorder::start(&session)
            .expect("trace should start")
            .expect("trace should be enabled");
        record_trace_fixture(&recorder);

        let records = trace_records(&session);
        assert_trace_records(&records);
    }

    #[test]
    fn run_finished_write_failure_is_reported() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.dir = temp.path().join("sessions");
        session.trace.enabled = true;
        let recorder = AgentTraceRecorder::start(&session)
            .expect("trace should start")
            .expect("trace should be enabled");

        let read_only_path = temp.path().join("read-only-trace");
        fs::write(&read_only_path, b"existing").expect("read-only fixture should be written");
        recorder.inner.lock().unwrap().file =
            File::open(read_only_path).expect("read-only fixture should open");

        assert!(
            recorder
                .record_run_finished(&json!({"outcome": "success"}))
                .is_err(),
            "terminal trace write failures must reach the headless caller"
        );
    }

    #[test]
    fn plugin_inference_trace_records_effective_options_without_prompt_content() {
        let temp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(temp.path(), "plugin-inference");
        session.dir = temp.path().join("sessions");
        session.trace.enabled = true;
        let recorder = AgentTraceRecorder::start(&session).unwrap().unwrap();
        let mut request = mimir_provider::CompletionRequest::new("gpt-5.6-luna");
        request.options.reasoning_effort = Some(mimir_provider::registry::ReasoningEffort::High);
        request.instructions.stable = Some("private prompt sentinel".into());
        recorder.record_plugin_model_request(
            "dev.mimir.probe.model",
            "activation-7",
            "operation-8",
            &request,
        );
        let records = trace_records(&session);
        let record = records
            .iter()
            .find(|record| record["event"] == "plugin_model_request_start")
            .unwrap();
        assert_eq!(
            record["payload"],
            json!({
                "plugin_id": "dev.mimir.probe.model", "activation_id": "activation-7", "operation_id": "operation-8",
                "model": "gpt-5.6-luna", "reasoning_effort": "high",
            })
        );
        assert!(
            !serde_json::to_string(&records)
                .unwrap()
                .contains("private prompt sentinel")
        );
    }

    fn record_trace_fixture(recorder: &AgentTraceRecorder) {
        recorder.record_agent_rebuilt(
            &[
                mimir_tools::tool_names::READ_FILE.to_string(),
                mimir_tools::tool_names::GREP.to_string(),
                mimir_tools::tool_names::SHELL.to_string(),
            ],
            &[mimir_tools::tool_names::READ_FILE.to_string()],
        );
        record_read_tool_fixture(recorder);
        record_grep_tool_fixture(recorder);
        recorder.record(&SessionEvent::Tool(
            mimir_agent::events::ToolEvent::ResultCompacted(ToolResultCompaction::new(
                ToolResultCompactionStage::OutputCap,
                mimir_tools::tool_names::GREP,
                12_000,
                1_200,
                "structured-cap-profile",
                "retrieval:search",
            )),
        ));
        recorder.record(&SessionEvent::Turn(
            mimir_agent::events::TurnEvent::ModelRequestStarted {
                model: "test-model".to_string(),
                reasoning_effort: Some(mimir_provider::registry::ReasoningEffort::High),
                turn: 1,
                message_count: 4,
                token_estimate: 120,
                system_prompt_tokens: 50,
                tool_definitions_tokens: 30,
                conversation_history_tokens: 25,
                tool_results_tokens: 15,
                attachments_tokens: 0,
                request_local_guidance: Vec::new(),

                acceptance_pack_ids: vec!["frontend_visual_verification".to_string()],
                workspace_revision: 3,
                current_validation_count: 1,
                stale_validation_count: 2,
                stable_instructions_hash: "stable".to_string(),
                tool_schema_hash: "tools".to_string(),
                prompt_cache_key_hash: Some("cache-key".to_string()),
                provider_session_id_hash: Some("provider-session".to_string()),
            },
        ));
        recorder.record(&SessionEvent::Context(
            mimir_agent::events::ContextEvent::Snapshot(ContextSnapshot {
                turn: 1,
                message_count: 4,
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 120,
                    confirmed_prompt_tokens: 100,
                    estimated_tail_tokens: 20,
                    provider_confirmed: true,
                },

                system_prompt_tokens: 50,
                tool_definitions_tokens: 30,
                conversation_history_tokens: 25,
                tool_results_tokens: 15,
                attachments_tokens: 0,
                context_window: 200_000,
                tool_result_chars: 32,
                tool_results_by_tool: vec![ToolResultStats {
                    tool_name: mimir_tools::tool_names::READ_FILE.to_string(),
                    count: 1,
                    chars: 32,
                }],
            }),
        ));

        recorder.record(&SessionEvent::Turn(
            mimir_agent::events::TurnEvent::ModeSelected {
                selected: mimir_agent::turn_mode::SelectedMode::new(
                    mimir_agent::turn_mode::TurnMode::Build(
                        mimir_agent::turn_mode::BuildSubmode::RunVerify,
                    ),
                    mimir_agent::turn_mode::ModeSelectionOrigin::Router,
                ),
                previous_mode: Some(mimir_agent::turn_mode::TurnMode::Build(
                    mimir_agent::turn_mode::BuildSubmode::Code,
                )),
            },
        ));
    }

    fn record_read_tool_fixture(recorder: &AgentTraceRecorder) {
        recorder.record(&SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Started {
                invocation_id: "read-invocation".into(),
                name: mimir_tools::tool_names::READ_FILE.to_string(),
                id: "tool-1".to_string(),
                input: json!({ "paths": ["src/lib.rs"] }),
                presentation: mimir_tools::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::FileRead,
                    "Read file",
                ),
            },
        ));
        recorder.record(&SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Finished(crate::state::finished_tool_for_test(
                "tool-1",
                mimir_tools::tool_names::READ_FILE,
                "hello",
                false,
                mimir_tools::ToolOutputProfile::default(),
                mimir_tools::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::FileRead,
                    "Read file",
                ),
                Some(Duration::from_millis(12)),
            )),
        ));
    }

    fn record_grep_tool_fixture(recorder: &AgentTraceRecorder) {
        recorder.record(&SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Started {
                invocation_id: "search-invocation".into(),
                name: mimir_tools::tool_names::GREP.to_string(),
                id: "tool-2".to_string(),
                input: json!({
                    "pattern": "reconnect",
                    "path": "studio/frontend",
                    "limit": 10
                }),
                presentation: mimir_tools::ToolPresentation::new(
                    mimir_tools::ToolDisplayKind::FileContentSearch,
                    "Search contents",
                ),
            },
        ));
        recorder.record(&SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Finished({
                let mut tool = crate::state::finished_tool_for_test(
                    "tool-2",
                    mimir_tools::tool_names::GREP,
                    "studio/frontend/app.ts:12: reconnect",
                    false,
                    mimir_tools::ToolOutputProfile::default(),
                    mimir_tools::ToolPresentation::new(
                        mimir_tools::ToolDisplayKind::FileContentSearch,
                        "Search contents",
                    ),
                    Some(Duration::from_millis(8)),
                );
                tool.details["matches"] = json!(1);
                tool
            }),
        ));
    }

    fn trace_records(session: &SessionConfig) -> Vec<Value> {
        let contents =
            std::fs::read_to_string(session.trace_path()).expect("trace file should be readable");
        contents
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("trace line should be JSON"))
            .collect()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the trace contract is asserted as one ordered sequence of typed records"
    )]
    fn assert_trace_records(records: &[Value]) {
        assert_eq!(records.len(), 10);
        assert_eq!(records[0]["event"], "trace_start");
        assert_eq!(
            records
                .iter()
                .filter(|record| record["event"] == "trace_start")
                .count(),
            1
        );
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record["sequence"], u64::try_from(index + 1).unwrap());
        }
        assert_eq!(records[1]["event"], "agent_rebuilt");
        assert!(records[1]["payload"].get("compression_level").is_none());
        assert!(
            records[1]["payload"]["active_tools"]
                .as_array()
                .expect("active tools should be an array")
                .iter()
                .any(|tool| tool == mimir_tools::tool_names::SHELL)
        );
        assert!(
            records[1]["payload"]["available_tools"]
                .as_array()
                .expect("available tools should be an array")
                .iter()
                .any(|tool| tool == mimir_tools::tool_names::READ_FILE)
        );
        assert!(
            records[1]["payload"]["available_tools"]
                .as_array()
                .expect("available tools should be an array")
                .iter()
                .all(|tool| tool != mimir_tools::tool_names::SHELL)
        );
        assert_eq!(records[2]["event"], "tool_start");
        assert_eq!(
            records[2]["payload"]["input"]["fields"]["paths"][0],
            "src/lib.rs"
        );
        assert!(
            records[2]["payload"]["input"]["preview"]
                .as_str()
                .unwrap()
                .contains("src/lib.rs")
        );
        assert_eq!(records[3]["payload"]["result"]["preview"], "hello");
        assert_eq!(records[4]["event"], "tool_start");
        assert_eq!(
            records[4]["payload"]["input"]["fields"]["pattern"],
            "reconnect"
        );
        assert_eq!(
            records[4]["payload"]["input"]["fields"]["path"],
            "studio/frontend"
        );
        assert!(
            records[4]["payload"]["input"]["fields"]
                .get("path_filter")
                .is_none()
        );
        assert_eq!(records[5]["event"], "tool_end");
        assert_eq!(records[5]["payload"]["details"]["matches"], 1);
        assert_eq!(records[6]["event"], "tool_result_compacted");
        assert_eq!(records[6]["payload"]["stage"], "output_cap");
        assert_eq!(
            records[6]["payload"]["tool_name"],
            mimir_tools::tool_names::GREP
        );
        assert_eq!(records[6]["payload"]["original_bytes"], 12_000);
        assert_eq!(records[6]["payload"]["compacted_bytes"], 1_200);
        assert_eq!(records[6]["payload"]["saved_bytes"], 10_800);
        assert_eq!(records[7]["event"], "model_request_start");
        assert_eq!(records[7]["payload"]["model"], "test-model");
        assert_eq!(records[7]["payload"]["reasoning_effort"], "high");
        assert_eq!(records[7]["payload"]["system_prompt_tokens"], 50);
        assert_eq!(records[7]["payload"]["tool_definitions_tokens"], 30);
        assert_eq!(records[7]["payload"]["conversation_history_tokens"], 25);
        assert_eq!(records[7]["payload"]["tool_results_tokens"], 15);
        assert_eq!(records[7]["payload"]["attachments_tokens"], 0);

        assert_eq!(
            records[7]["payload"]["acceptance_pack_ids"][0],
            "frontend_visual_verification"
        );
        assert_eq!(records[7]["payload"]["workspace_revision"], 3);
        assert_eq!(records[7]["payload"]["current_validation_count"], 1);
        assert_eq!(records[7]["payload"]["stale_validation_count"], 2);
        assert_eq!(records[8]["event"], "context_snapshot");
        assert_eq!(records[8]["payload"]["system_prompt_tokens"], 50);
        assert_eq!(records[8]["payload"]["tool_definitions_tokens"], 30);
        assert_eq!(records[8]["payload"]["conversation_history_tokens"], 25);
        assert_eq!(records[8]["payload"]["tool_results_tokens"], 15);
        assert_eq!(records[8]["payload"]["attachments_tokens"], 0);
        assert_eq!(
            records[8]["payload"]["tool_results_by_tool"][0]["tool_name"],
            mimir_tools::tool_names::READ_FILE
        );

        assert_eq!(records[9]["event"], "mode_selected");
        assert_eq!(records[9]["payload"]["previous_mode"], "code");
        assert_eq!(records[9]["payload"]["mode"], "run_verify");
        assert_eq!(records[9]["payload"]["workflow_changed"], true);
    }
}
