use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use cersei_agent::events::SessionEvent;
use color_eyre::eyre::{Context, Result};
use serde_json::{Value, json};

use crate::session::SessionConfig;

mod trace_payload;

use trace_payload::event_payload;
pub(crate) use trace_payload::{redact_text, redact_value};

const TRACE_ENV: &str = "MIMIR_AGENT_TRACE";
const TRACE_SCHEMA: &str = "mimir.agent_trace.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTraceSettings {
    pub enabled: bool,
    pub dir: Option<PathBuf>,
}

impl AgentTraceSettings {
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var(TRACE_ENV)
                .ok()
                .is_some_and(|value| trace_enabled_value(&value)),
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

    pub fn record(&self, event: &SessionEvent) {
        let (event_name, payload) = event_payload(event);
        self.record_internal(event_name, &payload);
    }

    pub fn record_agent_rebuilt(&self, active_tools: &[String], available_tools: &[String]) {
        let payload = json!({
            "active_tools": active_tools,
            "available_tools": available_tools,
        });
        self.record_internal("agent_rebuilt", &payload);
    }

    pub fn record_run_finished(&self, payload: &Value) {
        self.record_internal("run_finished", payload);
    }

    fn record_internal(&self, event_name: &str, payload: &Value) {
        if let Ok(mut writer) = self.inner.lock() {
            let _ = writer.write_record(event_name, payload);
        }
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

    use cersei_agent::events::{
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

    fn record_trace_fixture(recorder: &AgentTraceRecorder) {
        recorder.record_agent_rebuilt(
            &[
                cersei_tools::tool_names::READ_FILE.to_string(),
                cersei_tools::tool_names::GREP.to_string(),
                cersei_tools::tool_names::SHELL.to_string(),
            ],
            &[cersei_tools::tool_names::READ_FILE.to_string()],
        );
        record_read_tool_fixture(recorder);
        record_grep_tool_fixture(recorder);
        recorder.record(&SessionEvent::Tool(
            cersei_agent::events::ToolEvent::ResultCompacted(ToolResultCompaction::new(
                ToolResultCompactionStage::OutputCap,
                cersei_tools::tool_names::GREP,
                12_000,
                1_200,
                "structured-cap-profile",
                "retrieval:search",
            )),
        ));
        recorder.record(&SessionEvent::Turn(
            cersei_agent::events::TurnEvent::ModelRequestStarted {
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
            cersei_agent::events::ContextEvent::Snapshot(ContextSnapshot {
                turn: 1,
                message_count: 4,
                usage: cersei_agent::context_analyzer::PromptTokenUsage {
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
                    tool_name: cersei_tools::tool_names::READ_FILE.to_string(),
                    count: 1,
                    chars: 32,
                }],
            }),
        ));

        recorder.record(&SessionEvent::Turn(
            cersei_agent::events::TurnEvent::ModeSelected {
                selected: cersei_agent::turn_mode::SelectedMode::new(
                    cersei_agent::turn_mode::TurnMode::Build(
                        cersei_agent::turn_mode::BuildSubmode::RunVerify,
                    ),
                    cersei_agent::turn_mode::ModeSelectionOrigin::Router,
                ),
                previous_mode: Some(cersei_agent::turn_mode::TurnMode::Build(
                    cersei_agent::turn_mode::BuildSubmode::Code,
                )),
            },
        ));
    }

    fn record_read_tool_fixture(recorder: &AgentTraceRecorder) {
        recorder.record(&SessionEvent::Tool(
            cersei_agent::events::ToolEvent::Started {
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                id: "tool-1".to_string(),
                input: json!({ "paths": ["src/lib.rs"] }),
                presentation: cersei_tools::ToolPresentation::new(
                    cersei_tools::ToolDisplayKind::FileRead,
                ),
            },
        ));
        recorder.record(&SessionEvent::Tool(
            cersei_agent::events::ToolEvent::Finished(crate::state::finished_tool_for_test(
                "tool-1",
                cersei_tools::tool_names::READ_FILE,
                "hello",
                false,
                cersei_tools::ToolOutputProfile::default(),
                cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::FileRead),
                Some(Duration::from_millis(12)),
            )),
        ));
    }

    fn record_grep_tool_fixture(recorder: &AgentTraceRecorder) {
        recorder.record(&SessionEvent::Tool(
            cersei_agent::events::ToolEvent::Started {
                name: cersei_tools::tool_names::GREP.to_string(),
                id: "tool-2".to_string(),
                input: json!({
                    "pattern": "reconnect",
                    "path": "studio/frontend",
                    "limit": 10
                }),
                presentation: cersei_tools::ToolPresentation::new(
                    cersei_tools::ToolDisplayKind::FileContentSearch,
                ),
            },
        ));
        recorder.record(&SessionEvent::Tool(
            cersei_agent::events::ToolEvent::Finished({
                let mut tool = crate::state::finished_tool_for_test(
                    "tool-2",
                    cersei_tools::tool_names::GREP,
                    "studio/frontend/app.ts:12: reconnect",
                    false,
                    cersei_tools::ToolOutputProfile::default(),
                    cersei_tools::ToolPresentation::new(
                        cersei_tools::ToolDisplayKind::FileContentSearch,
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
                .any(|tool| tool == cersei_tools::tool_names::SHELL)
        );
        assert!(
            records[1]["payload"]["available_tools"]
                .as_array()
                .expect("available tools should be an array")
                .iter()
                .any(|tool| tool == cersei_tools::tool_names::READ_FILE)
        );
        assert!(
            records[1]["payload"]["available_tools"]
                .as_array()
                .expect("available tools should be an array")
                .iter()
                .all(|tool| tool != cersei_tools::tool_names::SHELL)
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
            cersei_tools::tool_names::GREP
        );
        assert_eq!(records[6]["payload"]["original_bytes"], 12_000);
        assert_eq!(records[6]["payload"]["compacted_bytes"], 1_200);
        assert_eq!(records[6]["payload"]["saved_bytes"], 10_800);
        assert_eq!(records[7]["event"], "model_request_start");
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
            cersei_tools::tool_names::READ_FILE
        );

        assert_eq!(records[9]["event"], "mode_selected");
        assert_eq!(records[9]["payload"]["previous_mode"], "code");
        assert_eq!(records[9]["payload"]["mode"], "run_verify");
        assert_eq!(records[9]["payload"]["workflow_changed"], true);
    }
}
