use std::time::Duration;

use cersei::{
    AgentOutput, SessionMode,
    events::{
        ContextEvent, ContextSnapshot, PlanEvent, PlanModeNudgeEvent, PlanModeNudgeKind, RunEvent,
        SessionEvent, ToolEvent, ToolResultCompaction, ToolResultCompactionStage, TurnEvent,
        UsageEvent,
    },
    provider::router::RegistryAuth,
    tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation},
    types::{Message, StopReason, Usage},
};
use serde_json::{Value, json};

use crate::{
    graph::{GraphStatus, IndexState, SidecarState},
    llm::connection::Connection,
    plan::PlanStore,
    session::{SessionConfig, ToolProfile},
};

use super::{RunState, summary_record};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "summary fixture covers many metrics in one behavior-level assertion"
)]
fn run_summary_exposes_behavior_metrics_from_events() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.trace.enabled = true;
    session.tool_profile = ToolProfile::Graph;
    let plan_store = PlanStore::for_cwd(temp.path());
    let mut state = RunState::new();

    let events = vec![
        SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            turn: 1,
            message_count: 3,
            token_estimate: 1_100,
            request_local_guidance: Vec::new(),
        }),
        SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
            turn: 1,
            message_count: 3,
            token_estimate: 1_500,
            input_token_estimate: 1_200,
            output_token_estimate: 300,
            context_window: 200_000,
            tool_result_chars: 30_000,
            tool_result_budget: 50_000,
            compression_level: "off".to_string(),
            tool_results_by_tool: Vec::new(),
        })),
        SessionEvent::Tool(ToolEvent::ResultCompacted(ToolResultCompaction::new(
            ToolResultCompactionStage::PreContextCap,
            "find_code",
            1_000,
            100,
            "structured-cap-profile",
            "retrieval:search",
        ))),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "find_code".to_string(),
            id: "tool-a".to_string(),
            result: "a".repeat(100),
            is_error: false,
            details: json!({ "anchor_count": 3 }),
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Graph),
            duration: Duration::from_millis(12),
        }),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "Bash".to_string(),
            id: "tool-b".to_string(),
            result: "not allowed".to_string(),
            is_error: true,
            details: Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Shell),
            duration: Duration::from_millis(2),
        }),
        SessionEvent::Tool(ToolEvent::ResultCompacted(ToolResultCompaction::new(
            ToolResultCompactionStage::Budget,
            "find_code",
            100,
            30,
            "structured-budget-profile",
            "retrieval:search",
        ))),
        SessionEvent::Plan(PlanEvent::ModeNudged(PlanModeNudgeEvent {
            kind: PlanModeNudgeKind::SubmitPlan,
            count: 1,
            max: 2,
        })),
        SessionEvent::Run(RunEvent::Complete(Box::new(AgentOutput {
            message: Message::assistant("final"),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                total_tokens: 15,
                cost_usd: None,
                provider_usage: Value::Null,
                ..Default::default()
            },
            stop_reason: StopReason::EndTurn,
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
            auth: RegistryAuth::NoAuth,
            model: "model-a".to_string(),
        },
        &GraphStatus {
            sidecar: SidecarState::Connected,
            index: IndexState::Ready,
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
    assert_eq!(summary["graph_tool_usage_count"], 1);
    assert_eq!(summary["fallback_classic_tool_usage_count"], 1);
    assert_eq!(summary["evidence_anchor_count"], 3);
    assert_eq!(summary["largest_tool_result"]["name"], "find_code");
    assert_eq!(summary["largest_tool_result"]["bytes"], 100);
    assert_eq!(summary["final_output_length"], 5);
    assert_eq!(summary["graph"]["enabled"], true);
    assert_eq!(summary["graph"]["project"], "project-a");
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
            reasoning_tokens: 900,
        }),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "Read".to_string(),
            id: "tool-a".to_string(),
            result: "abc".to_string(),
            is_error: false,
            details: Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::FileOpen),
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
            auth: RegistryAuth::NoAuth,
            model: "model-a".to_string(),
        },
        &GraphStatus::disabled(),
        &state,
    );

    assert_eq!(summary["turns"], 3);
    assert_eq!(summary["tool_calls"], 1);
    assert_eq!(summary["usage"]["input_tokens"], 104_000);
    assert_eq!(summary["usage"]["output_tokens"], 3_300);
    assert_eq!(summary["usage"]["total_tokens"], 107_300);
    assert_eq!(summary["error"], "Plan Mode stopped without SubmitPlan");
}
