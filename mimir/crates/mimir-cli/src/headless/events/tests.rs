use std::time::Duration;

use cersei_agent::{
    AgentOutput, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, SessionMode,
    events::{
        ContextCompactionOutcome, ContextEvent, ContextSnapshot, PlanEvent, PlanModeNudgeEvent,
        PlanModeNudgeKind, RunEvent, SessionEvent, ToolEvent, ToolResultCompaction,
        ToolResultCompactionStage, TurnEvent, UsageEvent,
    },
};
use cersei_provider::registry::{ApiFormat, AuthRequirement, AuthStore, ProviderSpec};
use cersei_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei_types::{Message, StopReason, Usage};
use serde_json::{Value, json};

use crate::{llm::connection::Connection, plan::PlanStore, session::SessionConfig};

use super::{RunState, event_record, summary_record};

fn test_connection(provider_id: &str, model: &str) -> Connection {
    let provider = ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: "http://localhost/v1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
        default_model: model.to_string(),
        models: Vec::new(),
    };
    crate::llm::connection::ConnectionDraft::new(provider, AuthStore::no_credentials())
        .with_model(model)
        .expect("test connection should resolve")
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "summary fixture covers many metrics in one behavior-level assertion"
)]
fn run_summary_exposes_behavior_metrics_from_events() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.trace.enabled = true;
    let plan_store = PlanStore::for_cwd(temp.path());
    let mut state = RunState::new();

    let events = vec![
        SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            turn: 1,
            message_count: 3,
            token_estimate: 1_100,
            system_prompt_tokens: 500,
            tool_definitions_tokens: 400,
            conversation_history_tokens: 200,
            tool_results_tokens: 0,
            attachments_tokens: 0,
            request_local_guidance: Vec::new(),
        }),
        SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
            turn: 1,
            message_count: 3,
            token_estimate: 1_500,
            system_prompt_tokens: 600,
            tool_definitions_tokens: 500,
            conversation_history_tokens: 300,
            tool_results_tokens: 100,
            attachments_tokens: 0,
            input_token_estimate: 1_200,
            output_token_estimate: 300,
            context_window: 200_000,
            tool_result_chars: 30_000,
            tool_result_budget: 50_000,
            compression_level: "off".to_string(),
            tool_results_by_tool: Vec::new(),
        })),
        SessionEvent::Tool(ToolEvent::ResultCompacted(ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            "search_contents_by_grep",
            1_000,
            100,
            "structured-cap-profile",
            "retrieval:search",
        ))),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "search_contents_by_grep".to_string(),
            id: "tool-a".to_string(),
            result: "a".repeat(100),
            is_error: false,
            details: json!({ "anchor_count": 3 }),
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::FileContentSearch),
            duration: Duration::from_millis(12),
        }),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "bash".to_string(),
            id: "tool-b".to_string(),
            result: "not allowed".to_string(),
            is_error: true,
            details: Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Shell),
            duration: Duration::from_millis(2),
        }),
        SessionEvent::Tool(ToolEvent::ResultCompacted(ToolResultCompaction::new(
            ToolResultCompactionStage::ContextFrame,
            "search_contents_by_grep",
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
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["schema"], "mimir.run.v2");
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
    assert_eq!(summary["evidence_anchor_count"], 3);
    assert_eq!(
        summary["largest_tool_result"]["name"],
        "search_contents_by_grep"
    );
    assert_eq!(summary["largest_tool_result"]["bytes"], 100);
    assert_eq!(summary["final_output_length"], 5);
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
fn run_summary_uses_recorded_final_mode() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "session-mode");
    let plan_store = PlanStore::for_cwd(temp.path());
    let mut state = RunState::new();

    state
        .record_event(
            &SessionEvent::Turn(TurnEvent::ModeSelected {
                selected_mode: cersei_agent::turn_mode::TurnMode::Plan,
                mode_family: cersei_agent::turn_mode::ModeFamily::Plan,
                allowed_modes: vec![cersei_agent::turn_mode::TurnMode::Plan],
                origin: cersei_agent::turn_mode::ModeSelectionOrigin::Requested,
            }),
            &session,
            &plan_store,
            SessionMode::Build,
        )
        .expect("mode selection should record");

    let summary = summary_record(
        "run_complete",
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["mode"], "plan");
}

#[test]
fn event_records_include_context_breakdown_fields() {
    let state = RunState::new();
    let request_record = event_record(
        &SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            turn: 1,
            message_count: 3,
            token_estimate: 1_100,
            system_prompt_tokens: 500,
            tool_definitions_tokens: 400,
            conversation_history_tokens: 200,
            tool_results_tokens: 0,
            attachments_tokens: 0,
            request_local_guidance: Vec::new(),
        }),
        &state,
    );
    let context_record = event_record(
        &SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
            turn: 1,
            message_count: 3,
            token_estimate: 1_500,
            system_prompt_tokens: 600,
            tool_definitions_tokens: 500,
            conversation_history_tokens: 300,
            tool_results_tokens: 100,
            attachments_tokens: 0,
            input_token_estimate: 1_200,
            output_token_estimate: 300,
            context_window: 200_000,
            tool_result_chars: 30_000,
            tool_result_budget: 50_000,
            compression_level: "off".to_string(),
            tool_results_by_tool: Vec::new(),
        })),
        &state,
    );

    assert_eq!(request_record["system_prompt_tokens"], 500);
    assert_eq!(request_record["tool_definitions_tokens"], 400);
    assert_eq!(request_record["conversation_history_tokens"], 200);
    assert_eq!(request_record["tool_results_tokens"], 0);
    assert_eq!(request_record["attachments_tokens"], 0);
    assert_eq!(context_record["system_prompt_tokens"], 600);
    assert_eq!(context_record["tool_definitions_tokens"], 500);
    assert_eq!(context_record["conversation_history_tokens"], 300);
    assert_eq!(context_record["tool_results_tokens"], 100);
    assert_eq!(context_record["attachments_tokens"], 0);
}

#[test]
fn event_records_include_mode_selection_and_switch() {
    let state = RunState::new();
    let selected = event_record(
        &SessionEvent::Turn(TurnEvent::ModeSelected {
            selected_mode: cersei_agent::turn_mode::TurnMode::Build(
                cersei_agent::turn_mode::BuildSubmode::RunVerify,
            ),
            mode_family: cersei_agent::turn_mode::ModeFamily::RunVerify,
            allowed_modes: vec![cersei_agent::turn_mode::TurnMode::Build(
                cersei_agent::turn_mode::BuildSubmode::RunVerify,
            )],
            origin: cersei_agent::turn_mode::ModeSelectionOrigin::Requested,
        }),
        &state,
    );
    let switched = event_record(
        &SessionEvent::Turn(TurnEvent::ModeSwitched {
            from: cersei_agent::turn_mode::TurnMode::Build(
                cersei_agent::turn_mode::BuildSubmode::RunVerify,
            ),
            to: cersei_agent::turn_mode::TurnMode::Build(
                cersei_agent::turn_mode::BuildSubmode::Code,
            ),
            mode_family: cersei_agent::turn_mode::ModeFamily::CodeTask,
            reason: "source edits are required".to_string(),
        }),
        &state,
    );

    assert_eq!(selected["event"], "mode_selected");
    assert_eq!(selected["selected_mode"], "run_verify");
    assert_eq!(selected["mode_family"], "run_verify");
    assert_eq!(selected["allowed_modes"], serde_json::json!(["run_verify"]));
    assert_eq!(selected["origin"], "requested");
    assert_eq!(switched["event"], "mode_switched");
    assert_eq!(switched["from"], "run_verify");
    assert_eq!(switched["to"], "code");
    assert_eq!(switched["mode_family"], "code_task");
}

#[test]
fn event_records_include_compaction_outcome_fields() {
    let state = RunState::new();
    let breakdown = ContextTokenBreakdown {
        total_tokens: 11_133,
        system_prompt_tokens: 4_000,
        tool_definitions_tokens: 4_500,
        conversation_history_tokens: 2_000,
        tool_results_tokens: 633,
        attachments_tokens: 0,
    };

    let record = event_record(
        &SessionEvent::Context(ContextEvent::CompactionCompleted(
            ContextCompactionOutcome {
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
                status: ContextCompactionStatus::Ineffective,
                reason: Some(ContextCompactionReason::NoTokenSavings),
                strategy: Some(ContextCompactionStrategy::LlmSummary),
                before_breakdown: breakdown,
                after_breakdown: ContextTokenBreakdown {
                    total_tokens: 11_133,
                    conversation_history_tokens: 2_000,
                    ..breakdown
                },
                summary: "Kept current task state.".to_string(),
            },
        )),
        &state,
    );

    assert_eq!(record["event"], "context_compaction_completed");
    assert_eq!(record["status"], "ineffective");
    assert_eq!(record["reason"], "no_token_savings");
    assert_eq!(record["strategy"], "llm_summary");
    assert_eq!(record["input_token_estimate"], 9_800);
    assert_eq!(record["output_token_estimate"], 1_150);
    assert_eq!(record["before_breakdown"]["total_tokens"], 11_133);
    assert_eq!(record["after_breakdown"]["total_tokens"], 11_133);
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
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            cache_prompt_tokens: 0,
        }),
        SessionEvent::Tool(ToolEvent::Finished {
            name: "Read".to_string(),
            id: "tool-a".to_string(),
            result: "abc".to_string(),
            is_error: false,
            details: Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::FileRead),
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
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["turns"], 3);
    assert_eq!(summary["tool_calls"], 1);
    assert_eq!(summary["usage"]["input_tokens"], 104_000);
    assert_eq!(summary["usage"]["output_tokens"], 3_300);
    assert_eq!(summary["usage"]["total_tokens"], 107_300);
    assert_eq!(summary["error"], "Plan Mode stopped without SubmitPlan");
}
