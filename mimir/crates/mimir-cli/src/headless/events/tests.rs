use std::time::Duration;

use mimir_agent::{
    AgentOutput, SessionMode,
    events::{
        ContextEvent, ContextSnapshot, PlanEvent, RunEvent, SessionEvent, ToolEvent,
        ToolResultCompaction, ToolResultCompactionStage, TurnEvent, UsageEvent,
    },
};
use mimir_memory::{JsonlSessionStore, PlanLifecycleStatus, SessionDisplayItem, SessionLeafTarget};
use mimir_provider::registry::{
    ApiFormat, AuthRequirement, AuthStore, CredentialKind, ModelSpec, ProviderSpec,
};
use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use mimir_types::{Message, PlanDeliveryStage, PlanProposal, PlanTab, StopReason, Usage};
use serde_json::{Value, json};

use super::{RunState, event_record, summary_record};
use crate::{
    llm::connection::Connection, plan::PlanStore, runtime::SessionEventPersistence,
    session::SessionConfig,
};

#[test]
fn receipt_completion_resyncs_terminal_state_without_agent_output() {
    for (reason, error) in [
        (StopReason::EndTurn, None),
        (StopReason::Cancelled, Some("run cancelled")),
        (StopReason::Deadline, Some("execution deadline reached")),
        (StopReason::Error, Some("agent run failed")),
    ] {
        let mut state = RunState::new();
        assert!(!state.is_complete());
        state.complete(reason.clone());
        assert!(state.is_complete());
        assert!(
            state.output().is_none(),
            "completion must not fabricate model output"
        );
        assert_eq!(state.stop_reason(), Some(&reason));
        assert_eq!(state.terminal_error(), error);
        assert_eq!(state.is_cancelled(), reason == StopReason::Cancelled);
    }
}

async fn apply_event(
    state: &mut RunState,
    event: &SessionEvent,
    session: &SessionConfig,
    plan_store: &PlanStore,
    session_store: &JsonlSessionStore,
    mode: SessionMode,
) {
    let plan_document =
        SessionEventPersistence::apply(event, mode, session, plan_store, session_store)
            .await
            .expect("event persistence should succeed");
    state.observe_event(event, mode, plan_document);
}

fn agent_output(text: &str, turns: u32, total_tokens: u64) -> AgentOutput {
    AgentOutput {
        message: Message::assistant(text),
        usage: Usage {
            total_tokens,
            ..Usage::default()
        },
        stop_reason: StopReason::EndTurn,
        turns,
        tool_calls: Vec::new(),
        execution: mimir_agent::ExecutionController::new(None)
            .finish(mimir_agent::ExecutionTerminalCause::Completed),

        goal_completion: None,
    }
}

fn test_connection(provider_id: &str, model: &str) -> Connection {
    let provider = ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: "http://localhost/v1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,

        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model.to_string(),
        models: vec![ModelSpec::new(model)],
    };
    crate::llm::connection::ConnectionDraft::new(provider, AuthStore::no_credentials())
        .with_model(model)
        .expect("test connection should resolve")
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the regression keeps lifecycle transitions and artifact ownership assertions together"
)]
async fn plan_events_persist_review_pending_lifecycle() {
    for updated in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let session_id = if updated {
            "headless-plan-updated"
        } else {
            "headless-plan-submitted"
        };
        let session = SessionConfig::with_id(temp.path(), session_id);
        let memory = mimir_memory::JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        memory
            .checkpoint(session_id, &[Message::user("create a plan")], &[])
            .await
            .expect("session should initialize");
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();
        let plan = PlanProposal {
            name: "Headless lifecycle".to_string(),
            tabs: vec![PlanTab {
                title: "Requirements".to_string(),
                body: "Persist the lifecycle".to_string(),
            }],
            delivery_steps: vec![PlanDeliveryStage {
                title: "Persist".to_string(),
                body: "Append ReviewPending".to_string(),
            }],
        };
        let tool_id = if updated {
            "plan-update"
        } else {
            "plan-submit"
        };
        let original = if updated {
            let original = plan_store.save_submitted(session_id, &plan).unwrap();
            memory
                .append_entries(
                    session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PlanLifecycle(
                        original.lifecycle(
                            PlanLifecycleStatus::ReviewPending,
                            mimir_memory::PlanNoticeKind::Submitted,
                            None,
                        ),
                    )],
                )
                .await
                .unwrap();
            Some(original)
        } else {
            None
        };
        let event = if updated {
            SessionEvent::Plan(PlanEvent::Updated {
                artifact_path: original.as_ref().unwrap().path.clone(),
                id: tool_id.to_string(),
                session_id: session_id.to_string(),
                plan,
            })
        } else {
            SessionEvent::Plan(PlanEvent::Submitted {
                id: tool_id.to_string(),
                session_id: session_id.to_string(),
                plan,
            })
        };

        apply_event(
            &mut state,
            &event,
            &session,
            &plan_store,
            &memory,
            SessionMode::Plan,
        )
        .await;

        let restored_memory =
            mimir_memory::JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
        let restored = restored_memory
            .project_session(session_id, SessionLeafTarget::Default)
            .await
            .expect("session should restore from disk");
        let lifecycle = restored
            .plan_lifecycle
            .as_ref()
            .expect("headless plan should have an authoritative lifecycle");
        assert_eq!(
            restored
                .display_items
                .iter()
                .filter(|item| matches!(&item.item, SessionDisplayItem::PlanLifecycle(_)))
                .count(),
            1 + usize::from(updated),
            "each plan event should persist exactly one lifecycle"
        );

        assert_eq!(lifecycle.status, PlanLifecycleStatus::ReviewPending);

        assert_eq!(
            lifecycle.notice_kind,
            if updated {
                mimir_memory::PlanNoticeKind::Updated
            } else {
                mimir_memory::PlanNoticeKind::Submitted
            }
        );
        assert_eq!(lifecycle.source_tool_id.as_deref(), Some(tool_id));
        let lifecycle_path = lifecycle.artifact.path_in(&session.cwd);
        assert_eq!(
            Some(lifecycle_path.as_path()),
            state.plan_path().map(std::path::PathBuf::as_path)
        );
    }
}

#[tokio::test]
async fn plan_updates_preserve_disk_restored_artifact_identity() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session_id = "headless-existing-plan";
    let session = SessionConfig::with_id(temp.path(), session_id);
    let memory = mimir_memory::JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
    memory
        .checkpoint(session_id, &[Message::user("refine the plan")], &[])
        .await
        .expect("session should initialize");
    let plan_store = PlanStore::for_cwd(temp.path());
    let original = plan_store
        .save_submitted(
            session_id,
            &PlanProposal {
                name: "Original plan".to_string(),
                tabs: vec![PlanTab {
                    title: "Requirements".to_string(),
                    body: "Keep the existing artifact".to_string(),
                }],
                delivery_steps: crate::plan::tests::proposal("Original plan").delivery_steps,
            },
        )
        .expect("existing plan should save");
    memory
        .append_entries(
            session_id,
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                original.lifecycle(
                    PlanLifecycleStatus::ReviewPending,
                    mimir_memory::PlanNoticeKind::Submitted,
                    Some("initial".to_string()),
                ),
            )],
        )
        .await
        .expect("existing lifecycle should persist");

    let mut state = RunState::new();
    for (tool_id, name) in [
        ("plan-update-1", "First refinement"),
        ("plan-update-2", "Second refinement"),
    ] {
        apply_event(
            &mut state,
            &SessionEvent::Plan(PlanEvent::Updated {
                artifact_path: original.path.clone(),
                id: tool_id.to_string(),
                session_id: session_id.to_string(),
                plan: PlanProposal {
                    name: name.to_string(),
                    tabs: vec![PlanTab {
                        title: "Requirements".to_string(),
                        body: format!("Apply {name}"),
                    }],
                    delivery_steps: crate::plan::tests::proposal(name).delivery_steps,
                },
            }),
            &session,
            &plan_store,
            &memory,
            SessionMode::Plan,
        )
        .await;

        assert_eq!(state.plan_path(), Some(&original.path));
    }

    let restored_memory =
        mimir_memory::JsonlSessionStore::with_cwd(session.dir.clone(), &session.cwd);
    let restored = restored_memory
        .project_session(session_id, SessionLeafTarget::Default)
        .await
        .expect("session should restore from disk");
    let lifecycle = restored
        .plan_lifecycle
        .as_ref()
        .expect("updated plan should remain active");

    assert_eq!(lifecycle.artifact.slug, original.slug);
    assert_eq!(lifecycle.artifact.path_in(&session.cwd), original.path);
    assert_eq!(lifecycle.source_tool_id.as_deref(), Some("plan-update-2"));

    assert_eq!(lifecycle.notice_kind, mimir_memory::PlanNoticeKind::Updated);
    assert_eq!(
        restored
            .display_items
            .iter()
            .filter(|item| matches!(&item.item, SessionDisplayItem::PlanLifecycle(_)))
            .count(),
        3,
        "the initial lifecycle and each update should appear exactly once"
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "summary fixture covers many metrics in one behavior-level assertion"
)]
async fn run_summary_exposes_behavior_metrics_from_events() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.trace.enabled = true;
    let plan_store = PlanStore::for_cwd(temp.path());

    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    let events = vec![
        SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            model: "test-model".to_string(),
            reasoning_effort: None,
            turn: 1,
            message_count: 3,
            token_estimate: 1_100,
            system_prompt_tokens: 500,
            tool_definitions_tokens: 400,
            conversation_history_tokens: 200,
            tool_results_tokens: 0,
            attachments_tokens: 0,
            request_local_guidance: Vec::new(),

            acceptance_pack_ids: Vec::new(),
            workspace_revision: 0,
            current_validation_count: 0,
            stale_validation_count: 0,
            stable_instructions_hash: "stable".to_string(),
            tool_schema_hash: "tools".to_string(),
            prompt_cache_key_hash: Some("cache-key".to_string()),
            provider_session_id_hash: Some("provider-session".to_string()),
        }),
        SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
            turn: 1,
            message_count: 3,
            usage: mimir_agent::context_analyzer::PromptTokenUsage {
                used_prompt_tokens: 1_500,
                confirmed_prompt_tokens: 1_200,
                estimated_tail_tokens: 300,
                provider_confirmed: true,
            },

            system_prompt_tokens: 600,
            tool_definitions_tokens: 500,
            conversation_history_tokens: 300,
            tool_results_tokens: 100,
            attachments_tokens: 0,
            context_window: 200_000,
            tool_result_chars: 30_000,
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
        SessionEvent::Tool(ToolEvent::Finished({
            let mut tool = crate::state::finished_tool_for_test(
                "tool-a",
                "search_contents_by_grep",
                &"a".repeat(1_000),
                false,
                ToolOutputProfile::default(),
                ToolPresentation::new(ToolDisplayKind::FileContentSearch, "Search contents"),
                Some(Duration::from_millis(12)),
            );
            tool.model_result = "a".repeat(100);
            tool.details["anchor_count"] = json!(3);
            tool
        })),
        SessionEvent::Tool(ToolEvent::Finished(crate::state::finished_tool_for_test(
            "tool-b",
            "shell",
            "not allowed",
            true,
            ToolOutputProfile::default(),
            ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
            Some(Duration::from_millis(2)),
        ))),
        SessionEvent::Run(RunEvent::Complete(Box::new(AgentOutput {
            message: Message::assistant("final"),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                total_tokens: 15,
                provider_usage: Value::Null,
                ..Default::default()
            },
            stop_reason: StopReason::EndTurn,
            turns: 2,
            tool_calls: Vec::new(),
            execution: mimir_agent::ExecutionController::new(None)
                .finish(mimir_agent::ExecutionTerminalCause::Completed),

            goal_completion: None,
        }))),
    ];

    for event in events {
        apply_event(
            &mut state,
            &event,
            &session,
            &plan_store,
            &memory,
            SessionMode::Plan,
        )
        .await;
    }

    let summary = summary_record(
        &session,
        SessionMode::Plan,
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["schema"], "mimir.run.v2");
    assert_eq!(summary["event"], "run_finished");
    assert_eq!(summary["outcome"], "completed");
    assert_eq!(summary["mode"], "plan");
    assert_eq!(summary["provider"], "test/model-a");
    assert_eq!(summary["output_text"], "final");
    assert_eq!(summary["max_token_estimate"], 1_500);
    assert_eq!(summary["observed_tool_result_bytes"], 1_011);
    assert_eq!(summary["original_tool_result_bytes"], 1_011);
    assert_eq!(summary["compacted_tool_result_bytes"], 111);
    assert_eq!(summary["compaction_count"], 1);
    assert_eq!(summary["tool_error_count"], 1);
    assert_eq!(summary["evidence_anchor_count"], 3);
    assert_eq!(
        summary["largest_tool_result"]["name"],
        "search_contents_by_grep"
    );

    assert_eq!(summary["largest_tool_result"]["bytes"], 1_000);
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
fn accepted_goal_deliverable_is_the_headless_output() {
    let temp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(temp.path(), "goal-deliverable");
    let answer = "The requested implementation is ready.";
    let mut state = RunState::new();
    let mut output = agent_output(answer, 1, 4);
    output.goal_completion = Some(mimir_types::GoalCompletion {
        outcome: "shipped".to_string(),
        verification: "tests passed".to_string(),
    });
    state.observe_event(
        &SessionEvent::Run(RunEvent::Complete(Box::new(output))),
        SessionMode::Build,
        None,
    );

    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["output_text"], answer);
}

#[test]
fn deadline_run_summary_is_an_error_with_an_honest_cause() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "session-deadline");
    let mut state = RunState::new();
    state.observe_event(
        &SessionEvent::Run(RunEvent::Complete(Box::new(AgentOutput {
            message: Message::assistant(""),
            usage: Usage::default(),
            stop_reason: StopReason::Deadline,
            turns: 1,
            tool_calls: Vec::new(),
            execution: mimir_agent::ExecutionController::new(None)
                .finish(mimir_agent::ExecutionTerminalCause::Deadline),
            goal_completion: None,
        }))),
        SessionMode::Build,
        None,
    );

    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["outcome"], "error");
    assert_eq!(summary["stop_reason"], "deadline");
    assert_eq!(summary["execution"]["terminalCause"], "deadline");
    assert_eq!(summary["error"], "execution deadline reached");
    assert_eq!(state.terminal_error(), Some("execution deadline reached"));
    state.request_cancel();
    assert!(
        !state.is_cancelled(),
        "a late signal cannot replace the deadline"
    );
    assert_eq!(state.terminal_error(), Some("execution deadline reached"));
}

#[test]
fn cancelled_run_summary_preserves_actual_terminal_and_never_reports_completed() {
    let temp = tempfile::tempdir().unwrap();
    let session = SessionConfig::with_id(temp.path(), "session-cancelled");
    let mut state = RunState::new();
    state.observe_event(
        &SessionEvent::Run(RunEvent::Complete(Box::new(AgentOutput {
            message: Message::assistant("partial evidence"),
            usage: Usage::default(),
            stop_reason: StopReason::Cancelled,
            turns: 1,
            tool_calls: Vec::new(),
            execution: mimir_agent::ExecutionController::new(None)
                .finish(mimir_agent::ExecutionTerminalCause::UserCancelled),
            goal_completion: None,
        }))),
        SessionMode::Build,
        None,
    );
    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );
    assert_eq!(summary["outcome"], "cancelled");
    assert_eq!(summary["output_text"], "partial evidence");
    assert_eq!(summary["stop_reason"], "cancelled");
    assert_eq!(summary["execution"]["terminalCause"], "user_cancelled");
    assert_eq!(state.terminal_error(), Some("run cancelled"));
    assert!(super::super::runner::validate_terminal_state(&state).is_err());

    let mut incomplete = RunState::new();
    incomplete.request_cancel();
    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &incomplete,
    );
    assert_eq!(summary["outcome"], "cancelled");
    assert!(
        summary["execution"].is_null(),
        "do not fabricate a drained terminal event"
    );
    incomplete.observe_event(
        &SessionEvent::Run(RunEvent::Error {
            message: "provider failed".into(),
            diagnostic: mimir_types::FailureDiagnostic::Internal,
        }),
        SessionMode::Build,
        None,
    );
    assert!(!incomplete.is_cancelled());
    assert_eq!(incomplete.terminal_error(), Some("provider failed"));
}

#[tokio::test]
async fn run_summary_uses_recorded_final_mode() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "session-mode");
    let plan_store = PlanStore::for_cwd(temp.path());

    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    apply_event(
        &mut state,
        &SessionEvent::Turn(TurnEvent::ModeSelected {
            selected: mimir_agent::turn_mode::SelectedMode::new(
                mimir_agent::turn_mode::TurnMode::Plan,
                mimir_agent::turn_mode::ModeSelectionOrigin::Requested,
            ),
            previous_mode: None,
        }),
        &session,
        &plan_store,
        &memory,
        SessionMode::Build,
    )
    .await;

    let summary = summary_record(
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
            model: "test-model".to_string(),
            reasoning_effort: Some(mimir_provider::registry::ReasoningEffort::High),
            turn: 1,
            message_count: 3,
            token_estimate: 1_100,
            system_prompt_tokens: 500,
            tool_definitions_tokens: 400,
            conversation_history_tokens: 200,
            tool_results_tokens: 0,
            attachments_tokens: 0,
            request_local_guidance: Vec::new(),

            acceptance_pack_ids: vec!["frontend_visual_verification".to_string()],
            workspace_revision: 7,
            current_validation_count: 2,
            stale_validation_count: 1,
            stable_instructions_hash: "stable".to_string(),
            tool_schema_hash: "tools".to_string(),
            prompt_cache_key_hash: Some("cache-key".to_string()),
            provider_session_id_hash: Some("provider-session".to_string()),
        }),
        &state,
    );
    let context_record = event_record(
        &SessionEvent::Context(ContextEvent::Snapshot(ContextSnapshot {
            turn: 1,
            message_count: 3,
            usage: mimir_agent::context_analyzer::PromptTokenUsage {
                used_prompt_tokens: 1_500,
                confirmed_prompt_tokens: 1_200,
                estimated_tail_tokens: 300,
                provider_confirmed: true,
            },

            system_prompt_tokens: 600,
            tool_definitions_tokens: 500,
            conversation_history_tokens: 300,
            tool_results_tokens: 100,
            attachments_tokens: 0,
            context_window: 200_000,
            tool_result_chars: 30_000,
            tool_results_by_tool: Vec::new(),
        })),
        &state,
    );

    assert_eq!(request_record["model"], "test-model");
    assert_eq!(request_record["reasoning_effort"], "high");
    assert_eq!(request_record["system_prompt_tokens"], 500);
    assert_eq!(request_record["tool_definitions_tokens"], 400);
    assert_eq!(request_record["conversation_history_tokens"], 200);
    assert_eq!(request_record["tool_results_tokens"], 0);
    assert_eq!(request_record["attachments_tokens"], 0);

    assert_eq!(
        request_record["acceptance_pack_ids"][0],
        "frontend_visual_verification"
    );
    assert_eq!(request_record["workspace_revision"], 7);
    assert_eq!(request_record["current_validation_count"], 2);
    assert_eq!(request_record["stale_validation_count"], 1);
    assert_eq!(context_record["system_prompt_tokens"], 600);
    assert_eq!(context_record["tool_definitions_tokens"], 500);
    assert_eq!(context_record["conversation_history_tokens"], 300);
    assert_eq!(context_record["tool_results_tokens"], 100);
    assert_eq!(context_record["attachments_tokens"], 0);
}

#[test]
fn event_records_include_mode_selection() {
    let state = RunState::new();
    let selected = event_record(
        &SessionEvent::Turn(TurnEvent::ModeSelected {
            selected: mimir_agent::turn_mode::SelectedMode::new(
                mimir_agent::turn_mode::TurnMode::Build(
                    mimir_agent::turn_mode::BuildSubmode::RunVerify,
                ),
                mimir_agent::turn_mode::ModeSelectionOrigin::Requested,
            ),
            previous_mode: Some(mimir_agent::turn_mode::TurnMode::Build(
                mimir_agent::turn_mode::BuildSubmode::Investigate,
            )),
        }),
        &state,
    );

    assert_eq!(selected["event"], "mode_selected");
    assert_eq!(selected["session_mode"], "build");
    assert_eq!(selected["mode"], "run_verify");
    assert_eq!(selected["origin"], "requested");

    assert_eq!(selected["previous_mode"], "investigate");
    assert_eq!(selected["workflow_changed"], true);
}

#[test]
fn event_records_include_checkpoint_lifecycle_fields() {
    let state = RunState::new();
    let record = event_record(
        &SessionEvent::Context(ContextEvent::CheckpointMeasurement(
            mimir_agent::events::HistoryCheckpointMeasurement {
                checkpoint_id: "checkpoint-1".to_string(),
                basis: mimir_memory::SessionCompactionMeasurementBasis::AssembledRequest,
                trigger: mimir_memory::SessionCompactionTrigger::Automatic,
                cause: "assembled request pressure".to_string(),
                before_request_tokens: 120_000,
                after_request_tokens: 40_000,
                execution: mimir_agent::ExecutionController::new(None).snapshot(),
            },
        )),
        &state,
    );

    assert_eq!(record["event"], "history_checkpoint_measurement");
    assert_eq!(record["trigger"], "Automatic");
    assert_eq!(record["cause"], "assembled request pressure");
    assert_eq!(record["before_request_tokens"], 120_000);
    assert_eq!(record["after_request_tokens"], 40_000);
    assert_eq!(record["execution"]["hardDeadlineReached"], false);
    assert!(record["execution"]["remainingMs"].is_null());
    assert!(record.get("ordering").is_none());
    assert!(record.get("source_run_id").is_none());
}

#[tokio::test]
async fn run_summary_uses_observed_metrics_when_run_errors_before_complete() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.trace.enabled = true;
    let plan_store = PlanStore::for_cwd(temp.path());

    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    for event in [
        SessionEvent::Turn(TurnEvent::Started { turn: 3 }),
        SessionEvent::Usage(UsageEvent::Cumulative {
            request: Usage::default(),
            cumulative: Usage {
                input_tokens: 104_000,
                output_tokens: 3_300,
                reasoning_tokens: 900,
                ..Default::default()
            },
        }),
        SessionEvent::Tool(ToolEvent::Finished(crate::state::finished_tool_for_test(
            "tool-a",
            "Read",
            "abc",
            false,
            ToolOutputProfile::default(),
            ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
            Some(Duration::from_millis(1)),
        ))),
        SessionEvent::Run(RunEvent::ExecutionFinished(
            mimir_agent::ExecutionController::new(None)
                .finish(mimir_agent::ExecutionTerminalCause::ProviderFailure),
        )),
        SessionEvent::Run(RunEvent::Error {
            message: "provider failed before completion".to_string(),
            diagnostic: mimir_types::FailureDiagnostic::Internal,
        }),
    ] {
        apply_event(
            &mut state,
            &event,
            &session,
            &plan_store,
            &memory,
            SessionMode::Plan,
        )
        .await;
    }

    let summary = summary_record(
        &session,
        SessionMode::Plan,
        &test_connection("test", "model-a"),
        &state,
    );

    assert_eq!(summary["turns"], 3);
    assert_eq!(summary["tool_calls"], 1);
    assert_eq!(summary["usage"]["input_tokens"], 104_000);
    assert_eq!(summary["usage"]["output_tokens"], 3_300);
    assert_eq!(summary["usage"]["total_tokens"], 108_200);
    assert_eq!(summary["error"], "provider failed before completion");

    assert_eq!(summary["execution"]["terminalCause"], "provider_failure");
}

#[tokio::test]
async fn pinned_primary_success_survives_late_success_and_aggregates_metrics() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "pinned-success");
    let plan_store = PlanStore::for_cwd(temp.path());
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    for event in [
        SessionEvent::Stream(mimir_agent::events::StreamEvent::TextDelta {
            index: 0,
            text: "primary".to_string(),
        }),
        SessionEvent::Run(RunEvent::Complete(Box::new(agent_output("primary", 2, 20)))),
    ] {
        apply_event(
            &mut state,
            &event,
            &session,
            &plan_store,
            &memory,
            SessionMode::Build,
        )
        .await;
    }
    state.pin_primary_result();

    for event in [
        SessionEvent::Stream(mimir_agent::events::StreamEvent::TextDelta {
            index: 0,
            text: "supplementary".to_string(),
        }),
        SessionEvent::Tool(ToolEvent::Finished(crate::state::finished_tool_for_test(
            "late-tool",
            "read_file",
            "late evidence",
            false,
            ToolOutputProfile::default(),
            ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
            Some(Duration::from_millis(3)),
        ))),
        SessionEvent::Usage(UsageEvent::Cumulative {
            request: Usage::default(),
            cumulative: Usage {
                input_tokens: 30,
                output_tokens: 10,
                ..Default::default()
            },
        }),
        SessionEvent::Run(RunEvent::Complete(Box::new(agent_output(
            "supplementary",
            3,
            40,
        )))),
    ] {
        apply_event(
            &mut state,
            &event,
            &session,
            &plan_store,
            &memory,
            SessionMode::Build,
        )
        .await;
    }

    assert_eq!(state.final_text(), "primary");
    assert_eq!(state.streamed_text(), "primary");
    assert_eq!(state.output().expect("primary output").text(), "primary");
    assert_eq!(state.error(), None);
    assert!(state.is_complete());
    assert_eq!(state.total_turns(), 5);
    assert_eq!(state.usage().expect("aggregate usage").total_tokens, 40);
    assert_eq!(state.tools().len(), 1);
    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );
    assert_eq!(summary["outcome"], "completed");
    assert_eq!(summary["output_text"], "primary");
    assert_eq!(summary["final_output_length"], 7);
    assert_eq!(summary["turns"], 5);
    assert_eq!(summary["usage"]["total_tokens"], 40);
    assert_eq!(summary["tool_calls"], 1);
}

#[tokio::test]
async fn pinned_primary_success_survives_late_error() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "pinned-late-error");
    let plan_store = PlanStore::for_cwd(temp.path());
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    apply_event(
        &mut state,
        &SessionEvent::Run(RunEvent::Complete(Box::new(agent_output("primary", 1, 10)))),
        &session,
        &plan_store,
        &memory,
        SessionMode::Build,
    )
    .await;
    state.pin_primary_result();
    apply_event(
        &mut state,
        &SessionEvent::Run(RunEvent::Error {
            message: "late failure".to_string(),
            diagnostic: mimir_types::FailureDiagnostic::Internal,
        }),
        &session,
        &plan_store,
        &memory,
        SessionMode::Build,
    )
    .await;

    assert_eq!(state.final_text(), "primary");
    assert_eq!(state.error(), None);
    assert!(state.is_complete());
    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );
    assert_eq!(summary["outcome"], "completed");
    assert!(summary["error"].is_null());

    // Structured output settles the entire request after the integration drain.
    state.refresh_primary_result();
    let summary = summary_record(
        &session,
        SessionMode::Build,
        &test_connection("test", "model-a"),
        &state,
    );
    assert_eq!(summary["outcome"], "error");
    assert_eq!(summary["error"], "late failure");
}

#[tokio::test]
async fn refreshed_primary_result_promotes_a_successful_subagent_follow_up() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "refreshed-primary");
    let plan_store = PlanStore::for_cwd(temp.path());
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    apply_event(
        &mut state,
        &SessionEvent::Run(RunEvent::Complete(Box::new(agent_output(
            "agents running",
            1,
            10,
        )))),
        &session,
        &plan_store,
        &memory,
        SessionMode::Build,
    )
    .await;
    state.pin_primary_result();
    apply_event(
        &mut state,
        &SessionEvent::Run(RunEvent::Complete(Box::new(agent_output(
            "integrated result",
            1,
            20,
        )))),
        &session,
        &plan_store,
        &memory,
        SessionMode::Build,
    )
    .await;
    state.refresh_primary_result();

    assert_eq!(state.final_text(), "integrated result");
    assert_eq!(
        state.output().expect("follow-up output").text(),
        "integrated result"
    );
    assert_eq!(state.total_turns(), 2);
}

#[tokio::test]
async fn unpinned_state_retains_latest_terminal_behavior() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = SessionConfig::with_id(temp.path(), "unpinned");
    let plan_store = PlanStore::for_cwd(temp.path());
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut state = RunState::new();

    for output in [agent_output("first", 1, 10), agent_output("second", 2, 20)] {
        apply_event(
            &mut state,
            &SessionEvent::Run(RunEvent::Complete(Box::new(output))),
            &session,
            &plan_store,
            &memory,
            SessionMode::Build,
        )
        .await;
    }

    assert_eq!(state.final_text(), "second");
    assert_eq!(state.output().expect("latest output").text(), "second");
    assert_eq!(state.total_turns(), 3);
    assert!(state.is_complete());
}
