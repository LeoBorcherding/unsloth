//! Native subagent lifecycle tests.

use std::{
    collections::HashMap,
    num::NonZeroU64,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_agent::{Agent, RunReference, RunReferenceKind, RunSkill};
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_tools::{
    Extensions, FileChangeFile, FileChangeProfile, FileChangeStatus, Tool, ToolContext,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolResult, ToolRuntimeState,
};
use mimir_types::{Role, SessionMode, StopReason, StreamEvent, Usage};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot};

use super::*;

#[path = "configuration_guard_tests.rs"]
mod configuration_guard;

#[path = "completion_delivery_tests.rs"]
mod completion_delivery;
#[path = "continuation_tests.rs"]
mod continuation;
#[path = "goal_retirement_tests.rs"]
mod goal_retirement;
#[path = "progress_tests.rs"]
mod progress;
#[path = "recovery_tests.rs"]
mod recovery;
#[path = "steering_tests.rs"]
mod steering;

use crate::{
    agent::{MimirAgentBuilder, ParentAgentBuild},
    llm::connection::{Connection, connection_for_saved_model},
    session::SessionConfig,
};
use mimir_provider::registry::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderCredential, ProviderSpec,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(2);
const NO_EVENT_TIMEOUT: Duration = Duration::from_millis(50);
const TEST_CONTEXT_WINDOW: u64 = 128_000;

fn guideline_prompt_context(content: &str) -> mimir_tools::prompt_context::PromptContextRegistry {
    let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
    registry
        .add_section(
            mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "guidelines".to_string(),
                content: content.to_string(),
                stability: mimir_tools::prompt_context::PromptStability::Stable,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .unwrap();
    registry
}

fn skill_prompt_context(
    name: &str,
    description: &str,
    path: &std::path::Path,
    body: &str,
) -> mimir_tools::prompt_context::PromptContextRegistry {
    let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
    let body = body.to_string();
    registry
        .add_skill(
            mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
            mimir_tools::prompt_context::SkillDescriptor {
                local_name: name.to_string(),
                description: description.to_string(),
                source_path: Some(path.display().to_string()),
                bundled: false,
                listing: mimir_tools::prompt_context::SkillListing::Listed,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
            Arc::new(move |_, _| Box::pin(std::future::ready(Ok(body.clone())))),
        )
        .unwrap();
    registry
}

#[test]
fn context_percent_uses_the_complete_request_frame() {
    assert!((context_percent(214_000, 272_000) - 78.67).abs() < f64::EPSILON);
    assert!((context_percent(300_000, 272_000) - 100.0).abs() < f64::EPSILON);
    assert!(context_percent(1, 0).abs() < f64::EPSILON);
}

#[tokio::test]
async fn new_workers_inherit_updated_effort_without_changing_overrides() {
    let runs = SubagentRuns::new("reasoning", 1, |_| {});
    let (sent, mut received) = mpsc::unbounded_channel();
    runs.set_builder(move |request| {
        sent.send(request.launch.reasoning_level).unwrap();
        async { Err("stop after observing launch settings".to_string()) }
    });
    for (effort, explicit, expected) in [
        (crate::session::ThinkingEffort::Low, None, "low"),
        (crate::session::ThinkingEffort::High, None, "high"),
        (
            crate::session::ThinkingEffort::Low,
            Some("medium"),
            "medium",
        ),
    ] {
        runs.set_inherited_reasoning(effort);
        let mut request = launch("observe reasoning", false, 60);
        request.reasoning_level = explicit.map(str::to_string);
        let id = runs.launch(request).unwrap().id;
        let _ = wait_outcome(&runs, &id).await;
        assert_eq!(received.recv().await.unwrap().as_deref(), Some(expected));
    }
}

#[tokio::test(start_paused = true)]
async fn timing_policy_distinguishes_unbounded_parent_and_definition_deadlines() {
    assert!(
        resolve_execution_window(None, None)
            .expect("unbounded timing should resolve")
            .is_none()
    );

    let parent_deadline = tokio::time::Instant::now() + Duration::from_secs(100);
    let parent = resolve_execution_window(
        None,
        Some(mimir_tools::InvocationDeadline::new(parent_deadline)),
    )
    .expect("parent deadline should resolve")
    .expect("parent should bound child");
    assert_eq!(parent.deadline(), parent_deadline);
    assert_eq!(
        parent.source(),
        mimir_agent::ExecutionBudgetSource::SubagentAllocation
    );

    let definition = resolve_execution_window(NonZeroU64::new(300), None)
        .expect("definition timeout should resolve")
        .expect("definition should bound child");
    assert_eq!(definition.total(), Duration::from_mins(5));

    let shorter_parent = tokio::time::Instant::now() + Duration::from_secs(40);
    let capped = resolve_execution_window(
        NonZeroU64::new(300),
        Some(mimir_tools::InvocationDeadline::new(shorter_parent)),
    )
    .expect("combined timing should resolve")
    .expect("combined timing should be bounded");
    assert_eq!(capped.deadline(), shorter_parent);
}

#[tokio::test(start_paused = true)]
async fn exhausted_parent_deadline_rejects_child_timing() {
    let deadline = mimir_tools::InvocationDeadline::new(tokio::time::Instant::now());
    assert!(resolve_execution_window(None, Some(deadline)).is_err());
}

#[tokio::test(start_paused = true)]
async fn unbounded_supervision_deadline_is_anchored_to_admission() {
    let admitted_at = tokio::time::Instant::now();
    tokio::time::advance(Duration::from_mins(10)).await;

    let (deadline, watchdog) = supervision_deadline(None, admitted_at);

    assert!(watchdog);
    assert_eq!(deadline, admitted_at + UNBOUNDED_WATCHDOG_TIMEOUT);
    assert_eq!(
        deadline.duration_since(tokio::time::Instant::now()),
        Duration::from_mins(20)
    );
}

#[tokio::test(start_paused = true)]
async fn unbounded_watchdog_starts_after_admission_and_fails_stuck_builds() {
    let (runs, mut starts) = controlled_runs(1);
    let mut unbounded = launch("unbounded watchdog", false, 60);
    unbounded.attempt.execution_window = None;
    unbounded.definition_timeout = None;
    let run_id = runs.launch(unbounded).expect("unbounded launch").id;
    let (_, _, release) = next_build_start(&mut starts).await;

    tokio::time::advance(UNBOUNDED_WATCHDOG_TIMEOUT).await;
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Failed);
    assert!(outcome.error.as_deref().is_some_and(|error| {
        error.contains("stalled after 30 minutes without activity while building")
    }));
    assert!(
        release.send(()).is_err(),
        "watchdog must drop the stuck builder"
    );
}

#[tokio::test(start_paused = true)]
async fn accepted_steering_refreshes_the_watchdog_while_building() {
    let (runs, mut starts) = controlled_runs(1);
    let mut unbounded = launch("steered setup", false, 60);
    unbounded.attempt.execution_window = None;
    unbounded.definition_timeout = None;
    let run_id = runs.launch(unbounded).expect("unbounded launch").id;
    let (_, _, release) = next_build_start(&mut starts).await;

    tokio::time::advance(
        UNBOUNDED_WATCHDOG_TIMEOUT
            .checked_sub(Duration::from_mins(10))
            .unwrap(),
    )
    .await;
    runs.steer(&run_id, 1, "Keep building", ControlSource::Parent)
        .expect("running child should accept guidance");
    wait_for_snapshot(&runs, &run_id, |snapshot| {
        snapshot.activity == "guidance queued"
    })
    .await;

    tokio::time::advance(Duration::from_mins(20)).await;
    assert_eq!(
        runs.snapshot(&run_id).map(|snapshot| snapshot.status),
        Some(SubagentRunStatus::Running)
    );
    release.send(()).expect("release steered builder");
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.error.as_deref(), Some("controlled builder failure"));
}

#[tokio::test(start_paused = true)]
async fn unbounded_queue_wait_does_not_consume_the_watchdog() {
    let (runs, mut starts) = controlled_runs(1);
    let first_id = runs
        .launch(launch("occupy slot", false, 3_600))
        .expect("bounded occupant")
        .id;
    let (_, _, first_release) = next_build_start(&mut starts).await;

    let mut unbounded = launch("wait without watchdog", false, 60);
    unbounded.attempt.execution_window = None;
    unbounded.definition_timeout = None;
    let unbounded_id = runs.launch(unbounded).expect("unbounded queued launch").id;
    tokio::time::advance(UNBOUNDED_WATCHDOG_TIMEOUT + Duration::from_secs(1)).await;
    assert_eq!(
        runs.snapshot(&unbounded_id)
            .expect("queued snapshot")
            .status,
        SubagentRunStatus::Queued
    );

    first_release.send(()).expect("release bounded occupant");
    let _ = wait_outcome(&runs, &first_id).await;
    let (description, _, unbounded_release) = next_build_start(&mut starts).await;
    assert_eq!(description, "wait without watchdog");
    assert_eq!(
        runs.snapshot(&unbounded_id)
            .expect("admitted snapshot")
            .status,
        SubagentRunStatus::Running
    );
    unbounded_release
        .send(())
        .expect("release unbounded builder");
    let _ = wait_outcome(&runs, &unbounded_id).await;
}

#[tokio::test(start_paused = true)]
async fn active_execution_snapshot_keeps_remaining_time_live() {
    let (runs, mut starts) = controlled_runs(1);
    let run_id = runs
        .launch(launch("observe countdown", false, 60))
        .expect("launch should succeed")
        .id;
    let (_description, _background, release) = next_build_start(&mut starts).await;

    runs.observe_event(
        &run_id,
        &SessionEvent::Run(mimir_agent::RunEvent::ExecutionStarted(
            mimir_agent::ExecutionSnapshot {
                elapsed_ms: 1_000,
                remaining_ms: Some(59_000),
                hard_deadline_reached: false,
                model_calls: 0,
                tool_calls: 0,

                budget_source: mimir_types::ExecutionBudgetSource::SubagentAllocation,
                finalization_reserve_active: false,
            },
        )),
    );
    let first = runs.snapshot(&run_id).expect("active snapshot").remaining;
    tokio::time::advance(Duration::from_secs(2)).await;
    let second = runs.snapshot(&run_id).expect("active snapshot").remaining;

    assert!(
        second < first,
        "active remaining time must keep counting down"
    );
    release.send(()).expect("builder should remain live");
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
}

#[test]
fn fresh_replacement_routes_launch_overrides_to_the_resolver() {
    let runs = SubagentRuns::new("replacement-overrides", 1, |_| {});
    let observed = Arc::new(Mutex::new(None));
    let resolver_observed = Arc::clone(&observed);
    runs.set_resolver(move |request| {
        *resolver_observed.lock().expect("override observation lock") =
            Some((request.attempt.operation, request.launch_overrides));
        Err("stop after observing replacement".to_string())
    });
    let mut attempt = continuation_request(launch("replacement override", false, 10));
    attempt.operation = DelegationOperation::Replace {
        worker: "agent-old".to_string(),
    };

    let error = runs
        .launch_request(SubagentRequest {
            agent: "general-purpose".to_string(),
            launch_overrides: SubagentLaunchOverrides {
                model: Some("chatgpt/gpt-5.6-terra".to_string()),
                reasoning_level: Some(crate::session::ThinkingEffort::High),
            },
            attempt,
            plan_mode: false,
        })
        .expect_err("test resolver should stop the launch");

    assert_eq!(error, "stop after observing replacement");
    let observed = observed
        .lock()
        .expect("override observation lock")
        .clone()
        .expect("replacement request should reach resolver");
    assert!(matches!(observed.0, DelegationOperation::Replace { .. }));
    assert_eq!(observed.1.model.as_deref(), Some("chatgpt/gpt-5.6-terra"));
    assert_eq!(
        observed.1.reasoning_level,
        Some(crate::session::ThinkingEffort::High)
    );
}

#[tokio::test]
async fn plan_continuation_checks_current_mode_without_consuming_completion() {
    for cold in [false, true] {
        let runs = SubagentRuns::new("plan-continuation", 1, |_| {});
        runs.set_builder(|_| async { Err("intentional build failure".to_string()) });
        let id = runs
            .launch(launch("initial code work", true, 10))
            .unwrap()
            .id;
        wait_outcome(&runs, &id).await;
        if cold {
            runs.inner
                .state
                .lock()
                .unwrap()
                .records
                .get_mut(&id)
                .unwrap()
                .retained = None;
            runs.set_resolver(|request| {
                assert!(
                    request.plan_mode,
                    "cold resolution must use the current parent mode"
                );
                Err("not Plan-eligible".into())
            });
        }
        assert!(runs.completion_is_pending(&id));
        let mut attempt = continuation_request(launch("continue in Plan", true, 10));
        attempt.parent_context.parent_mode = SessionMode::Plan;
        let error = runs.continue_handle(&id, attempt).unwrap_err();
        assert!(error.contains("not Plan-eligible"), "{error}");
        assert!(runs.completion_is_pending(&id));
        assert_eq!(runs.session_worker_presentations()[0].attempt, Some(1));
    }
}
#[tokio::test]
async fn read_only_continuation_tracks_parent_build_plan_and_build_without_rebuilding() {
    let runs = SubagentRuns::new("read-only-continuation", 1, |_| {});
    let provider = RepeatingTextProvider::new("evidence found", StopReason::EndTurn);
    let observed_provider = provider.clone();
    let builds = Arc::new(AtomicUsize::new(0));
    let observed_builds = builds.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        let builds = builds.clone();
        async move {
            builds.fetch_add(1, Ordering::SeqCst);
            Agent::builder()
                .provider(provider)
                .model("test-model")
                .role_prompt(crate::subagents::definition::EXPLORE_PROMPT)
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let mut child = launch("inspect read-only flow", false, 10);
    child.plan_eligible = true;
    let id = runs.launch(child).unwrap().id;
    assert_eq!(
        wait_outcome(&runs, &id).await.snapshot.status,
        SubagentRunStatus::Completed
    );

    for mode in [SessionMode::Plan, SessionMode::Build] {
        let mut attempt = continuation_request(launch("continue inspection", false, 10));
        attempt.parent_context.parent_mode = mode;
        runs.continue_handle(&id, attempt).unwrap();
        assert_eq!(
            wait_outcome(&runs, &id).await.snapshot.status,
            SubagentRunStatus::Completed
        );
    }

    assert_eq!(observed_builds.load(Ordering::SeqCst), 1);
    let requests = observed_provider.requests();
    assert_eq!(requests.len(), 3, "one provider request per attempt");
    for (request, expected) in requests.iter().zip(["BUILD", "PLAN", "BUILD"]) {
        let mode = request
            .messages
            .iter()
            .filter_map(|message| mimir_test_support::runtime_context_update(&message.model_text()))
            .filter_map(|update| update.sections.get("mode").cloned().flatten())
            .next_back()
            .expect("each mode switch delivers its effective mode");
        assert!(mode.contains(&format!("You are operating in [{expected}] mode")));
        assert!(
            request
                .instructions
                .stable
                .as_deref()
                .unwrap()
                .contains(crate::subagents::definition::EXPLORE_PROMPT)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn cold_continuation_keeps_pinned_definition_timing() {
    let runs = SubagentRuns::new("timeout-continuation", 1, |_| {});
    runs.set_builder(|_| async { Err("intentional build failure".to_string()) });
    runs.set_resolver(|request| {
        assert_eq!(request.launch_overrides, SubagentLaunchOverrides::default());
        let mut resolved = launch(&request.attempt.description, false, 120);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    let mut initial = launch("short parent attempt", false, 300);
    initial.attempt.execution_window = resolve_execution_window(
        initial.definition_timeout,
        Some(mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + Duration::from_secs(40),
        )),
    )
    .expect("short parent grant");
    let run_id = runs.launch(initial).expect("initial launch").id;
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.timeout,
        Some(Duration::from_secs(40))
    );

    let continuation = launch("full continuation", false, 300);
    runs.continue_handle(&run_id, continuation_request(continuation))
        .expect("continuation should resolve through the current catalog");
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.timeout,
        Some(Duration::from_mins(5))
    );
}

#[tokio::test(start_paused = true)]
async fn queued_child_expiry_is_terminal_and_admission_continues() {
    let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        let _ = completion_tx.send(completion);
    });
    let first_id = runs
        .launch(launch("occupy slot", false, 60))
        .expect("first launch")
        .id;
    let (_description, _background, first_release) = next_build_start(&mut starts).await;

    let expired_id = runs
        .launch(launch("expire in queue", true, 5))
        .expect("expired launch")
        .id;
    let viable_id = runs
        .launch(launch("admit after expiry", false, 60))
        .expect("viable launch")
        .id;

    tokio::time::advance(Duration::from_secs(6)).await;
    first_release.send(()).expect("active builder remains live");
    assert_eq!(
        wait_outcome(&runs, &first_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );

    let expired = runs.wait(&expired_id).await.expect("expired outcome");
    assert_eq!(expired.snapshot.status, SubagentRunStatus::Deadline);
    assert_eq!(expired.snapshot.activity, "deadline expired while queued");
    assert!(
        expired
            .error
            .as_deref()
            .is_some_and(|error| error.contains("expired while queued"))
    );
    let completion = completion_rx
        .recv()
        .await
        .expect("background expiry should notify");
    assert_eq!(completion.run_id, expired_id);
    assert!(completion_rx.try_recv().is_err(), "expiry must notify once");

    let retained = runs
        .live_snapshots(SubagentRunScope::All, Duration::from_mins(1))
        .into_iter()
        .find(|snapshot| snapshot.id == expired_id)
        .expect("queued expiry should remain visible during terminal retention");
    let frozen_elapsed = retained.elapsed;
    tokio::time::advance(Duration::from_secs(3)).await;
    let retained_after_advance = runs
        .live_snapshots(SubagentRunScope::All, Duration::from_mins(1))
        .into_iter()
        .find(|snapshot| snapshot.id == expired_id)
        .expect("queued expiry should remain visible after time advances");
    assert_eq!(retained_after_advance.elapsed, frozen_elapsed);

    let (description, _, viable_release) = next_build_start(&mut starts).await;
    assert_eq!(description, "admit after expiry");
    viable_release
        .send(())
        .expect("viable builder should remain live");
    assert_eq!(
        wait_outcome(&runs, &viable_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
}
#[tokio::test(start_paused = true)]
async fn child_expiring_during_builder_never_starts_and_notifies_once() {
    let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        let _ = completion_tx.send(completion);
    });
    let run_id = runs
        .launch(launch("expire while building", true, 5))
        .expect("launch should succeed")
        .id;
    let (_description, _background, release) = next_build_start(&mut starts).await;

    tokio::time::advance(Duration::from_secs(5)).await;
    tokio::task::yield_now().await;

    let outcome = runs.wait(&run_id).await.expect("expired outcome");
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Deadline);
    assert_eq!(outcome.snapshot.activity, "deadline expired while building");
    assert_eq!(outcome.snapshot.turns, 0);
    assert!(
        outcome
            .error
            .as_deref()
            .is_some_and(|error| error.contains("expired while building"))
    );
    assert!(release.send(()).is_err(), "expired builder must be dropped");
    let completion = completion_rx.recv().await.expect("expiry should notify");
    assert_eq!(completion.run_id, run_id);
    assert!(completion_rx.try_recv().is_err(), "expiry must notify once");
}

#[tokio::test(start_paused = true)]
async fn running_child_deadline_is_terminal_even_while_provider_is_pending() {
    let runs = SubagentRuns::new("running-deadline-session", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let run_id = runs
        .launch(launch("pending provider deadline", false, 1))
        .expect("run should launch")
        .id;

    while observed_provider.call_count() == 0 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;

    let outcome = runs.wait(&run_id).await.expect("deadline outcome");
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Deadline);
    assert_eq!(outcome.snapshot.activity, "deadline");
    assert!(
        outcome
            .error
            .as_deref()
            .is_some_and(|error| error.contains("execution window reached its deadline"))
    );
}

fn model_activity_runs() -> SubagentRuns {
    let runs = SubagentRuns::new("model-activity-session", 1, |_| {});
    let mut snapshot = running_snapshot("model-activity", true);
    snapshot.activity = "guidance queued".to_string();
    runs.insert_snapshot_for_test(snapshot);
    runs
}

fn model_request_started() -> SessionEvent {
    SessionEvent::Turn(mimir_agent::TurnEvent::ModelRequestStarted {
        model: "test-model".to_string(),
        reasoning_effort: None,
        turn: 2,
        message_count: 4,
        token_estimate: 100,
        system_prompt_tokens: 20,
        tool_definitions_tokens: 10,
        conversation_history_tokens: 60,
        tool_results_tokens: 10,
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
    })
}

fn model_retry_scheduled() -> SessionEvent {
    SessionEvent::Run(mimir_agent::RunEvent::ModelRetryScheduled(
        mimir_agent::events::ModelRetryScheduled {
            attempt: 2,
            max_attempts: 3,
            delay: Duration::from_secs(4),
            retry_after: None,
            reason: "provider idle".to_string(),
        },
    ))
}

fn model_response_started() -> SessionEvent {
    SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted {
        turn: 2,
        model: "test-model".to_string(),
    })
}

fn observe_activity(runs: &SubagentRuns, event: &SessionEvent) -> String {
    runs.observe_event("model-activity", event);
    runs.snapshot("model-activity")
        .expect("running snapshot")
        .activity
}

#[test]
fn model_request_replaces_stale_subagent_activity() {
    assert_eq!(
        observe_activity(&model_activity_runs(), &model_request_started()),
        "waiting for model"
    );
}

#[test]
fn child_context_snapshot_uses_its_own_reconciled_prompt_usage() {
    let runs = model_activity_runs();
    runs.observe_event(
        "model-activity",
        &SessionEvent::Context(mimir_agent::ContextEvent::Snapshot(
            mimir_agent::events::ContextSnapshot {
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 64_000,
                    confirmed_prompt_tokens: 60_000,
                    estimated_tail_tokens: 4_000,
                    provider_confirmed: true,
                },
                context_window: 128_000,
                ..Default::default()
            },
        )),
    );

    assert_eq!(
        runs.snapshot("model-activity")
            .expect("child snapshot")
            .context_percent
            .to_bits(),
        50.0_f64.to_bits()
    );
}

#[test]
fn model_retry_replaces_request_activity() {
    let runs = model_activity_runs();
    observe_activity(&runs, &model_request_started());
    assert_eq!(
        observe_activity(&runs, &model_retry_scheduled()),
        "model retry 2/3"
    );
}

#[test]
fn model_response_replaces_retry_activity() {
    let runs = model_activity_runs();
    observe_activity(&runs, &model_retry_scheduled());
    assert_eq!(
        observe_activity(&runs, &model_response_started()),
        "model responding"
    );
}

#[test]
fn model_lifecycle_activity_projection_preserves_exact_order() {
    let runs = model_activity_runs();
    let activities = [
        observe_activity(&runs, &model_request_started()),
        observe_activity(&runs, &model_retry_scheduled()),
        observe_activity(&runs, &model_response_started()),
    ];
    assert_eq!(
        activities,
        ["waiting for model", "model retry 2/3", "model responding"]
    );
}

type BuildStart = (String, bool, oneshot::Sender<()>);

#[derive(Clone)]
struct RepeatingTextProvider {
    text: Arc<str>,
    stop_reason: StopReason,
    calls: Arc<AtomicUsize>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl RepeatingTextProvider {
    fn new(text: impl Into<Arc<str>>, stop_reason: StopReason) -> Self {
        Self {
            text: text.into(),
            stop_reason,
            calls: Arc::new(AtomicUsize::new(0)),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("provider request lock poisoned")
            .clone()
    }
}

#[async_trait]
impl Provider for RepeatingTextProvider {
    fn name(&self) -> &'static str {
        "subagent-test"
    }

    fn context_window(&self, _model: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        self.requests
            .lock()
            .expect("provider request lock poisoned")
            .push(request);
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(text_stream(&self.text, self.stop_reason.clone()))
    }
}
#[derive(Clone)]
struct SequencedTextProvider {
    responses: Arc<Vec<Arc<str>>>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Provider for SequencedTextProvider {
    fn name(&self) -> &'static str {
        "sequenced-subagent-test"
    }

    fn context_window(&self, _model: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        let index = self.calls.fetch_add(1, Ordering::SeqCst);
        let response = self.responses.get(index).cloned().unwrap_or_default();
        Ok(text_stream(&response, StopReason::EndTurn))
    }
}

#[derive(Clone, Default)]
struct SteeringProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Provider for SteeringProvider {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "the provider trait fixes this lifetime in its signature"
    )]
    fn name(&self) -> &str {
        "subagent-steering-test"
    }

    fn context_window(&self, _model: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        self.requests
            .lock()
            .expect("steering request lock poisoned")
            .push(request);
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            Ok(tool_call_stream("BoundaryTool"))
        } else {
            Ok(text_stream("steered result", StopReason::EndTurn))
        }
    }
}

#[derive(Clone, Default)]
struct BoundaryTool {
    release: Arc<Notify>,
}

#[async_trait]
impl Tool for BoundaryTool {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "the tool trait fixes this lifetime in its signature"
    )]
    fn name(&self) -> &str {
        "BoundaryTool"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
        self.release.notified().await;
        ToolResult::success("boundary tool completed")
    }
}

#[derive(Clone)]
struct ReleasingCaptureProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
    release: Arc<Semaphore>,
}

impl Default for ReleasingCaptureProvider {
    fn default() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            calls: Arc::new(AtomicUsize::new(0)),
            release: Arc::new(Semaphore::new(0)),
        }
    }
}

impl ReleasingCaptureProvider {
    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("provider request lock poisoned")
            .clone()
    }

    fn release(&self, permits: usize) {
        self.release.add_permits(permits);
    }
}

#[async_trait]
impl Provider for ReleasingCaptureProvider {
    fn name(&self) -> &'static str {
        "subagent-builder-capture"
    }

    fn context_window(&self, _model: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        self.requests
            .lock()
            .expect("provider request lock poisoned")
            .push(request);
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.release
            .acquire()
            .await
            .expect("test release semaphore should remain open")
            .forget();
        Ok(text_stream("captured child result", StopReason::EndTurn))
    }
}

fn production_ownership_fixture(
    id: &str,
    max_concurrent: usize,
    provider: Arc<dyn Provider>,
) -> (
    tempfile::TempDir,
    SessionConfig,
    Connection,
    SubagentRuns,
    MimirAgentBuilder,
) {
    let temp = tempfile::tempdir().expect("temporary ownership-probe root");
    let mut session = SessionConfig::with_id(temp.path(), id);
    session.dir = temp.path().join("sessions");
    session.subagents.max_concurrent = max_concurrent;
    let connection = test_connection();
    let runs = SubagentRuns::new(session.id.clone(), max_concurrent, |_| {});
    let mcp = crate::mcp::McpRuntime::empty();
    let session_tools =
        crate::agent::tools::session_tool_catalog(&session, runs.clone(), mcp.clone());
    let (builder, warning) = MimirAgentBuilder::for_session(
        session.clone(),
        mcp,
        session_tools.catalog.clone(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
        &crate::config::ConfigStore::from_agent_dir(temp.path()),
        &HashMap::new(),
    );
    assert!(warning.is_none(), "unexpected summary warning: {warning:?}");
    let builder = builder.with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        provider,
    );
    crate::subagents::runtime::configure(&runs, &connection, &builder, &HashMap::new(), false);
    (temp, session, connection, runs, builder)
}
#[tokio::test]
async fn read_only_profiles_keep_permissions_and_only_use_plan_for_a_plan_parent() {
    let (_temp, _session, _connection, runs, _builder) = production_ownership_fixture(
        "read-only-profile-modes",
        1,
        Arc::new(RepeatingTextProvider::new("findings", StopReason::EndTurn)),
    );
    let catalog = runs.inner.catalog.read().unwrap().clone();
    for mode in [SessionMode::Build, SessionMode::Plan] {
        for role in [
            mimir_types::SubagentRole::Explore,
            mimir_types::SubagentRole::Plan,
            mimir_types::SubagentRole::Review,
        ] {
            let mut attempt = continuation_request(launch("inspect profile", false, 10));
            attempt.operation = DelegationOperation::Launch;
            attempt.parent_context.parent_mode = mode;
            let resolved = catalog
                .resolve(SubagentRequest {
                    agent: role.as_str().to_string(),
                    launch_overrides: SubagentLaunchOverrides::default(),
                    attempt,
                    plan_mode: mode == SessionMode::Plan,
                })
                .unwrap();
            assert_eq!(resolved.mode, mode);
            assert!(resolved.plan_eligible);
            assert_eq!(resolved.role, Some(role));
            assert_eq!(
                resolved.role_prompt,
                crate::subagents::definition::builtins()
                    .into_iter()
                    .find(|(_, descriptor)| descriptor.role == Some(role))
                    .unwrap()
                    .1
                    .instructions
            );
            for forbidden in [
                mimir_tools::tool_names::WRITE_FILE,
                mimir_tools::tool_names::EDIT_FILE,
            ] {
                assert!(
                    !resolved
                        .effective_tools
                        .iter()
                        .any(|name| name == forbidden)
                );
            }
            assert_eq!(
                resolved
                    .effective_tools
                    .iter()
                    .any(|name| name == mimir_tools::tool_names::SHELL),
                role == mimir_types::SubagentRole::Review,
                "only Review retains its read-only Git inspection shell"
            );
        }
    }
}

async fn wait_for_agent_owner_count(agent: &std::sync::Weak<Agent>, expected_maximum: usize) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while agent.strong_count() > expected_maximum {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("completed child task should release its temporary Agent owner");
}

fn rendered_app_text(app: &crate::app::App, width: u16, height: u16) -> String {
    crate::ui::subagents::rendered_text_for_test(app, width, height)
}

fn controlled_runs(max_concurrent: usize) -> (SubagentRuns, mpsc::UnboundedReceiver<BuildStart>) {
    controlled_runs_with_sink(max_concurrent, |_| {})
}

fn controlled_runs_with_sink(
    max_concurrent: usize,
    completion_sink: impl Fn(SubagentCompletion) + Send + Sync + 'static,
) -> (SubagentRuns, mpsc::UnboundedReceiver<BuildStart>) {
    let runs = SubagentRuns::new("session-a", max_concurrent, completion_sink);
    let (started_tx, started_rx) = mpsc::unbounded_channel();
    runs.set_builder(move |request| {
        let launch = request.launch;
        let started_tx = started_tx.clone();
        async move {
            let (release_tx, release_rx) = oneshot::channel();
            started_tx
                .send((
                    launch.attempt.description.clone(),
                    launch.attempt.run_in_background,
                    release_tx,
                ))
                .map_err(|_| "build-start receiver closed".to_string())?;
            let _ = release_rx.await;
            Err("controlled builder failure".to_string())
        }
    });
    (runs, started_rx)
}

fn test_connection() -> Connection {
    let provider_id = "subagent-lifecycle-test";
    let model_id = "test-model";
    let provider = ProviderSpec {
        id: provider_id.to_string(),
        name: "Subagent lifecycle test".to_string(),
        base_url: "http://127.0.0.1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model_id.to_string(),
        models: vec![ModelSpec::new(model_id)].into(),
    };
    let mut session = SessionConfig::with_id(".", "subagent-lifecycle-test");
    session
        .custom_providers
        .insert(provider_id.to_string(), provider);
    connection_for_saved_model(
        provider_id,
        model_id,
        &session,
        &HashMap::<String, ProviderCredential>::new(),
    )
    .expect("test connection should resolve")
}

pub(super) fn launch(description: &str, background: bool, timeout_seconds: u32) -> SubagentLaunch {
    SubagentLaunch {
        agent: "general-purpose".to_string(),
        role: None,
        _profile: None,
        attempt: SubagentAttemptInput {
            brief: mimir_types::SubagentBrief {
                objective: format!("Complete {description}"),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            parent_context: mimir_agent::DelegationContextSnapshot {
                current_request: format!("Complete {description}"),
                references: Vec::new(),
                skills: Vec::new(),
                task_intent: TaskIntent::Task,
                plan_markdown: None,
                plan_artifact: None,
                issue_updates: Vec::new(),
                parent_mode: SessionMode::Build,
            },
            description: description.to_string(),

            operation: DelegationOperation::Launch,
            relations: DelegationRelations::default(),
            handoff: None,
            execution_window: resolve_execution_window(
                NonZeroU64::new(u64::from(timeout_seconds)),
                None,
            )
            .expect("test execution window should resolve"),
            run_in_background: background,
            parent_invocation_id: None,
        },

        role_context: None,
        working_dir: std::env::current_dir().expect("test working directory"),
        role_prompt: "Return the requested test result.".to_string(),
        mode: SessionMode::Build,
        plan_eligible: false,
        connection: test_connection(),
        effective_tools: Vec::new(),
        can_modify_workspace: false,
        mcp_servers: mimir_agent::profiles::AgentMcpScope::None,
        preloaded_skills: Vec::new(),
        reasoning_level: None,
        definition_timeout: NonZeroU64::new(u64::from(timeout_seconds)),
    }
}

fn continuation_request(launch: SubagentLaunch) -> SubagentAttemptRequest {
    let attempt = launch.attempt;
    SubagentAttemptRequest {
        brief: attempt.brief,
        parent_context: attempt.parent_context,
        description: attempt.description,

        operation: DelegationOperation::Continue {
            worker: String::new(),
        },
        relations: attempt.relations,
        run_in_background: attempt.run_in_background,
        parent_invocation_deadline: None,
        parent_invocation_id: attempt.parent_invocation_id,
    }
}

fn running_snapshot(id: &str, background: bool) -> SubagentSnapshot {
    SubagentSnapshot {
        attempt: 1,
        id: id.to_string(),
        agent: "general-purpose".to_string(),
        model: None,
        description: "Lifecycle probe".to_string(),

        continued: false,
        status: SubagentRunStatus::Running,
        background,
        parent_invocation_id: None,
        turns: 1,
        timeout: Some(Duration::from_mins(1)),
        remaining: Some(Duration::from_mins(1)),
        phase: "implement".to_string(),
        tool_uses: 0,
        tokens: 0,
        context_percent: 0.0,
        compactions: 0,
        elapsed: Duration::ZERO,
        activity: "thinking".to_string(),
    }
}

#[test]
fn session_worker_presentations_include_foreground_and_terminal_runs() {
    let runs = SubagentRuns::new("presentation-test", 1, |_| {});
    runs.insert_snapshot_for_test(running_snapshot("background", true));
    runs.insert_snapshot_for_test(running_snapshot("foreground", false));
    let mut terminal = running_snapshot("terminal", true);
    terminal.status = SubagentRunStatus::Completed;
    runs.insert_snapshot_for_test(terminal);

    let active = runs.session_worker_presentations();

    assert_eq!(active.len(), 3);
    assert_eq!(active[0].agent_id, "foreground");
    assert_eq!(active[1].agent_id, "background");
    assert_eq!(active[2].agent_id, "terminal");
    assert_eq!(active[2].attempt, Some(1));
    assert_eq!(active[0].status, mimir_types::SubagentRunStatus::Running);
}

#[test]
fn session_workers_order_finished_by_completion_recency() {
    let runs = SubagentRuns::new("worker-recency", 1, |_| {});
    for id in ["older-launch", "newer-launch"] {
        let mut snapshot = running_snapshot(id, false);
        snapshot.status = SubagentRunStatus::Completed;
        runs.insert_snapshot_for_test(snapshot);
    }
    runs.inner
        .state
        .lock()
        .unwrap()
        .records
        .get_mut("newer-launch")
        .unwrap()
        .snapshot
        .finished_at = Some(Instant::now() - Duration::from_mins(1));
    let workers = runs.session_worker_presentations();
    assert_eq!(workers[0].agent_id, "older-launch");
    assert_eq!(workers[1].agent_id, "newer-launch");
}

fn build_test_agent(provider: impl Provider + 'static) -> Result<Arc<Agent>, String> {
    Agent::builder()
        .provider(provider)
        .model("test-model")
        .build()
        .map(Arc::new)
        .map_err(|error| error.to_string())
}

async fn next_build_start(receiver: &mut mpsc::UnboundedReceiver<BuildStart>) -> BuildStart {
    tokio::time::timeout(TEST_TIMEOUT, receiver.recv())
        .await
        .expect("timed out waiting for subagent build")
        .expect("subagent build channel closed")
}

async fn wait_outcome(runs: &SubagentRuns, run_id: &str) -> SubagentOutcome {
    tokio::time::timeout(TEST_TIMEOUT, runs.wait(run_id))
        .await
        .expect("timed out waiting for subagent outcome")
        .expect("subagent outcome should exist")
}

fn warm_handles(runs: &SubagentRuns) -> Vec<String> {
    let state = runs
        .inner
        .state
        .lock()
        .expect("subagent state lock poisoned");
    let mut handles = state
        .records
        .iter()
        .filter(|(_, record)| {
            record
                .retained
                .as_ref()
                .is_some_and(|retained| retained.agent.is_some())
        })
        .map(|(run_id, record)| (record.snapshot.ordinal, run_id.clone()))
        .collect::<Vec<_>>();
    handles.sort_unstable();
    handles.into_iter().map(|(_, handle)| handle).collect()
}

async fn wait_for_snapshot(
    runs: &SubagentRuns,
    run_id: &str,
    predicate: impl Fn(&SubagentSnapshot) -> bool,
) -> SubagentSnapshot {
    tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            if let Some(snapshot) = runs
                .snapshots()
                .into_iter()
                .find(|snapshot| snapshot.id == run_id && predicate(snapshot))
            {
                return snapshot;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("timed out waiting for subagent snapshot")
}

fn text_stream(text: &str, stop_reason: StopReason) -> CompletionStream {
    let (tx, rx) = mpsc::channel(8);
    let events = [
        StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "test-model".to_string(),
        },
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::TextDelta {
            index: 0,
            text: text.to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::MessageDelta {
            stop_reason: Some(stop_reason),
            usage: Some(Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            }),
        },
        StreamEvent::MessageStop,
    ];
    tokio::spawn(async move {
        for event in events {
            if tx.send(event).await.is_err() {
                break;
            }
        }
    });
    CompletionStream::new(rx)
}

#[test]
fn live_queries_do_not_materialize_completed_history() {
    let runs = SubagentRuns::new("bounded-query", 1, |_| {});
    for index in 0..512 {
        let mut completed = running_snapshot(&format!("completed-{index}"), index % 2 == 0);
        completed.status = SubagentRunStatus::Completed;
        completed.activity = "completed".to_string();
        runs.insert_snapshot_for_test(completed);
    }
    runs.age_terminal_snapshots_for_test(Duration::from_mins(1));
    let mut lingering = running_snapshot("lingering", true);
    lingering.status = SubagentRunStatus::Completed;
    lingering.activity = "completed".to_string();
    runs.insert_snapshot_for_test(lingering);
    let active = running_snapshot("active", false);
    runs.insert_snapshot_for_test(active);

    let tick_result = runs.live_snapshots(SubagentRunScope::All, Duration::ZERO);
    let widget_snapshots = runs.live_snapshots(SubagentRunScope::All, Duration::from_secs(2));

    assert_eq!(tick_result.len(), 1);
    assert_eq!(tick_result[0].id, "active");
    assert_eq!(widget_snapshots.len(), 2);
    assert_eq!(widget_snapshots[0].id, "lingering");
    assert_eq!(widget_snapshots[1].id, "active");
    assert_eq!(runs.snapshots().len(), 514);
    assert!(runs.snapshot("completed-0").is_some());
    assert!(
        runs.outcome("completed-0")
            .expect("historical run should exist")
            .is_some()
    );
}

#[tokio::test]
async fn foreground_agent_tool_calls_overlap_and_results_keep_call_order() {
    let temp = tempfile::tempdir().expect("temporary session root");
    let mut session = SessionConfig::with_id(temp.path(), "agent-tool-parallel");
    session.dir = temp.path().join("sessions");
    let connection = test_connection();
    let provider = ReleasingCaptureProvider::default();
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        Arc::new(provider.clone()),
    );
    let _parent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(mimir_memory::JsonlSessionStore::temporary()),
            subagents: None,
        })
        .expect("parent agent should claim its artifact root");
    let runs = SubagentRuns::new(session.id.clone(), 2, |_| {});
    crate::subagents::runtime::configure(&runs, &connection, &builder, &HashMap::new(), false);
    let tool = crate::subagents::tools::AgentTool::new(runs);
    let parent_context = launch("parallel tool parent", false, 2)
        .attempt
        .parent_context;
    let context = |tool_call_id: &str| {
        let extensions = Extensions::default();
        extensions.insert(parent_context.clone());
        ToolContext {
            working_dir: temp.path().to_path_buf(),
            session_id: session.id.clone(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            tool_call_id: Some(tool_call_id.to_string()),
            invocation_id: Some(format!("invocation-{tool_call_id}")),
            invocation_deadline: None,
            session_mode: SessionMode::Build,
            tool_runtime: ToolRuntimeState::new(),
            extensions,
        }
    };
    let input = |description: &str| {
        serde_json::json!({
            "operation": {"kind": "launch", "agent": "general-purpose"},
            "brief": {"objective": format!("Complete {description}")},
            "description": description,
            "run_in_background": false
        })
    };
    let first_context = context("call-first");
    let second_context = context("call-second");
    let first_input = input("First parallel lane");
    let second_input = input("Second parallel lane");

    let first_tool = tool.clone();
    let first = tokio::spawn(async move { first_tool.execute(first_input, &first_context).await });
    let second = tokio::spawn(async move { tool.execute(second_input, &second_context).await });
    tokio::time::timeout(TEST_TIMEOUT, async {
        while provider.call_count() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("both foreground AgentTool calls should overlap behind the provider barrier");

    provider.release(32);
    let (first, second) = tokio::time::timeout(TEST_TIMEOUT, async { tokio::join!(first, second) })
        .await
        .expect("both foreground AgentTool calls should finish after the barrier opens");
    let ordered = [
        first.expect("first tool task should join"),
        second.expect("second tool task should join"),
    ];
    assert!(
        ordered.iter().all(|result| !result.is_error),
        "foreground AgentTool results should succeed: {:?}",
        ordered.map(|result| result.content)
    );
    assert_eq!(
        ordered.map(|result| result
            .presentation
            .and_then(|presentation| presentation.summary)
            .expect("foreground result should preserve its call summary")),
        ["First parallel lane", "Second parallel lane"]
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the end-to-end scenario is clearer as one ordered orchestration test"
)]
async fn real_builder_runs_parallel_children_and_removes_terminal_widget_rows() {
    let temp = tempfile::tempdir().expect("temporary session root");
    let mut session = SessionConfig::with_id(temp.path(), "parent-session");
    session.dir = temp.path().join("sessions");
    let connection = test_connection();
    let provider = ReleasingCaptureProvider::default();
    let builder = MimirAgentBuilder::new(
        session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    )
    .with_test_provider(
        connection.provider_id(),
        connection.model(),
        connection.thinking_level_map().cloned(),
        Arc::new(provider.clone()),
    );
    let _parent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::new(mimir_memory::JsonlSessionStore::temporary()),
            subagents: None,
        })
        .expect("parent agent should claim its artifact root");
    let parent_root = session
        .tool_output_artifact_dir()
        .expect("parent artifact root");
    let runs = SubagentRuns::new(session.id.clone(), 2, |_| {});
    crate::subagents::runtime::configure(&runs, &connection, &builder, &HashMap::new(), false);
    let first_id = runs
        .launch(launch("first isolated child", true, 2))
        .expect("first child should launch")
        .id;
    let second_id = runs
        .launch(launch("second isolated child", true, 2))
        .expect("second child should launch")
        .id;
    tokio::time::timeout(TEST_TIMEOUT, async {
        while provider.call_count() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("both children should reach a real provider turn");

    let first_root = session
        .subagent_tool_output_artifact_dir(&first_id)
        .expect("first child root");
    let second_root = session
        .subagent_tool_output_artifact_dir(&second_id)
        .expect("second child root");
    let mut app = crate::app::App::new();
    app.replace_subagents_for_test(runs.clone());

    app.set_subagent_widget_mode_for_test(crate::config::AgentWidgetMode::Background);
    let active_snapshots = runs.live_snapshots(SubagentRunScope::Background, Duration::ZERO);
    assert_eq!(active_snapshots.len(), 2);
    assert!(
        active_snapshots
            .iter()
            .all(|snapshot| snapshot.status == SubagentRunStatus::Running)
    );

    let active_widget = rendered_app_text(&app, 120, 24);
    assert!(active_widget.contains("first isolated child"));
    assert!(active_widget.contains("● Agents"));

    provider.release(2);
    let (first, second) = tokio::join!(
        wait_outcome(&runs, &first_id),
        wait_outcome(&runs, &second_id)
    );
    assert_eq!(first.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(second.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(first.result.as_deref(), Some("captured child result"));
    assert_eq!(second.result.as_deref(), Some("captured child result"));
    assert_eq!(provider.requests().len(), 2);
    assert_ne!(first_root, second_root);
    assert_ne!(first_root, parent_root);
    assert_ne!(second_root, parent_root);
    assert_eq!(
        first_root
            .strip_prefix(&parent_root)
            .expect("first child stays under parent root"),
        std::path::Path::new("subagents").join(&first_id)
    );
    assert_eq!(
        second_root
            .strip_prefix(&parent_root)
            .expect("second child stays under parent root"),
        std::path::Path::new("subagents").join(&second_id)
    );
    assert_eq!(
        std::fs::read_to_string(first_root.join(".session-id")).expect("first marker should exist"),
        first_id
    );
    assert_eq!(
        std::fs::read_to_string(second_root.join(".session-id"))
            .expect("second marker should exist"),
        second_id
    );
    assert_eq!(
        std::fs::read_to_string(parent_root.join(".session-id"))
            .expect("parent marker should remain intact"),
        session.id
    );

    let mut invalid_session = session;
    invalid_session.id = "../invalid-parent".to_string();
    let failing_builder = MimirAgentBuilder::new(
        invalid_session.clone(),
        crate::mcp::McpRuntime::empty(),
        mimir_tools::prompt_context::PromptContextRegistry::new(),
    );
    let failing_runs = SubagentRuns::new("failed-widget", 1, |_| {});
    crate::subagents::runtime::configure(
        &failing_runs,
        &connection,
        &failing_builder,
        &HashMap::new(),
        false,
    );
    let failed_id = failing_runs
        .launch(launch("immediate builder failure", true, 2))
        .expect("failed child should still launch into lifecycle tracking")
        .id;
    let failed = wait_outcome(&failing_runs, &failed_id).await;
    assert_eq!(failed.snapshot.status, SubagentRunStatus::Failed);
    assert!(failed.error.is_some(), "builder failure should be readable");
    assert_eq!(
        provider.call_count(),
        2,
        "invalid artifact identity must fail before provider execution"
    );

    app.replace_subagents_for_test(failing_runs.clone());
    let widget = rendered_app_text(&app, 120, 24);
    assert!(!widget.contains("immediate builder failure"));
}

fn tool_call_input_stream(tool_name: &str, input: &serde_json::Value) -> CompletionStream {
    let (tx, rx) = mpsc::channel(8);
    let tool_name = tool_name.to_string();
    let input = input.to_string();
    tokio::spawn(async move {
        for event in [
            StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "test-model".to_string(),
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some("tool-call-1".to_string()),
                name: Some(tool_name),
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: input,
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Usage::default()
                }),
            },
            StreamEvent::MessageStop,
        ] {
            if tx.send(event).await.is_err() {
                break;
            }
        }
    });
    CompletionStream::new(rx)
}

fn tool_call_stream(tool_name: &str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(8);
    let events = [
        StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "test-model".to_string(),
        },
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "tool_use".to_string(),
            id: Some("tool-call-1".to_string()),
            name: Some(tool_name.to_string()),
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::InputJsonDelta {
            index: 0,
            partial_json: "{}".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::ToolUse),
            usage: Some(Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            }),
        },
        StreamEvent::MessageStop,
    ];
    tokio::spawn(async move {
        for event in events {
            if tx.send(event).await.is_err() {
                break;
            }
        }
    });
    CompletionStream::new(rx)
}

#[tokio::test]
async fn three_way_fan_in_waits_without_blocking_independent_work() {
    let (runs, mut starts) = controlled_runs(3);
    let mut dependencies = Vec::new();
    let mut dependency_releases = Vec::new();
    for description in ["dependency one", "dependency two", "dependency three"] {
        dependencies.push(
            runs.launch(launch(description, true, 30))
                .expect("dependency launch")
                .id,
        );
        let (started, _, release) = next_build_start(&mut starts).await;
        assert_eq!(started, description);
        dependency_releases.push(release);
    }

    let mut dependent = launch("dependent planner", false, 30);
    dependent
        .attempt
        .relations
        .depends_on
        .clone_from(&dependencies);
    let dependent_id = runs
        .launch(dependent)
        .expect("active dependencies are valid")
        .id;
    let independent_id = runs
        .launch(launch("independent work", false, 30))
        .expect("independent launch")
        .id;
    assert_eq!(
        runs.snapshot(&dependent_id)
            .expect("dependent snapshot")
            .status,
        SubagentRunStatus::Queued
    );

    runs.finish_completed(
        &dependencies[0],
        "dependency one result".to_string(),
        true,
        "session-a",
    );
    let (started, _, independent_release) = next_build_start(&mut starts).await;
    assert_eq!(started, "independent work");
    runs.finish_completed(
        &independent_id,
        "independent result".to_string(),
        false,
        "session-a",
    );
    assert_eq!(
        runs.snapshot(&dependent_id)
            .expect("dependent snapshot")
            .status,
        SubagentRunStatus::Queued
    );

    for (index, dependency) in dependencies.iter().enumerate().skip(1) {
        runs.finish_completed(
            dependency,
            format!("dependency {} result", index + 1),
            true,
            "session-a",
        );
    }
    let (started, _, dependent_release) = next_build_start(&mut starts).await;
    assert_eq!(started, "dependent planner");
    assert_eq!(
        runs.snapshot(&dependent_id)
            .expect("dependent snapshot")
            .status,
        SubagentRunStatus::Running
    );
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, starts.recv())
            .await
            .is_err(),
        "dependent must start exactly once"
    );
    let assignment = runs.assignment(&dependent_id).expect("assignment lineage");
    assert_eq!(
        assignment.attempts[0]
            .depends_on
            .iter()
            .map(|reference| reference.worker_id.as_str())
            .collect::<Vec<_>>(),
        dependencies.iter().map(String::as_str).collect::<Vec<_>>()
    );

    runs.finish_completed(
        &dependent_id,
        "planner result".to_string(),
        false,
        "session-a",
    );
    drop(dependency_releases);
    drop(independent_release);
    drop(dependent_release);
}

#[tokio::test]
async fn every_unsuccessful_dependency_state_blocks_without_starting_the_child() {
    for status in [
        SubagentRunStatus::Failed,
        SubagentRunStatus::Deadline,
        SubagentRunStatus::Stopped,
        SubagentRunStatus::Interrupted,
    ] {
        let (runs, mut starts) = controlled_runs(1);
        let dependency = runs
            .launch(launch("fallible dependency", true, 30))
            .expect("dependency launch")
            .id;
        let (_, _, dependency_release) = next_build_start(&mut starts).await;
        let mut dependent = launch("must not start", false, 30);
        dependent.attempt.relations.depends_on = vec![dependency.clone()];
        let dependent_id = runs
            .launch(dependent)
            .expect("active dependency is valid")
            .id;

        runs.finish(&dependency, false, "session-a", |record, attempt| {
            attempt.status = status;
            record.snapshot.activity = status.as_str().to_string();
            attempt.error = Some(format!("dependency {}", status.as_str()));
        });
        let outcome = wait_outcome(&runs, &dependent_id).await;
        assert_eq!(outcome.snapshot.status, SubagentRunStatus::Failed);
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains(&dependency) && error.contains(status.as_str()))
        );
        assert!(
            tokio::time::timeout(NO_EVENT_TIMEOUT, starts.recv())
                .await
                .is_err(),
            "blocked child started after dependency {}",
            status.as_str()
        );
        let assignment = runs.assignment(&dependent_id).expect("assignment lineage");
        assert_eq!(assignment.attempts[0].status, SubagentRunStatus::Failed);
        drop(dependency_release);
    }
}

#[tokio::test]
async fn already_failed_dependency_is_rejected_before_child_creation() {
    let (runs, mut starts) = controlled_runs(1);
    let dependency = runs
        .launch(launch("already failed", true, 30))
        .expect("dependency launch")
        .id;
    let (_, _, dependency_release) = next_build_start(&mut starts).await;
    runs.finish(&dependency, false, "session-a", |record, attempt| {
        attempt.status = SubagentRunStatus::Failed;
        record.snapshot.activity = "failed".to_string();
        attempt.error = Some("dependency failed".to_string());
    });

    let mut dependent = launch("must remain unstarted", false, 30);
    dependent.attempt.relations.depends_on = vec![dependency.clone()];
    let error = runs
        .launch(dependent)
        .expect_err("terminal unsuccessful dependency must reject submission");
    assert!(error.contains(&dependency));
    assert!(error.contains("failed"));
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, starts.recv())
            .await
            .is_err(),
        "rejected child must not start"
    );
    drop(dependency_release);
}

#[tokio::test]
async fn dependency_results_are_captured_when_the_dependent_is_admitted() {
    let runs = SubagentRuns::new("dependency-results", 2, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let first = runs
        .launch(launch("first evidence source", true, 30))
        .expect("first dependency")
        .id;
    let second = runs
        .launch(launch("second evidence source", true, 30))
        .expect("second dependency")
        .id;
    while observed_provider.call_count() < 2 {
        tokio::task::yield_now().await;
    }

    let mut dependent = launch("synthesize evidence", false, 30);
    dependent.attempt.parent_context.current_request = "Parent synthesis request".to_string();
    dependent.attempt.relations.depends_on = vec![second.clone(), first.clone()];
    let dependent_id = runs.launch(dependent).expect("fan-in submission").id;
    assert_eq!(
        runs.snapshot(&dependent_id)
            .expect("dependent snapshot")
            .status,
        SubagentRunStatus::Queued
    );
    runs.update(&second, |_, attempt| {
        attempt.changed_files.push("src/second.rs".to_string());
    });
    runs.finish_completed(
        &first,
        "first final result".to_string(),
        true,
        "dependency-results",
    );
    runs.finish_completed(
        &second,
        "second final result".to_string(),
        true,
        "dependency-results",
    );
    while observed_provider.call_count() < 3 {
        tokio::task::yield_now().await;
    }

    let requests = observed_provider.requests();
    let prompt = requests[2]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    let second_position = prompt.find(&format!("## {second}")).unwrap();
    let first_position = prompt.find(&format!("## {first}")).unwrap();
    assert!(
        second_position < first_position,
        "declared order must be preserved"
    );
    assert_eq!(prompt.matches("<dependency_results>").count(), 1);
    assert_eq!(prompt.matches("first final result").count(), 1);
    assert_eq!(prompt.matches("second final result").count(), 1);
    assert!(prompt.contains("src/second.rs"));
    assert!(prompt.contains("Complete synthesize evidence"));
    assert!(prompt.contains("Parent synthesis request"));

    observed_provider.release(3);
    assert_eq!(
        wait_outcome(&runs, &dependent_id).await.snapshot.status,
        SubagentRunStatus::Completed
    );
}

#[tokio::test]
async fn one_fifo_limit_orders_foreground_and_background_runs_together() {
    let (runs, mut starts) = controlled_runs(1);
    let first_id = runs
        .launch(launch("first background", true, 5))
        .expect("first run should launch")
        .id;
    let (first_description, first_background, first_release) = next_build_start(&mut starts).await;
    assert_eq!(first_description, "first background");
    assert!(first_background);

    let second_id = runs
        .launch(launch("second foreground", false, 5))
        .expect("second run should queue")
        .id;
    let third_id = runs
        .launch(launch("third background", true, 5))
        .expect("third run should queue")
        .id;
    let queued = runs
        .snapshots()
        .into_iter()
        .filter(|snapshot| snapshot.status == SubagentRunStatus::Queued)
        .map(|snapshot| snapshot.description)
        .collect::<Vec<_>>();
    assert!(queued.contains(&"second foreground".to_string()));
    assert!(queued.contains(&"third background".to_string()));

    first_release
        .send(())
        .expect("first build should be active");
    assert_eq!(
        wait_outcome(&runs, &first_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
    let (second_description, second_background, second_release) =
        next_build_start(&mut starts).await;
    assert_eq!(second_description, "second foreground");
    assert!(!second_background);

    second_release
        .send(())
        .expect("second build should be active");
    assert_eq!(
        wait_outcome(&runs, &second_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
    let (third_description, third_background, third_release) = next_build_start(&mut starts).await;
    assert_eq!(third_description, "third background");
    assert!(third_background);

    third_release
        .send(())
        .expect("third build should be active");
    assert_eq!(
        wait_outcome(&runs, &third_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
}

#[tokio::test]
async fn concurrency_changes_apply_without_interrupting_active_runs() {
    let (runs, mut starts) = controlled_runs(1);
    assert_eq!(
        runs.capacity(),
        SubagentCapacity {
            max_concurrent: 1,
            running: 0,
            queued: 0
        }
    );
    assert!(runs.set_max_concurrent(0).await.is_err());
    let first_id = runs
        .launch(launch("first", false, 5))
        .expect("first run should launch")
        .id;
    let (_, _, first_release) = next_build_start(&mut starts).await;
    let second_id = runs
        .launch(launch("second", false, 5))
        .expect("second run should queue")
        .id;

    assert_eq!(
        runs.capacity(),
        SubagentCapacity {
            max_concurrent: 1,
            running: 1,
            queued: 1
        }
    );
    runs.set_max_concurrent(2)
        .await
        .expect("increasing concurrency should apply immediately");
    let (second_description, _, second_release) = next_build_start(&mut starts).await;
    assert_eq!(second_description, "second");

    assert_eq!(
        runs.capacity(),
        SubagentCapacity {
            max_concurrent: 2,
            running: 2,
            queued: 0
        }
    );
    runs.set_max_concurrent(1)
        .await
        .expect("decreasing concurrency should preserve active runs");
    assert_eq!(
        runs.capacity(),
        SubagentCapacity {
            max_concurrent: 1,
            running: 2,
            queued: 0
        }
    );
    let third_id = runs
        .launch(launch("third", false, 5))
        .expect("third run should queue")
        .id;
    assert_eq!(
        runs.snapshot(&third_id)
            .expect("third snapshot should exist")
            .status,
        SubagentRunStatus::Queued
    );

    first_release.send(()).expect("first run should be active");
    assert_eq!(
        wait_outcome(&runs, &first_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, starts.recv())
            .await
            .is_err(),
        "lowered limit admitted queued work before active runs drained"
    );

    second_release
        .send(())
        .expect("second run should remain active");
    assert_eq!(
        wait_outcome(&runs, &second_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
    let (third_description, _, third_release) = next_build_start(&mut starts).await;
    assert_eq!(third_description, "third");
    third_release.send(()).expect("third run should be active");
    assert_eq!(
        wait_outcome(&runs, &third_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_guidance_is_in_the_first_model_request() {
    let runs = SubagentRuns::new("queued-guidance", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let first = runs.launch(launch("occupy capacity", true, 30)).unwrap().id;
    tokio::time::timeout(TEST_TIMEOUT, async {
        while observed.call_count() < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let queued = runs.launch(launch("queued research", true, 30)).unwrap().id;
    assert_eq!(
        runs.snapshot(&queued).unwrap().status,
        SubagentRunStatus::Queued
    );
    runs.steer(
        &queued,
        1,
        "First guidance: inspect ownership",
        ControlSource::Parent,
    )
    .unwrap();
    runs.steer(
        &queued,
        1,
        "Second guidance: cite evidence",
        ControlSource::Parent,
    )
    .unwrap();
    observed.release(1);
    let _ = wait_outcome(&runs, &first).await;
    tokio::time::timeout(TEST_TIMEOUT, async {
        while observed.call_count() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let requests = observed.requests();
    let prompt = requests[1]
        .messages
        .iter()
        .filter(|message| message.role() == Role::User)
        .map(mimir_types::Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    let first_guidance = prompt.find("First guidance: inspect ownership").unwrap();
    let second_guidance = prompt.find("Second guidance: cite evidence").unwrap();
    assert!(first_guidance < second_guidance);
    observed.release(1);
    assert_eq!(
        wait_outcome(&runs, &queued).await.snapshot.status,
        SubagentRunStatus::Completed
    );
}

#[tokio::test]
async fn stopping_a_queued_run_never_builds_it() {
    let (runs, mut starts) = controlled_runs(1);
    let active_id = runs
        .launch(launch("active", false, 5))
        .expect("active run should launch")
        .id;
    let (_, _, active_release) = next_build_start(&mut starts).await;
    let queued_id = runs
        .launch(launch("cancelled while queued", true, 5))
        .expect("second run should queue")
        .id;
    runs.steer(
        &queued_id,
        1,
        "Guidance retained until admission",
        ControlSource::Parent,
    )
    .expect("queued child should accept guidance");
    assert_eq!(
        runs.snapshot(&queued_id).expect("queued snapshot").activity,
        "guidance queued"
    );

    runs.stop(&queued_id, 1, ControlSource::Parent)
        .expect("queued run should stop");
    tokio::time::timeout(TEST_TIMEOUT, runs.wait_for_stopped())
        .await
        .unwrap()
        .unwrap();
    let stopped = runs.outcome(&queued_id).unwrap().unwrap();
    assert_eq!(stopped.snapshot.status, SubagentRunStatus::Stopped);
    let delivery = runs
        .steer(&queued_id, 1, "too late", ControlSource::Parent)
        .unwrap();
    assert_eq!(delivery.refused, Some(AttemptRefusal::Terminal));

    active_release
        .send(())
        .expect("active build should remain live");
    let _ = wait_outcome(&runs, &active_id).await;
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, starts.recv())
            .await
            .is_err(),
        "stopped queued run unexpectedly reached the builder"
    );
}
#[tokio::test]
async fn stop_all_cancels_running_and_queued_children() {
    let (runs, mut starts) = controlled_runs(1);
    let running = runs
        .launch(launch("running", false, 5))
        .expect("running child should launch")
        .id;
    let (_, _, release) = next_build_start(&mut starts).await;
    let queued = runs
        .launch(launch("queued", true, 5))
        .expect("queued child should launch")
        .id;

    assert_eq!(runs.stop_all(), 2);
    tokio::time::timeout(TEST_TIMEOUT, runs.wait_for_stopped())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        runs.outcome(&running).unwrap().unwrap().snapshot.status,
        SubagentRunStatus::Stopped
    );
    assert_eq!(
        runs.outcome(&queued).unwrap().unwrap().snapshot.status,
        SubagentRunStatus::Stopped
    );
    drop(release);
}

#[tokio::test]
async fn each_child_says_who_or_what_ended_it() {
    let (runs, mut starts) = controlled_runs(4);
    let mut ids = HashMap::new();
    for description in ["running", "user", "parent", "failing"] {
        let id = runs.launch(launch(description, true, 30)).unwrap().id;
        ids.insert(description, id);
    }
    let mut releases = HashMap::new();
    for _ in 0..4 {
        let (description, _, release) = next_build_start(&mut starts).await;
        releases.insert(description, release);
    }
    let ended_by = |description: &str| runs.child(&ids[description]).unwrap().ended_by;
    assert_eq!(ended_by("running"), None, "a running child has not ended");

    runs.stop(&ids["user"], 1, ControlSource::User).unwrap();
    runs.stop(&ids["parent"], 1, ControlSource::Parent).unwrap();
    runs.stop(&ids["parent"], 1, ControlSource::User).unwrap();
    releases.remove("failing").unwrap().send(()).unwrap();
    for description in ["user", "parent", "failing"] {
        wait_outcome(&runs, &ids[description]).await;
    }
    assert_eq!(
        ended_by("user"),
        Some(ChildEnd::Stopped(SubagentStopSource::User))
    );
    assert_eq!(
        ended_by("parent"),
        Some(ChildEnd::Stopped(SubagentStopSource::Parent)),
        "a later stop does not replace who asked first"
    );
    assert_eq!(
        ended_by("failing"),
        Some(ChildEnd::Failed("controlled builder failure".into()))
    );

    runs.stop_all();
    wait_outcome(&runs, &ids["running"]).await;
    assert_eq!(
        ended_by("running"),
        Some(ChildEnd::Stopped(SubagentStopSource::Conversation))
    );
}

#[tokio::test]
async fn background_stops_notify_once_but_foreground_stop_does_not() {
    let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        let _ = completion_tx.send(completion);
    });

    let running_background = runs
        .launch(launch("running background", true, 5))
        .expect("background run should launch")
        .id;
    let (_, _, running_release) = next_build_start(&mut starts).await;
    runs.stop(&running_background, 1, ControlSource::Parent)
        .expect("running background should stop");
    assert_eq!(
        wait_outcome(&runs, &running_background)
            .await
            .snapshot
            .status,
        SubagentRunStatus::Stopped
    );
    let running_completion = tokio::time::timeout(TEST_TIMEOUT, completion_rx.recv())
        .await
        .expect("running stop should notify")
        .expect("completion channel should remain open");
    assert_eq!(running_completion.run_id, running_background);
    assert!(runs.claim_completion(&running_completion.run_id));
    drop(running_release);

    let foreground = runs
        .launch(launch("active foreground", false, 5))
        .expect("foreground run should launch")
        .id;
    let (_, _, foreground_release) = next_build_start(&mut starts).await;
    let queued_background = runs
        .launch(launch("queued background", true, 5))
        .expect("background run should queue")
        .id;
    assert_eq!(
        runs.snapshot(&queued_background)
            .expect("queued snapshot should exist")
            .status,
        SubagentRunStatus::Queued
    );
    runs.stop(&queued_background, 1, ControlSource::Parent)
        .expect("queued background should stop");
    assert_eq!(
        wait_outcome(&runs, &queued_background)
            .await
            .snapshot
            .status,
        SubagentRunStatus::Stopped
    );
    let queued_completion = tokio::time::timeout(TEST_TIMEOUT, completion_rx.recv())
        .await
        .expect("queued stop should notify")
        .expect("completion channel should remain open");
    assert_eq!(queued_completion.run_id, queued_background);
    assert!(runs.claim_completion(&queued_completion.run_id));

    runs.stop(&foreground, 1, ControlSource::Parent)
        .expect("foreground run should stop without notifying");
    assert_eq!(
        wait_outcome(&runs, &foreground).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
    assert!(completion_rx.try_recv().is_err());
    drop(foreground_release);
}

#[tokio::test]
async fn dropping_a_wait_keeps_background_work_running() {
    let (runs, mut starts) = controlled_runs(1);
    let run_id = runs.launch(launch("background wait", true, 30)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, runs.wait(&run_id))
            .await
            .is_err()
    );
    assert_eq!(
        runs.snapshot(&run_id).unwrap().status,
        SubagentRunStatus::Running
    );
    assert!(runs.has_background_work());
    release.send(()).unwrap();
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.status,
        SubagentRunStatus::Failed
    );
}

#[test]
fn queued_guidance_cannot_shorten_the_admitted_watchdog() {
    let accepted_at = tokio::time::Instant::now();
    let admitted_at = accepted_at + Duration::from_mins(1);
    let (mut deadline, watchdog) = supervision_deadline(None, admitted_at);
    refresh_inactivity_deadline(watchdog, &mut deadline, accepted_at);
    assert_eq!(deadline, admitted_at + UNBOUNDED_WATCHDOG_TIMEOUT);
}

#[tokio::test]
async fn wait_registration_cannot_miss_completion_before_await() {
    let runs = SubagentRuns::new("wait-session", 1, |_| {});
    runs.insert_snapshot_for_test(running_snapshot("wait-race", false));
    let registration = runs
        .register_wait("wait-race")
        .expect("running subagent should register a waiter");
    assert!(registration.outcome.is_none());

    runs.finish_completed("wait-race", "finished".to_string(), false, "wait-session");

    assert!(matches!(registration.changes.has_changed(), Ok(true)));
    let outcome = runs
        .wait("wait-race")
        .await
        .expect("terminal outcome should remain available");
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(outcome.result.as_deref(), Some("finished"));
}

#[tokio::test]
async fn background_completion_signals_once_and_retains_the_full_result() {
    let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
    let runs = SubagentRuns::new("completion-session", 2, move |completion| {
        let _ = completion_tx.send(completion);
    });
    let full_result = "0123456789".repeat(1_000);
    let result_for_builder = full_result.clone();
    runs.set_builder(move |_| {
        let provider = RepeatingTextProvider::new(
            Arc::<str>::from(result_for_builder.clone()),
            StopReason::EndTurn,
        );
        async move { build_test_agent(provider) }
    });

    let background_id = runs
        .launch(launch("retain complete output", true, 4))
        .expect("background run should launch")
        .id;
    let completed = wait_outcome(&runs, &background_id).await;
    assert_eq!(completed.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(completed.result.as_deref(), Some(full_result.as_str()));
    let retained = runs
        .outcome(&background_id)
        .expect("completed run should remain addressable")
        .expect("completed run should have an outcome");
    assert_eq!(retained.result, completed.result);
    assert_eq!(
        runs.steer(&background_id, 1, "too late", ControlSource::Parent)
            .unwrap()
            .refused,
        Some(AttemptRefusal::Terminal)
    );

    let completion = tokio::time::timeout(TEST_TIMEOUT, completion_rx.recv())
        .await
        .expect("timed out waiting for background completion")
        .expect("completion channel closed");
    assert_eq!(completion.session_id, "completion-session");
    assert_eq!(completion.run_id, background_id);
    assert!(runs.has_background_work());
    assert!(runs.claim_completion(&completion.run_id));
    assert!(!runs.has_background_work());

    let foreground_id = runs
        .launch(launch("foreground result", false, 4))
        .expect("foreground run should launch")
        .id;
    assert_eq!(
        wait_outcome(&runs, &foreground_id).await.snapshot.status,
        SubagentRunStatus::Completed
    );
    assert!(
        tokio::time::timeout(NO_EVENT_TIMEOUT, completion_rx.recv())
            .await
            .is_err(),
        "foreground completion unexpectedly notified the parent"
    );
}

#[tokio::test]
async fn terminal_handle_continuation_reuses_history_and_refreshes_context() {
    let runs = SubagentRuns::new("continuation-session", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    let launch_configurations = Arc::new(Mutex::new(Vec::new()));
    let observed_configurations = Arc::clone(&launch_configurations);
    runs.set_builder(move |request| {
        observed_configurations
            .lock()
            .expect("launch configuration lock")
            .push((
                request.launch.connection.model().to_string(),
                request.launch.reasoning_level.clone(),
            ));
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let mut initial = launch("inspect original path", false, 10);
    initial.reasoning_level = Some("high".to_string());
    let expected_model = initial.connection.model().to_string();
    let expected_display = initial.connection.display_label();
    let run_id = runs
        .launch(initial)
        .expect("first attempt should launch")
        .id;
    while observed_provider.call_count() == 0 {
        tokio::task::yield_now().await;
    }

    let live_attempt = launch("inspect refreshed path", false, 10);
    let error = runs
        .continue_handle(&run_id, continuation_request(live_attempt))
        .expect_err("a live handle must be steered rather than continued");
    assert!(error.contains("send_subagent_message"));

    observed_provider.release(1);
    let first = wait_outcome(&runs, &run_id).await;
    assert!(!first.snapshot.continued);
    assert_eq!(first.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(
        first.snapshot.model.as_deref(),
        Some(expected_display.as_str())
    );
    assert_eq!(first.usage.input_tokens, 10);
    assert_eq!(first.usage.output_tokens, 5);

    let mut continuation = launch("inspect refreshed path", true, 10);
    continuation.attempt.brief.known_findings =
        vec!["The first pass located the owning module".to_string()];
    continuation.attempt.parent_context.current_request =
        "The parent changed the target to the restore path".to_string();
    let continued_id = runs
        .continue_handle(&run_id, continuation_request(continuation))
        .expect("terminal handle should continue")
        .id;
    assert_eq!(continued_id, run_id);
    while observed_provider.call_count() < 2 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);

    let second = wait_outcome(&runs, &run_id).await;
    assert!(second.snapshot.continued);
    assert_eq!(second.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(
        second.snapshot.model.as_deref(),
        Some(expected_display.as_str())
    );
    assert_eq!(second.usage.input_tokens, 10);
    assert_eq!(second.usage.output_tokens, 5);

    let requests = observed_provider.requests();
    assert_eq!(requests.len(), 2);

    assert!(
        requests
            .iter()
            .all(|request| request.model == expected_model)
    );
    let second_text = requests[1]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(second_text.contains("Complete inspect original path"));
    assert!(second_text.contains("Complete inspect refreshed path"));
    assert!(second_text.contains("The first pass located the owning module"));
    assert!(second_text.contains("The parent changed the target to the restore path"));
    assert_eq!(
        *launch_configurations
            .lock()
            .expect("launch configuration lock"),
        vec![(expected_model, Some("high".to_string()))],
        "retained continuation should reuse the originally built agent configuration"
    );
}

fn set_persistent_test_runtime(
    runs: &SubagentRuns,
    memory: Arc<mimir_memory::JsonlSessionStore>,
    provider: ReleasingCaptureProvider,
    builds: Arc<AtomicUsize>,
) {
    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, false, 10);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    runs.set_builder(move |request| {
        builds.fetch_add(1, Ordering::SeqCst);
        let memory = Arc::clone(&memory);
        let provider = provider.clone();
        async move {
            Agent::builder()
                .provider(provider)
                .model("test-model")
                .session_id(request.run_id)
                .shared_memory(memory)
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
}

#[tokio::test]
async fn reopening_completed_worker_restores_its_user_and_assistant_conversation() {
    let journal_root = tempfile::tempdir().unwrap();
    let journal =
        mimir_memory::DelegationStore::new(journal_root.path(), "reopened-session").unwrap();
    let memory = Arc::new(mimir_memory::JsonlSessionStore::temporary());
    let provider = ReleasingCaptureProvider::default();
    let builds = Arc::new(AtomicUsize::new(0));
    let runs = SubagentRuns::new("reopened-session", 1, |_| {});
    runs.set_journal(journal.clone());
    set_persistent_test_runtime(
        &runs,
        Arc::clone(&memory),
        provider.clone(),
        Arc::clone(&builds),
    );
    provider.release(1);
    let handle = runs
        .launch(launch("original saved investigation", true, 10))
        .unwrap()
        .id;
    assert_eq!(
        wait_outcome(&runs, &handle).await.snapshot.status,
        SubagentRunStatus::Completed
    );
    let records = tokio::time::timeout(TEST_TIMEOUT, async {
        loop {
            let records = journal.load().unwrap();
            if records
                .iter()
                .any(|record| record.status == mimir_types::SubagentRunStatus::Completed)
            {
                break records;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    drop(runs);

    let reopened = SubagentRuns::new("reopened-session", 1, |_| {});
    reopened.restore(records);
    reopened.set_journal(journal);
    set_persistent_test_runtime(&reopened, memory, provider.clone(), Arc::clone(&builds));
    let visible = reopened.session_worker_presentations();
    assert_eq!(visible[0].agent_id, handle);
    assert_eq!(visible[0].attempt, Some(1));
    provider.release(1);
    assert_eq!(
        reopened
            .continue_handle(
                &handle,
                continuation_request(launch("related saved follow-up", true, 10))
            )
            .unwrap()
            .id,
        handle
    );
    assert_eq!(
        wait_outcome(&reopened, &handle).await.snapshot.status,
        SubagentRunStatus::Completed
    );
    assert_eq!(
        builds.load(Ordering::SeqCst),
        2,
        "reopening must build a new runtime"
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    let original_user = requests[0]
        .messages
        .iter()
        .find(|message| {
            message.role() == Role::User
                && message
                    .display_text()
                    .contains("Complete original saved investigation")
        })
        .unwrap();
    assert!(
        requests[1].messages.iter().any(|message| {
            message.role() == Role::User && message.display_text() == original_user.display_text()
        }),
        "the original user turn must survive as its own message, beyond the durable handoff"
    );
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.role() == Role::Assistant
                && message.display_text().contains("captured child result"))
    );
    assert!(requests[1].messages.iter().any(|message| {
        message.role() == Role::User
            && message
                .display_text()
                .contains("Complete related saved follow-up")
    }));
    assert_eq!(reopened.session_worker_presentations()[0].attempt, Some(2));
}

#[tokio::test]
async fn reopening_running_worker_stays_interrupted_until_explicit_continuation() {
    let (original, mut starts) = controlled_runs(1);
    let handle = original
        .launch(launch("interrupted investigation", true, 10))
        .unwrap()
        .id;
    let (_, _, release) = next_build_start(&mut starts).await;
    let record = original
        .inner
        .state
        .lock()
        .unwrap()
        .assignments
        .durable(&handle)
        .unwrap();
    assert_eq!(record.status, mimir_types::SubagentRunStatus::Running);
    original.stop(&handle, 1, ControlSource::Parent).unwrap();
    let _ = wait_outcome(&original, &handle).await;
    drop(release);
    drop(original);

    let reopened = SubagentRuns::new("interrupted-session", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let builds = Arc::new(AtomicUsize::new(0));
    set_persistent_test_runtime(
        &reopened,
        Arc::new(mimir_memory::JsonlSessionStore::temporary()),
        provider.clone(),
        Arc::clone(&builds),
    );
    reopened.restore(vec![record]);
    tokio::task::yield_now().await;
    assert_eq!(builds.load(Ordering::SeqCst), 0);
    assert_eq!(
        reopened.snapshot(&handle).unwrap().status,
        SubagentRunStatus::Interrupted
    );
    let visible = reopened.session_worker_presentations();
    assert_eq!(visible[0].agent_id, handle);
    assert_eq!(
        visible[0].status,
        mimir_types::SubagentRunStatus::Interrupted
    );
    assert_eq!(visible[0].attempt, Some(1));
    assert_eq!(
        reopened
            .steer(&handle, 1, "resume implicitly", ControlSource::Parent)
            .unwrap()
            .refused,
        Some(AttemptRefusal::Terminal)
    );
    assert_eq!(builds.load(Ordering::SeqCst), 0);
    provider.release(1);
    reopened
        .continue_handle(
            &handle,
            continuation_request(launch("resume investigation", true, 10)),
        )
        .unwrap();
    assert_eq!(
        wait_outcome(&reopened, &handle).await.snapshot.status,
        SubagentRunStatus::Completed
    );
    assert_eq!(builds.load(Ordering::SeqCst), 1);
    assert_eq!(reopened.session_worker_presentations()[0].attempt, Some(2));
}

#[tokio::test]
async fn recovered_terminal_handle_rebuilds_and_continues_the_same_assignment() {
    let runs = SubagentRuns::new("recovered-continuation-session", 1, |_| {});
    runs.restore(vec![mimir_types::DelegationAttemptRecord {
        assignment_id: "assignment-recovered".to_string(),
        attempt: 1,
        worker_id: "agent-recovered".to_string(),
        agent: "general-purpose".to_string(),

        description: "Inspect recovered path".to_string(),
        brief: mimir_types::SubagentBrief {
            objective: "Inspect original path".to_string(),
            scope: None,
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: Vec::new(),
            verification: Vec::new(),
        },
        operation: mimir_types::DelegationOperationKind::Launch,
        predecessor: None,
        step: None,
        reviews: None,
        depends_on: Vec::new(),
        status: mimir_types::SubagentRunStatus::Completed,
        result: Some("original result".to_string()),
        changed_files: Vec::new(),
        usage: Usage::default(),
        error: None,
        stop_requested_by: None,
    }]);
    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, false, 10);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    runs.set_builder(|_| async {
        build_test_agent(RepeatingTextProvider::new(
            "continued after restart",
            StopReason::EndTurn,
        ))
    });

    let continued = runs
        .continue_handle(
            "agent-recovered",
            continuation_request(launch("continue recovered path", false, 10)),
        )
        .expect("recovered terminal handle should rebuild")
        .id;
    assert_eq!(continued, "agent-recovered");
    let outcome = wait_outcome(&runs, &continued).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    assert!(outcome.snapshot.continued);
    assert_eq!(outcome.result.as_deref(), Some("continued after restart"));

    let assignment = runs.assignment(&continued).expect("assignment lineage");
    assert_eq!(assignment.id, "assignment-recovered");
    assert_eq!(assignment.attempts.len(), 2);
    assert_eq!(assignment.attempts[1].attempt, 2);
    assert_eq!(assignment.attempts[1].worker_id, "agent-recovered");
}

#[tokio::test]
async fn recovered_review_continuation_preserves_original_target() {
    let runs = SubagentRuns::new("recovered-review-session", 1, |_| {});
    runs.restore(vec![
        mimir_types::DelegationAttemptRecord {
            assignment_id: "assignment-target".to_string(),
            attempt: 1,
            worker_id: "agent-target".to_string(),
            agent: "general-purpose".to_string(),
            description: "Implement target".to_string(),
            brief: mimir_types::SubagentBrief {
                objective: "Implement target".to_string(),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            operation: mimir_types::DelegationOperationKind::Launch,
            predecessor: None,
            step: None,
            reviews: None,
            depends_on: Vec::new(),
            status: mimir_types::SubagentRunStatus::Completed,
            result: Some("immutable target result".to_string()),
            changed_files: vec!["src/target.rs".to_string()],
            usage: Usage::default(),
            error: None,
            stop_requested_by: None,
        },
        mimir_types::DelegationAttemptRecord {
            assignment_id: "assignment-review".to_string(),
            attempt: 1,
            worker_id: "agent-review".to_string(),
            agent: "review".to_string(),
            description: "Review target".to_string(),
            brief: mimir_types::SubagentBrief {
                objective: "Review target".to_string(),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            operation: mimir_types::DelegationOperationKind::Launch,
            predecessor: None,
            step: None,
            reviews: Some(mimir_types::DelegationAttemptRef {
                worker_id: "agent-target".to_string(),
                attempt: 1,
            }),
            depends_on: Vec::new(),
            status: mimir_types::SubagentRunStatus::Failed,
            result: Some("review needs correction".to_string()),
            changed_files: Vec::new(),
            usage: Usage::default(),
            error: Some("review failed".to_string()),
            stop_requested_by: None,
        },
    ]);
    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, false, 10);
        resolved.agent = request.agent;
        resolved.role = Some(mimir_types::SubagentRole::Review);
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    runs.set_builder(|_| async { Err("controlled review rebuild failure".to_string()) });

    let continued = runs
        .continue_handle(
            "agent-review",
            continuation_request(launch("continue recovered review", false, 10)),
        )
        .expect("recovered reviewer should preserve and reuse its target")
        .id;
    let outcome = wait_outcome(&runs, &continued).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Failed);

    let assignment = runs
        .assignment(&continued)
        .expect("review assignment lineage");
    assert_eq!(assignment.attempts.len(), 2);
    let inherited = assignment.attempts[1]
        .reviews
        .as_ref()
        .expect("continued review edge");
    assert_eq!(inherited.worker_id, "agent-target");
    assert_eq!(inherited.attempt, 1);

    let state = runs
        .inner
        .state
        .lock()
        .expect("subagent state lock should remain available");
    let target = state
        .records
        .get("agent-review")
        .and_then(|record| record.review_target.as_ref())
        .expect("continued reviewer should retain target prompt context");
    assert_eq!(target.reference.worker_id, "agent-target");
    assert_eq!(target.reference.attempt, 1);
    assert_eq!(target.result.as_deref(), Some("immutable target result"));
}

#[tokio::test]
async fn fresh_recovery_gets_a_new_identity_and_conversation() {
    let runs = SubagentRuns::new("fresh-recovery-session", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let first_id = runs
        .launch(launch("first parser strategy", false, 10))
        .expect("first launch")
        .id;
    while observed_provider.call_count() < 1 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);
    let first = wait_outcome(&runs, &first_id).await;
    assert!(!first.snapshot.continued);

    let mut recovery = launch("fresh parser recovery", false, 10);
    recovery.attempt.brief.known_findings =
        vec!["The reviewed delimiter strategy remained broken".to_string()];
    recovery.attempt.brief.constraints = vec!["Use the existing token scanner instead".to_string()];
    recovery.attempt.brief.verification = vec!["Run parser regressions".to_string()];
    let recovery_id = runs.launch(recovery).expect("fresh recovery launch").id;
    assert_ne!(recovery_id, first_id);
    while observed_provider.call_count() < 2 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);
    let recovered = wait_outcome(&runs, &recovery_id).await;
    assert!(!recovered.snapshot.continued);

    let requests = observed_provider.requests();
    let second_text = requests[1]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(second_text.contains("Complete fresh parser recovery"));
    assert!(second_text.contains("reviewed delimiter strategy remained broken"));
    assert!(second_text.contains("Use the existing token scanner instead"));
    assert!(second_text.contains("Run parser regressions"));
    assert!(!second_text.contains("Complete first parser strategy"));
    assert!(!second_text.contains("captured child result"));
}

#[tokio::test]
async fn continuation_carries_usage_from_an_unclaimed_background_attempt() {
    let runs = SubagentRuns::new("continuation-usage-session", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let run_id = runs
        .launch(launch("background first attempt", true, 10))
        .expect("first attempt should launch")
        .id;
    while observed_provider.call_count() == 0 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);
    let first = wait_outcome(&runs, &run_id).await;
    assert_eq!(first.usage.input_tokens, 10);
    assert!(runs.completion_is_pending(&run_id));

    runs.continue_handle(
        &run_id,
        continuation_request(launch("foreground continuation", false, 10)),
    )
    .expect("unclaimed terminal handle should continue");
    while observed_provider.call_count() < 2 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);

    let second = wait_outcome(&runs, &run_id).await;
    assert_eq!(second.usage.input_tokens, 20);
    assert_eq!(second.usage.output_tokens, 10);
    assert!(!runs.completion_is_pending(&run_id));
}

#[tokio::test]
async fn final_answer_history_reaches_the_next_provider_request() {
    let runs = SubagentRuns::new("final-answer-continuation", 1, |_| {});
    let provider = RepeatingTextProvider::new("retained findings", StopReason::EndTurn);
    let observed = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let mut initial = launch("first attempt", false, 10);
    initial.role = Some(mimir_types::SubagentRole::Explore);
    let run_id = runs.launch(initial).expect("first attempt").id;
    let first = wait_outcome(&runs, &run_id).await;
    assert_eq!(first.snapshot.status, SubagentRunStatus::Completed);
    let first_result = first.result.expect("retained final answer");

    runs.continue_handle(
        &run_id,
        continuation_request(launch("second attempt", false, 10)),
    )
    .expect("continuation");
    let second = wait_outcome(&runs, &run_id).await;
    assert_eq!(second.snapshot.status, SubagentRunStatus::Completed);

    let requests = observed.requests();
    assert_eq!(requests.len(), 2);
    let second_text = requests[1]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(second_text.contains(&first_result));
}

#[tokio::test]
async fn build_failed_handle_can_be_continued_with_the_same_identity() {
    let runs = SubagentRuns::new("failed-continuation-session", 1, |_| {});
    let builds = Arc::new(AtomicUsize::new(0));
    let observed_builds = Arc::clone(&builds);
    runs.set_builder(move |_| {
        observed_builds.fetch_add(1, Ordering::SeqCst);
        async { Err("intentional build failure".to_string()) }
    });

    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, false, 5);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });

    let initial = launch("first failed build", false, 5);
    let run_id = runs
        .launch(initial)
        .expect("initial launch should register")
        .id;
    let first = wait_outcome(&runs, &run_id).await;
    assert_eq!(first.snapshot.status, SubagentRunStatus::Failed);

    let continuation = launch("retry failed build", false, 5);
    let continued = runs
        .continue_handle(&run_id, continuation_request(continuation))
        .expect("build-failed handle should remain continuable")
        .id;
    assert_eq!(continued, run_id);
    let second = wait_outcome(&runs, &run_id).await;
    assert!(second.snapshot.continued);
    assert_eq!(builds.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn provider_receives_structured_brief_plan_identity_references_skills_and_role_context_in_order()
 {
    let temp = tempfile::tempdir().expect("temporary project");
    std::fs::write(temp.path().join("target.rs"), "fn target() {}\n").expect("reference file");
    let skill_dir = temp.path().join(".mimir/skills/probe");
    std::fs::create_dir_all(&skill_dir).expect("skill directory");
    let skill_path = skill_dir.join("SKILL.md");
    std::fs::write(
        &skill_path,
        "---\nname: probe\ndescription: Probe\n---\nFollow the probe procedure.\n",
    )
    .expect("skill file");

    let runs = SubagentRuns::new("plan-context-session", 1, |_| {});
    let provider = RepeatingTextProvider::new("plan prose", StopReason::EndTurn);
    let observed_provider = provider.clone();
    let working_dir = temp.path().to_path_buf();
    let allowed_skill = skill_path.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        let working_dir = working_dir.clone();
        let allowed_skill = allowed_skill.clone();
        async move {
            Agent::builder()
                .provider(provider)
                .model("test-model")
                .working_dir(working_dir)
                .prompt_context_registry(skill_prompt_context(
                    "probe",
                    "Probe",
                    &allowed_skill,
                    "Follow the probe procedure.",
                ))
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });

    let mut child = launch("plan implementation", false, 5);
    child.working_dir = temp.path().to_path_buf();
    child.role = Some(mimir_types::SubagentRole::Plan);
    child.attempt.brief.scope = Some("Parser runtime".to_string());
    child.attempt.brief.known_findings = vec!["The old parser is obsolete".to_string()];
    child.attempt.brief.constraints = vec!["No compatibility wrapper".to_string()];
    child.attempt.brief.acceptance_criteria = vec!["One active parser path".to_string()];
    child.attempt.brief.verification = vec!["Run parser tests".to_string()];
    child.attempt.parent_context.references = vec![RunReference::new(
        "@target.rs",
        "target.rs",
        RunReferenceKind::File,
    )];
    child.attempt.parent_context.skills =
        vec![RunSkill::new("@probe", "probe", Some(skill_path), None)];
    child.attempt.parent_context.plan_markdown =
        Some("# Accepted plan\nReplace the parser".to_string());
    child.attempt.parent_context.plan_artifact = Some(mimir_types::PlanArtifactIdentity::new(
        "plan-1",
        "parser-plan",
        "Parser plan",
    ));
    child.attempt.parent_context.issue_updates = vec!["Original parser request".to_string()];

    let run_id = runs.launch(child).expect("plan child should launch").id;
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(outcome.usage.input_tokens, 10);
    assert_eq!(outcome.usage.output_tokens, 5);
    let requests = observed_provider.requests();
    let text = requests[0]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    for expected in [
        "## Scope\nParser runtime",
        "The old parser is obsolete",
        "No compatibility wrapper",
        "One active parser path",
        "Run parser tests",
        "Original parser request",
        "parser-plan",
        "# Accepted plan",
        "fn target() {}",
        "Follow the probe procedure.",
        "### Concise Git context",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in {text}");
    }
    assert!(
        text.find("fn target() {}").unwrap() < text.find("Follow the probe procedure.").unwrap()
    );
    assert!(
        text.find("Follow the probe procedure.").unwrap()
            < text.find("### Concise Git context").unwrap()
    );
}

#[tokio::test]
async fn read_only_launch_uses_build_and_a_separate_role_block() {
    let runs = SubagentRuns::new("read-only-session", 1, |_| {});
    let provider = RepeatingTextProvider::new("evidence found", StopReason::EndTurn);
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move {
            Agent::builder()
                .provider(provider)
                .model("test-model")
                .prompt_context_registry(guideline_prompt_context("project guideline marker"))
                .role_prompt("explore role marker")
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let mut child = launch("inspect read-only flow", false, 3);
    child.plan_eligible = true;

    let run_id = runs.launch(child).expect("read-only run should launch").id;
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.status,
        SubagentRunStatus::Completed
    );

    let requests = observed_provider.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    let updates = request
        .messages
        .iter()
        .filter(|message| matches!(message, mimir_types::Message::System(_)))
        .map(mimir_types::Message::model_text)
        .filter_map(|text| mimir_test_support::runtime_context_update(&text))
        .collect::<Vec<_>>();
    assert_eq!(
        updates.len(),
        1,
        "first child request has one context baseline"
    );
    let context = &updates[0];
    assert!(context.reset);
    let mode = context.sections["mode"].as_deref().unwrap();
    assert!(mode.contains("You are operating in [BUILD] mode."));
    let system = request.instructions.stable.as_deref().unwrap();
    assert!(!system.contains("You are operating in [BUILD] mode."));
    assert!(request.instructions.request_local.is_none());
    let role = system
        .find("### YOUR ROLE\nexplore role marker")
        .expect("role block should render");
    let guidelines = system
        .find("### USER GUIDELINES")
        .expect("project guideline block should render");
    assert!(role < guidelines);
    assert!(system[guidelines..].contains("project guideline marker"));
    assert!(!system[guidelines..].contains("explore role marker"));
}
#[tokio::test]
async fn builtin_review_accepts_a_current_workspace_brief_without_target_relation() {
    let runs = SubagentRuns::new("workspace-review", 1, |_| {});
    runs.set_builder(|_| async { Err("builder reached".to_string()) });
    let mut child = launch("review current workspace", false, 5);
    child.role = Some(mimir_types::SubagentRole::Review);

    let run_id = runs
        .launch(child)
        .expect("workspace review should be admitted")
        .id;
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Failed);
}

#[tokio::test]
async fn review_provider_receives_originating_context_and_launch_time_git_snapshot() {
    let temp = tempfile::tempdir().expect("temporary review repository");
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .args(args)
            .current_dir(temp.path())
            .output()
            .expect("git command should run");
        assert!(
            output.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
    };
    git(&["init"]);
    git(&["config", "user.email", "mimir@example.invalid"]);
    git(&["config", "user.name", "Mimir Test"]);
    std::fs::write(temp.path().join("tracked.rs"), "fn original() {}\n").expect("tracked file");
    git(&["add", "tracked.rs"]);
    git(&["commit", "-m", "baseline"]);
    std::fs::write(temp.path().join("tracked.rs"), "fn changed() {}\n").expect("unstaged change");
    std::fs::write(temp.path().join("staged.rs"), "fn staged() {}\n").expect("staged file");
    git(&["add", "staged.rs"]);
    std::fs::write(temp.path().join("untracked.rs"), "fn untracked() {}\n")
        .expect("untracked file");

    let runs = SubagentRuns::new("review-context-session", 1, |_| {});

    runs.restore(vec![mimir_types::DelegationAttemptRecord {
        assignment_id: "assignment-review-target".to_string(),
        attempt: 1,
        worker_id: "agent-review-target".to_string(),
        agent: "general-purpose".to_string(),
        description: "Implement restore plan".to_string(),
        brief: mimir_types::SubagentBrief {
            objective: "Implement the accepted restore plan".to_string(),
            scope: Some("Session restore".to_string()),
            known_findings: Vec::new(),
            constraints: Vec::new(),
            acceptance_criteria: vec!["Session restore remains race-free".to_string()],
            verification: Vec::new(),
        },
        operation: mimir_types::DelegationOperationKind::Launch,
        predecessor: None,
        step: None,
        reviews: None,
        depends_on: Vec::new(),
        status: mimir_types::SubagentRunStatus::Completed,
        result: Some("completed review target result".to_string()),
        changed_files: vec!["src/restore.rs".to_string()],
        usage: Usage::default(),
        error: None,
        stop_requested_by: None,
    }]);
    let provider = RepeatingTextProvider::new("review prose", StopReason::EndTurn);
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let mut child = launch("review implementation", false, 5);
    child.working_dir = temp.path().to_path_buf();
    child.role = Some(mimir_types::SubagentRole::Review);

    child.attempt.relations.reviews = Some("agent-review-target".to_string());
    child.attempt.parent_context.current_request =
        "Implement the accepted restore plan without compatibility code".to_string();
    child.attempt.brief.acceptance_criteria = vec!["Session restore remains race-free".to_string()];
    let run_id = runs.launch(child).expect("review child should launch").id;
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);

    let requests = observed_provider.requests();
    assert_eq!(
        requests.len(),
        1,
        "final answer completes without continuation"
    );
    let first_text = requests[0]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(first_text.contains("Implement the accepted restore plan without compatibility code"));
    assert!(first_text.contains("Session restore remains race-free"));

    assert!(first_text.contains("<review_target>"));
    assert!(first_text.contains("completed review target result"));
    assert!(first_text.contains("src/restore.rs"));
    assert!(first_text.contains("## Launch-time Git snapshot"));
    assert!(first_text.contains("### Staged diff"));
    assert!(first_text.contains("staged.rs"));
    assert!(first_text.contains("### Unstaged diff"));
    assert!(first_text.contains("tracked.rs"));
    assert!(first_text.contains("### Untracked paths"));
    assert!(first_text.contains("untracked.rs"));
    assert!(!first_text.contains("fn untracked()"));
}

#[tokio::test]
async fn builtin_final_answer_completes_without_correction_and_preserves_full_text() {
    for role in [
        mimir_types::SubagentRole::GeneralPurpose,
        mimir_types::SubagentRole::Explore,
        mimir_types::SubagentRole::Plan,
        mimir_types::SubagentRole::Review,
    ] {
        let runs = SubagentRuns::new("final-answer-session", 1, |_| {});
        let answer = format!(
            "Findings for {role:?}: {}\nretained findings tail",
            "x".repeat(COMPLETION_PREVIEW_CHARS * 2)
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = SequencedTextProvider {
            responses: Arc::new(vec![Arc::from(answer.clone())]),
            calls: Arc::clone(&calls),
        };
        runs.set_builder(move |_| {
            let provider = provider.clone();
            async move { build_test_agent(provider) }
        });
        let mut child = launch("return findings", false, 4);
        child.role = Some(role);
        let run_id = runs.launch(child).expect("built-in child should launch").id;
        let outcome = wait_outcome(&runs, &run_id).await;

        assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
        assert_eq!(outcome.result.as_deref(), Some(answer.as_str()));
        assert!(outcome.error.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn configured_skills_are_preloaded_into_the_child_request() {
    let temp = tempfile::tempdir().expect("temporary project");
    let skill_dir = temp.path().join(".mimir/skills/probe-skill");
    std::fs::create_dir_all(&skill_dir).expect("skill directory");
    let skill_path = skill_dir.join("SKILL.md");
    std::fs::write(
        &skill_path,
        "---\nname: probe-skill\ndescription: Test preload\n---\nUse the exact probe procedure.\n",
    )
    .expect("skill fixture");

    let runs = SubagentRuns::new("skill-session", 1, |_| {});
    let provider = RepeatingTextProvider::new("skill applied", StopReason::EndTurn);
    let observed_provider = provider.clone();
    let working_dir = temp.path().to_path_buf();
    let allowed_skill_path = skill_path.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        let working_dir = working_dir.clone();
        let skill_path = allowed_skill_path.clone();
        async move {
            Agent::builder()
                .provider(provider)
                .model("test-model")
                .working_dir(working_dir)
                .prompt_context_registry(skill_prompt_context(
                    "probe-skill",
                    "Test preload",
                    &skill_path,
                    "Use the exact probe procedure.",
                ))
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let mut launch = launch("preload configured skill", false, 3);
    launch.preloaded_skills = vec![RunSkill::new(
        "@probe-skill",
        "probe-skill",
        Some(skill_path),
        None,
    )];

    let run_id = runs.launch(launch).expect("skill run should launch").id;
    let outcome = wait_outcome(&runs, &run_id).await;

    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    let requests = observed_provider.requests();
    assert_eq!(requests.len(), 1);
    let model_text = requests[0]
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(model_text.contains("<name>probe-skill</name>"));
    assert!(model_text.contains("Use the exact probe procedure."));
}

#[test]
fn file_change_events_become_typed_completion_facts() {
    let runs = SubagentRuns::new("workspace-facts", 1, |_| {});
    let mut snapshot = running_snapshot("agent-change", true);
    snapshot.description = "Edit auth".to_string();
    snapshot.activity = "editing".to_string();
    runs.insert_snapshot_for_test(snapshot);
    let file = FileChangeFile::from_text_diff(
        "src/auth.rs",
        FileChangeStatus::Updated,
        "old\n",
        "new\n",
        Some(1),
        1,
    );
    runs.observe_event(
        "agent-change",
        &SessionEvent::Tool(mimir_agent::ToolEvent::Started {
            target_path: None,
            name: "edit_file".to_string(),
            id: "edit-1".to_string(),
            invocation_id: "invocation-edit-1".to_string(),
            input: serde_json::json!({
                "path": "src/auth.rs",
                "old_string": "old",
                "new_string": "new"
            }),
            presentation: ToolPresentation::new(
                ToolDisplayKind::FileChange,
                "Edit authentication files",
            ),
        }),
    );
    assert_eq!(
        runs.snapshot("agent-change")
            .expect("active snapshot")
            .activity,
        "Edit authentication files"
    );
    runs.observe_event(
        "agent-change",
        &SessionEvent::Tool(mimir_agent::ToolEvent::Finished(
            crate::state::finished_tool_for_test(
                "edit-1",
                "edit_file",
                "updated",
                false,
                ToolOutputProfile::FileChange(FileChangeProfile::single(file)),
                ToolPresentation::new(ToolDisplayKind::FileChange, "Edit authentication files"),
                Some(Duration::from_millis(5)),
            ),
        )),
    );
    runs.finish_completed(
        "agent-change",
        "Auth updated".to_string(),
        false,
        "workspace-facts",
    );

    let outcome = runs
        .outcome("agent-change")
        .expect("run exists")
        .expect("run completed");
    assert_eq!(outcome.changed_files, vec!["src/auth.rs"]);
    let completion = completion_context(&outcome, 4).expect("terminal completion context");
    assert_eq!(completion.changed_files(), &["src/auth.rs".to_string()]);
    assert_eq!(completion.result_preview(), "Auth");
    assert!(completion.result_truncated());
    assert_eq!(
        completion.status(),
        mimir_agent::SubagentRunStatus::Completed
    );
}

#[tokio::test]
async fn textual_tool_call_markup_is_never_accepted_as_a_completed_result() {
    let runs = SubagentRuns::new("malformed-result-session", 1, |_| {});
    let raw_markup = "<TOOL_CALL><function=read_file><parameter=path>secret.rs</parameter></function></TOOL_CALL>";
    let provider = RepeatingTextProvider::new(raw_markup, StopReason::EndTurn);
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let run_id = runs
        .launch(launch("reject textual tool markup", false, 3))
        .expect("run should launch")
        .id;
    let outcome = wait_outcome(&runs, &run_id).await;

    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Failed);
    assert!(outcome.result.is_none());
    let error = outcome.error.expect("failure should be readable");
    assert_eq!(
        error,
        "Subagent returned textual tool-call markup instead of a final answer"
    );
    assert!(!error.contains("<TOOL_CALL>"));
    assert!(!error.contains("secret.rs"));
}

#[test]
fn textual_tool_call_detection_covers_provider_markup_variants() {
    for markup in [
        "<tool_call><function=read_file></function></tool_call>",
        "<TOOL_CALL><Invoke name=\"read_file\"></Invoke></TOOL_CALL>",
        "<tool_call><function name=\"read_file\"></function></tool_call>",
        "<tool_use name=\"read_file\">{}</tool_use>",
        "<antml:function_calls><antml:invoke name=\"read_file\" />",
        "]<]minimax[>[<invoke type=\"glob\">",
    ] {
        assert!(contains_textual_tool_call(markup), "missed {markup}");
    }
    assert!(!contains_textual_tool_call(
        "The report discusses structured tool APIs without pseudo-call tags."
    ));
}

#[tokio::test]
async fn steering_remains_available_at_the_soft_boundary() {
    let runs = SubagentRuns::new("steering-session", 1, |_| {});
    let provider = SteeringProvider::default();
    let observed_provider = provider.clone();
    let tool = BoundaryTool::default();
    let release = Arc::clone(&tool.release);
    runs.set_builder(move |_| {
        let provider = provider.clone();
        let tool = tool.clone();
        async move {
            let catalog = mimir_tools::ToolCatalog::new();
            catalog
                .add(
                    mimir_tools::ToolOwner::new("mimir.cli.test"),
                    Arc::new(tool),
                )
                .expect("boundary tool should register");
            Agent::builder()
                .provider(provider)
                .tool_catalog(catalog.view())
                .model("test-model")
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let run_id = runs
        .launch(launch("steer at boundary", false, 1))
        .expect("steering run should launch")
        .id;
    wait_for_snapshot(&runs, &run_id, |snapshot| snapshot.tool_uses == 1).await;

    runs.steer(
        &run_id,
        1,
        "focus on boundary safety",
        ControlSource::Parent,
    )
    .expect("running subagent should accept guidance");
    wait_for_snapshot(&runs, &run_id, |snapshot| {
        snapshot.activity == "guidance queued"
    })
    .await;
    release.notify_one();

    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(outcome.result.as_deref(), Some("steered result"));
    let requests = observed_provider
        .requests
        .lock()
        .expect("steering request lock poisoned")
        .clone();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].messages.iter().any(|message| {
        message.role() == Role::User && message.display_text().contains("focus on boundary safety")
    }));
}

#[tokio::test]
async fn configuration_only_session_retirement_reclaims_production_graph() {
    let provider = RepeatingTextProvider::new("unused", StopReason::EndTurn);
    let (_temp, _session, _connection, runs, builder) =
        production_ownership_fixture("memory-ownership-configuration", 1, Arc::new(provider));
    let ownership = runs.memory_ownership_probe();
    let catalog_runtime = runs
        .catalog_runtime_probe()
        .expect("production composition should install a live catalog runtime");
    assert!(!runs.types().is_empty(), "production catalog starts live");

    assert!(!runs.session_runtime_is_retired());
    runs.retire_session_runtime().await.unwrap();
    assert!(runs.session_runtime_is_retired());

    assert!(
        runs.types().is_empty(),
        "retirement withdraws live catalog authority instead of freezing plugin contributions"
    );
    assert!(
        catalog_runtime.upgrade().is_none(),
        "retirement must release the live catalog runtime captures"
    );
    runs.retire_session_runtime().await.unwrap();
    drop(builder);
    drop(runs);

    assert!(
        ownership.is_reclaimed(),
        "session retirement must break the configuration-only builder catalog cycle"
    );
}

#[tokio::test]
async fn completed_warm_child_session_retirement_preserves_result_and_reclaims_graph() {
    let provider = RepeatingTextProvider::new("ownership probe complete", StopReason::EndTurn);
    let (_temp, _session, _connection, runs, builder) =
        production_ownership_fixture("memory-ownership-completed-child", 1, Arc::new(provider));
    let run_id = runs
        .launch(launch("complete ownership probe", false, 10))
        .expect("production-composed child should launch")
        .id;
    let outcome = wait_outcome(&runs, &run_id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    let retained_agent = runs
        .retained_agent_probe_for_memory_diagnostic(&run_id)
        .expect("completed child should remain warm");
    wait_for_agent_owner_count(&retained_agent, 1).await;
    let ownership = runs.memory_ownership_probe();

    runs.retire_session_runtime().await.unwrap();
    wait_for_agent_owner_count(&retained_agent, 0).await;
    assert!(runs.session_runtime_is_retired());
    assert_eq!(
        runs.outcome(&run_id)
            .expect("completed run should remain addressable")
            .expect("completed run should retain its outcome")
            .result
            .as_deref(),
        Some("ownership probe complete")
    );
    drop(builder);
    drop(runs);

    assert!(retained_agent.upgrade().is_none());
    assert!(
        ownership.is_reclaimed(),
        "retiring builders and warm Agents must close both catalog backedges"
    );
}

#[test]
fn warm_agent_limit_is_derived_and_absolutely_bounded() {
    assert_eq!(warm_agent_limit(1), 8);
    assert_eq!(warm_agent_limit(4), 8);
    assert_eq!(warm_agent_limit(8), 16);
    assert_eq!(warm_agent_limit(16), 16);
    assert_eq!(warm_agent_limit(usize::MAX), 16);
}

#[tokio::test]
async fn cache_pressure_evicts_oldest_completion_and_cold_continue_refreshes_recency() {
    let runs = SubagentRuns::new("warm-retention", 1, |_| {});
    let provider = RepeatingTextProvider::new("retained result", StopReason::EndTurn);
    let observed_provider = provider.clone();
    let builds = Arc::new(AtomicUsize::new(0));
    let observed_builds = Arc::clone(&builds);
    runs.set_builder(move |_| {
        let provider = provider.clone();
        observed_builds.fetch_add(1, Ordering::SeqCst);
        async move { build_test_agent(provider) }
    });

    let resolver_calls = Arc::new(AtomicUsize::new(0));
    let observed_resolver_calls = Arc::clone(&resolver_calls);
    runs.set_resolver(move |request| {
        observed_resolver_calls.fetch_add(1, Ordering::SeqCst);
        let mut resolved = launch(&request.attempt.description, false, 10);
        resolved.agent = request.agent;
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });

    let mut handles = Vec::new();
    for index in 0..9 {
        let handle = runs
            .launch(launch(&format!("warm attempt {index}"), false, 10))
            .unwrap()
            .id;
        let outcome = wait_outcome(&runs, &handle).await;
        assert_eq!(outcome.result.as_deref(), Some("retained result"));
        handles.push(handle);
    }
    let warm = warm_handles(&runs);
    assert_eq!(warm.len(), 8);
    assert!(!warm.contains(&handles[0]));
    assert!(warm.contains(&handles[8]));
    assert_eq!(builds.load(Ordering::SeqCst), 9);
    assert_eq!(runs.assignment(&handles[0]).unwrap().attempts.len(), 1);

    runs.continue_handle(
        &handles[0],
        continuation_request(launch("cold correction", false, 10)),
    )
    .unwrap();
    let continued = wait_outcome(&runs, &handles[0]).await;
    assert!(continued.snapshot.continued);
    assert_eq!(builds.load(Ordering::SeqCst), 10);

    assert_eq!(resolver_calls.load(Ordering::SeqCst), 0);
    assert_eq!(runs.assignment(&handles[0]).unwrap().attempts.len(), 2);
    let warm = warm_handles(&runs);
    assert_eq!(warm.len(), 8);
    assert!(warm.contains(&handles[0]));
    assert!(!warm.contains(&handles[1]));

    let request_text = observed_provider
        .requests()
        .last()
        .unwrap()
        .messages
        .iter()
        .map(mimir_types::Message::model_text)
        .collect::<String>();
    assert!(request_text.contains("<prior_attempt>"));
    assert!(request_text.contains("retained result"));
    assert!(request_text.contains("revalidate these facts"));
}

#[tokio::test]
async fn replace_and_goal_settlement_retire_only_semantically_owned_conversations() {
    let runs = SubagentRuns::new("semantic-retirement", 1, |_| {});
    let provider = RepeatingTextProvider::new("done", StopReason::EndTurn);
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let predecessor = runs.launch(launch("replace me", false, 10)).unwrap().id;
    wait_outcome(&runs, &predecessor).await;
    let ordinary = runs.launch(launch("ordinary", false, 10)).unwrap().id;
    wait_outcome(&runs, &ordinary).await;

    let mut replacement = launch("replacement", false, 10);
    replacement.attempt.operation = DelegationOperation::Replace {
        worker: predecessor.clone(),
    };
    let replacement_id = runs.launch(replacement).unwrap().id;
    assert!(!warm_handles(&runs).contains(&predecessor));
    assert!(warm_handles(&runs).contains(&ordinary));
    wait_outcome(&runs, &replacement_id).await;

    let goal_id = mimir_types::GoalId::new("goal-retirement");
    let mut owned = launch("goal owned", false, 10);
    owned.attempt.parent_context.task_intent = TaskIntent::Goal {
        goal: mimir_types::GoalContext::new(goal_id.clone()),
    };
    let owned_id = runs.launch(owned).unwrap().id;
    wait_outcome(&runs, &owned_id).await;
    assert!(warm_handles(&runs).contains(&owned_id));
    let agent = runs
        .retained_agent_probe_for_memory_diagnostic(&owned_id)
        .expect("completed goal child should remain warm");
    // On this current-thread runtime the driver finishes its empty retirement
    // drain before yielding after dropping its final temporary Agent owner.
    wait_for_agent_owner_count(&agent, 1).await;
    assert_eq!(runs.settle_goal(&goal_id).await.unwrap(), 0);
    assert!(!warm_handles(&runs).contains(&owned_id));
    assert!(
        agent.upgrade().is_none(),
        "goal withdrawal must reclaim an exited child without another launch or session shutdown"
    );
    assert!(warm_handles(&runs).contains(&ordinary));
    assert!(warm_handles(&runs).contains(&replacement_id));
}

#[tokio::test]
async fn goal_settlement_stops_only_active_goal_owned_children() {
    let runs = SubagentRuns::new("mixed-goal-ownership", 2, |_| {});
    let provider = ReleasingCaptureProvider::default();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let goal_id = mimir_types::GoalId::new("goal-owned-active");
    let mut owned = launch("goal owned", true, 10);
    owned.attempt.parent_context.task_intent = TaskIntent::Goal {
        goal: mimir_types::GoalContext::new(goal_id.clone()),
    };
    let owned_id = runs.launch(owned).unwrap().id;
    let ordinary_id = runs.launch(launch("ordinary", true, 10)).unwrap().id;

    assert_eq!(runs.settle_goal(&goal_id).await.unwrap(), 1);
    assert_eq!(
        wait_outcome(&runs, &owned_id).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
    assert_eq!(
        runs.child(&owned_id).unwrap().ended_by,
        Some(ChildEnd::Stopped(SubagentStopSource::Goal))
    );
    assert_eq!(
        runs.snapshot(&ordinary_id).unwrap().status,
        SubagentRunStatus::Running
    );

    runs.stop_all();
    assert_eq!(
        wait_outcome(&runs, &ordinary_id).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
}

#[tokio::test]
async fn goal_settlement_remains_retired_when_a_cancelled_builder_finishes_first() {
    let runs = SubagentRuns::new("goal-build-race", 1, |_| {});
    let provider = RepeatingTextProvider::new("done", StopReason::EndTurn);
    let (started_tx, mut starts) = mpsc::unbounded_channel();
    runs.set_builder(move |request| {
        let provider = provider.clone();
        let started_tx = started_tx.clone();
        async move {
            let (release_tx, release_rx) = oneshot::channel();
            started_tx
                .send((
                    request.launch.attempt.description.clone(),
                    request.launch.attempt.run_in_background,
                    release_tx,
                ))
                .map_err(|_| "build-start receiver closed".to_string())?;
            let _ = release_rx.await;
            build_test_agent(provider)
        }
    });
    let goal_id = mimir_types::GoalId::new("goal-build-race");
    let mut owned = launch("goal build race", false, 10);
    owned.attempt.parent_context.task_intent = TaskIntent::Goal {
        goal: mimir_types::GoalContext::new(goal_id.clone()),
    };
    let run_id = runs.launch(owned).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;

    assert_eq!(runs.settle_goal(&goal_id).await.unwrap(), 1);
    release.send(()).unwrap();
    assert_eq!(
        wait_outcome(&runs, &run_id).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
    assert!(!warm_handles(&runs).contains(&run_id));
}

#[tokio::test]
async fn a_stale_attempt_stop_never_cancels_a_continued_attempt_and_reads_never_claim() {
    let runs = SubagentRuns::new("stop-race-session", 1, |_| {});
    let changes = Arc::new(Mutex::new(Vec::new()));
    let observed_changes = Arc::clone(&changes);
    runs.observe_changes(move |runs, handle| {
        let attempt = runs
            .child(handle)
            .expect("a changed child exists")
            .snapshot
            .attempt;
        observed_changes
            .lock()
            .expect("change lock")
            .push((handle.to_string(), attempt));
    });
    let provider = ReleasingCaptureProvider::default();
    let observed_provider = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let run_id = runs
        .launch(launch("first pass", true, 10))
        .expect("first attempt should launch")
        .id;
    while observed_provider.call_count() == 0 {
        tokio::task::yield_now().await;
    }
    observed_provider.release(1);
    let first = wait_outcome(&runs, &run_id).await;
    assert_eq!(first.snapshot.attempt, 1);
    assert!(runs.completion_is_pending(&run_id));
    for _ in 0..3 {
        assert!(runs.child(&run_id).unwrap().completion_pending);
        assert!(runs.children()[0].completion_pending);
        assert!(runs.outcome(&run_id).unwrap().is_some());
    }
    assert!(
        runs.completion_is_pending(&run_id),
        "views and outcome reads leave the parent's completion pending"
    );

    let continued = runs
        .continue_handle(
            &run_id,
            continuation_request(launch("second pass", true, 10)),
        )
        .expect("terminal handle should continue");
    assert_eq!(continued.attempt, 2);
    while observed_provider.call_count() < 2 {
        tokio::task::yield_now().await;
    }
    let stale = runs.stop(&run_id, 1, ControlSource::Parent).unwrap();
    assert_eq!(stale.refused, Some(AttemptRefusal::AttemptChanged));
    assert_eq!(stale.snapshot.attempt, 2);
    assert_eq!(
        runs.snapshot(&run_id).unwrap().status,
        SubagentRunStatus::Running,
        "a delayed stop for attempt 1 leaves attempt 2 running"
    );
    assert_eq!(
        runs.stop(&run_id, 2, ControlSource::Parent)
            .unwrap()
            .refused,
        None
    );
    let stopped = wait_outcome(&runs, &run_id).await;
    assert_eq!(stopped.snapshot.attempt, 2);
    assert_eq!(stopped.snapshot.status, SubagentRunStatus::Stopped);
    assert_eq!(
        runs.stop(&run_id, 2, ControlSource::Parent)
            .unwrap()
            .refused,
        Some(AttemptRefusal::Terminal)
    );
    assert!(runs.stop(&run_id, 0, ControlSource::Parent).is_err());
    let changes = changes.lock().expect("change lock").clone();
    assert!(changes.contains(&(run_id.clone(), 1)));
    assert_eq!(
        changes.last(),
        Some(&(run_id.clone(), 2)),
        "settlement of the continued attempt is reported with its attempt"
    );
}
