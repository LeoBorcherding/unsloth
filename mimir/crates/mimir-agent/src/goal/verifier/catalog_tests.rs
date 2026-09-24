//! Verifier retries must retain the catalog snapshot used to build their request.

use std::{sync::atomic::Ordering, time::Duration};

use mimir_provider::{
    CompletionOutcome, CompletionTerminal, ProviderCacheHintPolicy, catalog::ModelProviderCatalog,
};
use mimir_types::{GoalCause, GoalCompletionProposal, GoalId, GoalPhase, ProviderFailure};

use super::*;
use crate::catalog_test_support::ControlledFactory;

#[tokio::test(start_paused = true)]
async fn verifier_retry_rejects_replacement_factory_with_stale_request_options() {
    let catalog = ModelProviderCatalog::new();
    let (old, mut old_calls) = ControlledFactory::new(ProviderCacheHintPolicy::openai_api());
    let registration = catalog
        .register("test", "provider", old.clone())
        .await
        .unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    let goal = GoalRecord {
        id: GoalId::new("retry-snapshot"),
        revision: 1,
        objective: "Check the deliverable".into(),
        phase: GoalPhase::Checking,
        cause: GoalCause::Checking,
        reason: None,
        check_feedback: None,
        work_rounds_started: 1,
        proposal: Some(GoalCompletionProposal {
            outcome: "done".into(),
            verification: "tested".into(),
            deliverable: None,
        }),
        completion: None,
        requested_duration: None,
    };
    let execution = ExecutionController::new(None);
    let emitter = agent.event_emitter();
    let cancel = CancellationToken::new();
    let graceful = CancellationToken::new();
    let deliverable = Message::assistant("done");
    let verification = verify(
        &agent,
        &execution,
        &emitter,
        &goal,
        &deliverable,
        &cancel,
        &graceful,
    );
    tokio::pin!(verification);
    let first = tokio::select! {
        result = &mut verification => panic!("verifier ended before first call: {}", result.is_ok()),
        call = old_calls.recv() => call.unwrap(),
    };
    assert!(first.request.options.prompt_cache_breakpoint);
    let failure = ProviderFailure::retryable("retry this stream", Some(Duration::from_mins(1)));
    drop(first.events);
    first.finished.finish(CompletionOutcome {
        terminal: CompletionTerminal::Failed(failure),
        usage: None,
    });

    // Drive the first attempt into its retry wait; virtual time cannot reach the
    // 60-second retry while this one-second timer is pending.
    tokio::select! {
        result = &mut verification => panic!("verifier did not wait to retry: {}", result.is_ok()),
        () = tokio::time::sleep(Duration::from_secs(1)) => {},
    }
    assert_eq!(execution.snapshot().model_calls, 1);
    let (fresh, mut fresh_calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    registration.replace_factory(fresh.clone()).await.unwrap();

    let result = tokio::select! {
        result = &mut verification => result.unwrap(),
        call = fresh_calls.recv() => {
            let call = call.unwrap();
            panic!("replacement factory started with stale prompt_cache_breakpoint={}", call.request.options.prompt_cache_breakpoint);
        }
        () = tokio::time::sleep(Duration::from_mins(2)) => panic!("verifier retry stalled"),
    };
    let error = result.verdict.expect_err("stale snapshot must fail closed");
    assert!(error.to_string().contains("stale"), "{error}");
    assert_eq!(execution.snapshot().model_calls, 2);
    assert_eq!(old.starts.load(Ordering::SeqCst), 1);
    assert_eq!(fresh.starts.load(Ordering::SeqCst), 0);
    registration.retire().await.unwrap();
}

#[tokio::test]
async fn reasoning_verifier_keeps_the_model_output_allowance() {
    use mimir_provider::registry::ReasoningEffort;
    for (thinking, effort, short_cap) in [
        (true, ReasoningEffort::Max, false),
        (true, ReasoningEffort::Off, true),
        (false, ReasoningEffort::Max, true),
    ] {
        let catalog = ModelProviderCatalog::new();
        let (factory, mut calls) =
            ControlledFactory::with_thinking(ProviderCacheHintPolicy::disabled(), thinking);
        let registration = catalog.register("test", "provider", factory).await.unwrap();
        let agent = Agent::builder()
            .model_catalog(catalog)
            .model("provider/model")
            .reasoning_effort(effort)
            .build()
            .unwrap();
        let goal = GoalRecord {
            id: GoalId::new("verdict-allowance"),
            revision: 1,
            objective: "Check the deliverable".into(),
            phase: GoalPhase::Checking,
            cause: GoalCause::Checking,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: Some(GoalCompletionProposal {
                outcome: "done".into(),
                verification: "tested".into(),
                deliverable: None,
            }),
            completion: None,
            requested_duration: None,
        };
        let execution = ExecutionController::new(None);
        let emitter = agent.event_emitter();
        let cancel = CancellationToken::new();
        let graceful = CancellationToken::new();
        let deliverable = Message::assistant("done");
        let verification = verify(
            &agent,
            &execution,
            &emitter,
            &goal,
            &deliverable,
            &cancel,
            &graceful,
        );
        tokio::pin!(verification);
        let call = tokio::select! {
            result = &mut verification => panic!("verifier ended before its call: {}", result.is_ok()),
            call = calls.recv() => call.unwrap(),
        };
        let expected = if short_cap {
            VERIFIER_MAX_TOKENS.min(agent.model.max_tokens)
        } else {
            agent.model.max_tokens
        };
        assert!(agent.model.max_tokens > VERIFIER_MAX_TOKENS);
        assert_eq!(
            call.request.max_tokens, expected,
            "thinking={thinking} effort={effort:?}"
        );
        cancel.cancel();
        drop(call);
        let _ = verification.await;
        registration.retire().await.unwrap();
    }
}
