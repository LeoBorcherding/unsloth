//! Review retries must retain the catalog snapshot used to build their request.

use std::{sync::atomic::Ordering, time::Duration};

use mimir_provider::{
    CompletionOutcome, CompletionTerminal, ProviderCacheHintPolicy, catalog::ModelProviderCatalog,
};
use mimir_types::{GoalCause, GoalId, GoalPhase, GoalRecord, GoalRequirement, ProviderFailure};

use super::*;
use crate::catalog_test_support::ControlledFactory;

fn review_request(id: &str) -> GoalReviewRequest {
    GoalReviewRequest {
        goal: GoalRecord {
            id: GoalId::new(id),
            revision: 1,
            objective: "Ship the change".into(),
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 1,
            completion: None,
            done_when: Vec::new(),
            max_rounds: None,
            started_at: "2026-09-28T10:00:00Z".into(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        },
        checklist: vec![GoalRequirement {
            requirement: "done".into(),
            evidence: "tested".into(),
        }],
        limitations: None,
        reply: tokio::sync::oneshot::channel().0,
    }
}

#[tokio::test(start_paused = true)]
async fn review_retry_rejects_replacement_factory_with_stale_request_options() {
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
    let request = review_request("retry-snapshot");
    let execution = ExecutionController::new(None);
    let emitter = agent.event_emitter();
    let cancel = CancellationToken::new();
    let pending = review(&agent, &execution, &emitter, &request, &cancel);
    tokio::pin!(pending);
    let first = tokio::select! {
        result = &mut pending => panic!("review ended before first call: {}", result.is_ok()),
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
        result = &mut pending => panic!("review did not wait to retry: {}", result.is_ok()),
        () = tokio::time::sleep(Duration::from_secs(1)) => {},
    }
    assert_eq!(execution.snapshot().model_calls, 1);
    let (fresh, mut fresh_calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    registration.replace_factory(fresh.clone()).await.unwrap();

    let result = tokio::select! {
        result = &mut pending => result,
        call = fresh_calls.recv() => {
            let call = call.unwrap();
            panic!("replacement factory started with stale prompt_cache_breakpoint={}", call.request.options.prompt_cache_breakpoint);
        }
        () = tokio::time::sleep(Duration::from_mins(2)) => panic!("review retry stalled"),
    };
    let error = result.expect_err("stale snapshot must fail closed");
    assert!(error.to_string().contains("stale"), "{error}");
    assert_eq!(execution.snapshot().model_calls, 2);
    assert_eq!(old.starts.load(Ordering::SeqCst), 1);
    assert_eq!(fresh.starts.load(Ordering::SeqCst), 0);
    registration.retire().await.unwrap();
}

#[tokio::test]
async fn reasoning_review_keeps_the_model_output_allowance() {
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
        let request = review_request("verdict-allowance");
        let execution = ExecutionController::new(None);
        let emitter = agent.event_emitter();
        let cancel = CancellationToken::new();
        let pending = review(&agent, &execution, &emitter, &request, &cancel);
        tokio::pin!(pending);
        let call = tokio::select! {
            result = &mut pending => panic!("review ended before its call: {}", result.is_ok()),
            call = calls.recv() => call.unwrap(),
        };
        let expected = if short_cap {
            REVIEW_MAX_TOKENS.min(agent.model.max_tokens)
        } else {
            agent.model.max_tokens
        };
        assert!(agent.model.max_tokens > REVIEW_MAX_TOKENS);
        assert_eq!(
            call.request.max_tokens, expected,
            "thinking={thinking} effort={effort:?}"
        );
        cancel.cancel();
        drop(call);
        let _ = pending.await;
        registration.retire().await.unwrap();
    }
}
