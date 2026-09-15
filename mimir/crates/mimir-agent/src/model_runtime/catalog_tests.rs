//! Dropping an adapted stream cancels quiet providers at either stream phase.

use std::time::Duration;

use mimir_provider::{CompletionOutcome, CompletionTerminal, ProviderCacheHintPolicy};
use mimir_types::{FailureDiagnostic, StopReason};

use super::*;
use crate::{Agent, catalog_test_support::ControlledFactory};

async fn assert_drop_cancels_and_drains(event_eof: bool) {
    let catalog = ModelProviderCatalog::new();
    let (factory, mut calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let registration = catalog.register("test", "provider", factory).await.unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    let selection = agent.model_selection("provider/model").unwrap();
    let context = agent
        .provider_call_context(
            "drop-test".into(),
            None,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
    let mut stream = agent
        .model_runtime
        .complete_exact(
            &selection,
            CompletionRequest::new(selection.id.clone()),
            context,
        )
        .await
        .unwrap();
    let call = calls.recv().await.unwrap();
    let events = if event_eof {
        drop(call.events);
        None
    } else {
        Some(call.events)
    };

    // EOF has no terminal meaning while the independent completion is still live.
    if event_eof {
        assert!(stream.recv().await.is_none());
        assert!(
            tokio::time::timeout(Duration::from_millis(10), stream.finish())
                .await
                .is_err()
        );
    } else {
        assert!(
            tokio::time::timeout(Duration::from_millis(10), stream.recv())
                .await
                .is_err()
        );
    }
    drop(stream);
    tokio::time::timeout(Duration::from_secs(1), call.cancellation.cancelled())
        .await
        .expect("dropping the consumer must cancel without another provider event");
    if let Some(events) = events {
        tokio::time::timeout(Duration::from_secs(1), events.closed())
            .await
            .expect("provider event receiver must close");
    }

    let retirement = registration.retire();
    tokio::pin!(retirement);
    assert!(
        futures::poll!(&mut retirement).is_pending(),
        "retirement must await provider cleanup"
    );
    call.finished
        .finish(CompletionOutcome::end(StopReason::EndTurn, None));
    tokio::time::timeout(Duration::from_secs(1), retirement)
        .await
        .expect("provider lease must drain after its outcome")
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn drop_adapted_stream_before_event_eof_cancels_and_drains_quiet_provider() {
    assert_drop_cancels_and_drains(false).await;
}

#[tokio::test(start_paused = true)]
async fn drop_adapted_stream_after_event_eof_cancels_and_drains_quiet_outcome() {
    assert_drop_cancels_and_drains(true).await;
}

#[tokio::test]
async fn outcome_only_stop_reason_is_authoritative() {
    let catalog = ModelProviderCatalog::new();
    let (factory, mut calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let _registration = catalog.register("test", "provider", factory).await.unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    let selection = agent.model_selection("provider/model").unwrap();
    let context = agent
        .provider_call_context(
            "outcome-test".into(),
            None,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
    let stream = agent
        .model_runtime
        .complete_exact(
            &selection,
            CompletionRequest::new(selection.id.clone()),
            context,
        )
        .await
        .unwrap();
    let call = calls.recv().await.unwrap();
    drop(call.events);
    call.finished.finish(CompletionOutcome::end(
        StopReason::MaxTokens,
        Some(mimir_types::Usage {
            input_tokens: 7,
            output_tokens: 3,
            total_tokens: 10,
            ..mimir_types::Usage::default()
        }),
    ));

    let response = stream.collect().await.unwrap();
    assert_eq!(response.stop_reason, StopReason::MaxTokens);

    assert_eq!(response.usage.input_tokens, 7);
    assert_eq!(response.usage.output_tokens, 3);
    assert_eq!(
        response
            .message
            .metadata()
            .and_then(|metadata| metadata.stop_reason.clone()),
        Some(StopReason::MaxTokens)
    );
}

#[tokio::test]
async fn adapted_deadline_retains_timeout_diagnostic() {
    let catalog = ModelProviderCatalog::new();
    let (factory, mut calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let _registration = catalog.register("test", "provider", factory).await.unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    let selection = agent.model_selection("provider/model").unwrap();
    let context = agent
        .provider_call_context(
            "deadline-test".into(),
            None,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
    let stream = agent
        .model_runtime
        .complete_exact(
            &selection,
            CompletionRequest::new(selection.id.clone()),
            context,
        )
        .await
        .unwrap();
    let call = calls.recv().await.unwrap();
    drop(call.events);
    call.finished.finish(CompletionOutcome {
        terminal: CompletionTerminal::Deadline,
        usage: None,
    });
    let error = stream
        .collect()
        .await
        .expect_err("deadline completion must fail collection");
    assert_eq!(FailureDiagnostic::from(&error), FailureDiagnostic::Timeout);
}
