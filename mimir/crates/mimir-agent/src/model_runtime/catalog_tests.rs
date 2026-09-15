//! Dropping an adapted stream cancels quiet providers at either stream phase.

use std::time::Duration;

use mimir_provider::ProviderCacheHintPolicy;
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

    // Give the adapter time to reach its quiet receive/outcome wait. Event EOF
    // alone must not close the adapted stream while the outcome is still live.
    assert!(
        tokio::time::timeout(Duration::from_millis(10), stream.recv())
            .await
            .is_err()
    );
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
        .send(Ok(ProviderTerminal::End(StopReason::EndTurn)))
        .unwrap();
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
    drop(call.events);
    call.finished.send(Ok(ProviderTerminal::Deadline)).unwrap();
    let Some(StreamEvent::Error { failure }) =
        tokio::time::timeout(Duration::from_secs(1), stream.recv())
            .await
            .unwrap()
    else {
        panic!("deadline must produce a classified error");
    };
    assert!(!failure.is_retryable());
    assert_eq!(
        FailureDiagnostic::from(&MimirError::ProviderStream { failure }),
        FailureDiagnostic::Timeout
    );
}
