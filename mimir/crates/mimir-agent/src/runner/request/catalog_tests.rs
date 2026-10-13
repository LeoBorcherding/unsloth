//! Request construction and usage accounting across catalog retirement.

use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use mimir_memory::UsageJournal;
use mimir_provider::{
    CompletionOutcome, CompletionTerminal, ProviderCacheHintPolicy, catalog::ModelProviderCatalog,
};

use super::*;
use crate::catalog_test_support::ControlledFactory;

#[tokio::test]
async fn build_request_after_configured_provider_withdrawal_returns_error_without_panicking() {
    let catalog = ModelProviderCatalog::new();
    let (factory, _calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let registration = catalog
        .register("test", "provider", factory.clone())
        .await
        .unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    registration.retire().await.unwrap();

    let result = build_completion_request_with_prompt_context(
        &agent,
        vec![Message::user("withdrawn provider")],
        Vec::new(),
        SessionMode::Build,
        &ExecutionController::new(None),
        agent.prompt_context.snapshot(),
    );
    let error = result
        .err()
        .expect("withdrawn configured model must return Err, not panic");
    assert!(matches!(error, MimirError::Provider(_)));
    assert!(error.to_string().contains("provider/model"));
    assert_eq!(factory.starts.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn request_resolution_preserves_metadata_pin_but_rejects_factory_replacement() {
    let catalog = ModelProviderCatalog::new();
    let (factory, _calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let registration = catalog
        .register("test", "provider", factory.clone())
        .await
        .unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("provider/model")
        .build()
        .unwrap();
    let original = agent.model_selection("provider/model").unwrap();
    let mut changed = original.model.clone();
    changed.context_window = Some(65536);
    registration.replace_models(vec![changed]).unwrap();
    assert_eq!(agent.model_selection("provider/model").unwrap(), original);
    let request = || {
        build_completion_request_with_prompt_context(
            &agent,
            vec![Message::user("original execution snapshot")],
            Vec::new(),
            SessionMode::Build,
            &ExecutionController::new(None),
            agent.prompt_context.snapshot(),
        )
    };
    assert!(
        request().is_ok(),
        "metadata-only publication must preserve running request construction"
    );
    let (replacement, _replacement_calls) =
        ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    registration
        .replace_factory(replacement.clone())
        .await
        .unwrap();
    let error = request()
        .err()
        .expect("a genuine executable replacement must fail during request resolution");
    assert!(error.to_string().contains("stale"));
    assert_eq!(factory.starts.load(Ordering::SeqCst), 0);
    assert_eq!(replacement.starts.load(Ordering::SeqCst), 0);
    registration.retire().await.unwrap();
}

#[expect(
    clippy::too_many_lines,
    reason = "retirement, usage, and terminal-failure assertions form one end-to-end regression"
)]
#[tokio::test]
async fn collect_stream_retirement_preserves_observed_usage_and_original_terminal_error() {
    let temp = tempfile::tempdir().unwrap();
    let journal = Arc::new(UsageJournal::new(temp.path().join("usage.jsonl")));
    let catalog = ModelProviderCatalog::new();
    let (factory, mut calls) = ControlledFactory::new(ProviderCacheHintPolicy::disabled());
    let registration = catalog.register("test", "provider", factory).await.unwrap();
    let agent = Agent::builder()
        .model_catalog(catalog.clone())
        .model("provider/model")
        .shared_usage_journal(journal.clone())
        .build()
        .unwrap();
    let selection = agent.model_selection("provider/model").unwrap();
    let context = agent
        .provider_call_context("usage-retirement".into(), None, CancellationToken::new())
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
    let usage = Usage {
        input_tokens: 31,
        output_tokens: 7,
        total_tokens: 38,
        ..Usage::default()
    };
    call.events
        .send(ProviderStreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(usage.clone()),
        })
        .await
        .unwrap();
    call.events
        .send(ProviderStreamEvent::TextDelta {
            index: 0,
            text: "usage-observed-barrier".into(),
        })
        .await
        .unwrap();

    let event_tx = agent.event_emitter().new_activity();
    let (observations, mut observed) = mpsc::unbounded_channel();
    let _observer = agent.observe_stream(&event_tx.activity_id(), observations);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let tools = agent.tools.snapshot();
    let collection = collect_stream_response(
        &agent,
        stream,
        StreamAccumulator::new(),
        StreamRequestContext {
            event_tx: &event_tx,
            tool_snapshot: &tools,
            control_rx: &mut control_rx,
            grant: None,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: &selection.id,
            provider_id: &selection.provider_id,
            usage_source: mimir_memory::UsageSource::Main,
        },
    );
    tokio::pin!(collection);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            tokio::select! {
                result = &mut collection => panic!("collection ended before retirement: {result:?}"),
                event = observed.recv() => {
                    if matches!(event, Some(SessionEvent::Stream(crate::events::StreamEvent::TextDelta { text, .. })) if text == "usage-observed-barrier") {
                        break;
                    }
                }
            }
        }
    }).await.expect("collector must observe usage before retirement");

    let retirement = tokio::spawn(registration.retire());
    tokio::time::timeout(Duration::from_secs(5), call.cancellation.cancelled())
        .await
        .unwrap();
    assert!(catalog.model("provider/model").is_none());
    drop(call.events);
    call.finished.finish(CompletionOutcome {
        terminal: CompletionTerminal::Cancelled,
        usage: Some(usage.clone()),
    });
    tokio::time::timeout(Duration::from_secs(5), retirement)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), collection)
        .await
        .unwrap()
        .unwrap_err();
    assert_retired_attempt(&agent, &journal, &usage, error).await;
}

async fn assert_retired_attempt(
    agent: &Agent,
    journal: &UsageJournal,
    usage: &Usage,
    error: ModelAttemptError,
) {
    match error {
        ModelAttemptError::Failed {
            error: MimirError::ProviderStream { failure },
            semantic_output,
        } => {
            assert_eq!(
                failure,
                ProviderFailure::fatal("provider request was cancelled", None)
            );
            assert!(semantic_output);
        }
        other => panic!("retirement must not replace the original stream outcome: {other:?}"),
    }
    assert_eq!(&agent.usage(), usage);
    let records = journal.load().await.unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].provider, "provider");
    assert_eq!(records[0].model, "model");
    assert_eq!(records[0].source, mimir_memory::UsageSource::Main);
    assert_eq!(&records[0].usage, usage);
}
