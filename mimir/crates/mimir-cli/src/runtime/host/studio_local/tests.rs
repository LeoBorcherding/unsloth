use super::*;

fn studio() -> StudioLocal {
    StudioLocal::new(
        "http://127.0.0.1:1",
        "private-test-key".into(),
        uuid::Uuid::new_v4().to_string(),
    )
    .unwrap()
}
fn operation(request: &str) -> Protection {
    Protection {
        operation_id: uuid::Uuid::new_v4().to_string(),
        model_id: "stable-model".into(),
        api_model: "studio/actual".into(),
        protected: true,
        request_id: request.into(),
        inferences: Arc::new(Mutex::new(Inferences {
            accepting: true,
            ..Default::default()
        })),
    }
}
#[test]
fn studio_local_setup_rejects_non_loopback_origins_and_secrets_are_not_debugged() {
    for origin in [
        "http://example.com",
        "http://localhost:8000",
        "http://10.0.0.1:8000",
        "https://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1/path",
        "http://user:pass@127.0.0.1",
        "http://127.0.0.1?key=secret",
    ] {
        assert!(
            StudioLocal::new(
                origin,
                "private-test-key".into(),
                uuid::Uuid::new_v4().to_string()
            )
            .is_err(),
            "{origin}"
        );
    }
    for origin in ["http://127.0.0.1:8000", "http://[::1]:8000"] {
        assert!(
            StudioLocal::new(
                origin,
                "private-test-key".into(),
                uuid::Uuid::new_v4().to_string(),
            )
            .is_ok()
        );
    }
    assert!(!format!("{:?}", studio()).contains("private-test-key"));
}
#[tokio::test(start_paused = true)]
async fn studio_local_unclean_transport_retains_exact_owner_and_independent_users() {
    let studio = studio();
    let first = operation("first");
    let second = operation("second");
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    let cancel = tokio_util::sync::CancellationToken::new();
    let (stream, completion) = CompletionStream::pending(receiver, cancel.clone());
    first
        .inferences
        .lock()
        .unwrap()
        .transports
        .push((cancel.clone(), stream.settlement().unwrap()));
    studio
        .0
        .operations
        .lock()
        .unwrap()
        .insert("conversation-one".into(), first.clone());
    studio
        .0
        .operations
        .lock()
        .unwrap()
        .insert("conversation-two".into(), second.clone());
    let error = studio.release("conversation-one").await.unwrap_err();
    assert!(error.contains("inference cleanup did not settle"));
    assert!(cancel.is_cancelled());
    assert_eq!(
        studio.protection("conversation-one").unwrap().operation_id,
        first.operation_id
    );
    assert_eq!(
        studio.protection("conversation-two").unwrap().operation_id,
        second.operation_id
    );
    assert!(!first.inferences.lock().unwrap().accepting);
    assert!(second.inferences.lock().unwrap().accepting);
    completion.finish(mimir_provider::CompletionOutcome {
        terminal: mimir_provider::CompletionTerminal::Cancelled,
        usage: None,
    });
    studio.settle_inferences(&first).await.unwrap();
    drop(sender);
    drop(stream);
}
#[tokio::test]
async fn studio_local_retired_agent_failure_is_not_request_cleanup() {
    let directory = tempfile::tempdir().unwrap();
    let config = crate::session::SessionConfig::with_id(directory.path(), "retired-studio");
    let mut host = super::super::SessionHost::for_test(config);
    let old = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .unwrap(),
    );
    host.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);
    assert!(!host.retire_agent_generation(old).await);
    let error = host.settle_local_request_producers().await.unwrap_err();
    assert!(error.contains("Retired native agent cleanup did not settle"));
    assert_eq!(host.retired_agent_generation_count(), 1);
    host.settle_local_request_producers().await.unwrap();
    assert_eq!(host.retired_agent_generation_count(), 0);
    host.shutdown().await;
}
