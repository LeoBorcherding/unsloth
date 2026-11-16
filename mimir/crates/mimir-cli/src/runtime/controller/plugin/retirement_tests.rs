use super::super::SessionController;
use super::*;
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, UseGate};
use std::sync::Mutex;
use tokio_util::sync::CancellationToken;

struct Fixture {
    temp: tempfile::TempDir,
    runtime: RuntimeHost,
    session: Arc<dyn PluginSession>,
    live: Arc<SessionController>,
    id: String,
}
impl Fixture {
    async fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            SessionFrontend::Headless,
        );
        let session = runtime
            .create(
                temp.path().display().to_string(),
                api::ConfigurationChange {
                    preserve_thinking: None,
                    provider: None,
                    model: None,
                    reasoning: None,
                    mode: None,
                },
                Some(true),
            )
            .await
            .unwrap();
        let id = session.state().await.unwrap().info.id;
        let live = runtime.sessions.current(&id).unwrap().upgrade().unwrap();
        Self {
            temp,
            runtime,
            session,
            live,
            id,
        }
    }
    fn idle(&self) -> u64 {
        let status = self.session.quiescence().unwrap();
        assert!(
            status.quiescent,
            "native fixture should be idle: {status:?}"
        );
        status.epoch
    }
    async fn refused(&self, epoch: u64) {
        let result = self.session.close_if_quiescent(epoch).await.unwrap();
        assert!(!result.released && !result.lease_released);
        assert!(self.runtime.sessions.current(&self.id).is_ok());
    }
    async fn close(self) {
        let result = self.session.close_if_quiescent(self.idle()).await.unwrap();
        assert!(result.released && result.lease_released);
        self.runtime.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn native_admission_pulses_invalidate_even_two_idle_reads() {
    let fixture = Fixture::new().await;
    let initial = fixture.idle();
    let request = fixture.live.acquire_prompt().unwrap();
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    drop(request);
    let after_request = fixture.idle();
    assert!(after_request > initial);
    fixture.refused(initial).await;

    // This complete command happens entirely between eligibility checks.
    drop(fixture.live.begin_command_activity().unwrap());
    let after_command = fixture.idle();
    assert!(after_command > after_request);
    fixture.refused(after_request).await;

    let boundary = fixture.live.host_operation.lock().await;
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(after_command).await;
    drop(boundary);
    let after_host_work = fixture.idle();
    assert!(after_host_work > after_command);
    fixture.refused(after_command).await;
    fixture.close().await;
}

#[tokio::test]
async fn queued_inputs_questions_configuration_and_cancellation_are_not_idle() {
    let fixture = Fixture::new().await;
    let initial = fixture.idle();
    fixture
        .live
        .follow_ups
        .push(crate::session::QueuedFollowUp::new(
            "queued".into(),
            mimir_agent::RunInput::new("not yet started").with_prompt_command_id("queued"),
        ));
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    fixture.live.follow_ups.drain();
    assert!(fixture.idle() > initial);

    let state = fixture.live.tool_runtime.state();
    let initial = fixture.idle();
    let question = state.begin_ask_user(Vec::new()).unwrap();
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    drop(question);
    assert!(fixture.idle() > initial);

    let initial = fixture.idle();
    let configuring = fixture.live.begin_extension_application().unwrap();
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    drop(configuring);
    assert!(fixture.idle() > initial);
    let initial = fixture.idle();
    let root = fixture.live.acquire_prompt().unwrap();
    let cancellation = fixture.live.begin_user_cancel().unwrap();
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    drop(root);
    // Settling cancellation itself remains busy after its root has ended.
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    cancellation.settle().await.unwrap();
    assert!(fixture.idle() > initial);
    fixture.close().await;
}

#[tokio::test]
async fn retirement_reports_remaining_owners_and_reopen_preserves_identity_and_history() {
    let fixture = Fixture::new().await;
    let second = fixture
        .runtime
        .open(fixture.id.clone(), Some(true))
        .await
        .unwrap();
    let epoch = fixture.idle();
    let result = fixture.session.close_if_quiescent(epoch).await.unwrap();
    assert!(result.released && !result.lease_released);
    assert!(fixture.live.lease.lock().unwrap().is_some());
    assert!(fixture.session.quiescence().is_err());
    let status = second.quiescence().unwrap();
    let result = second.close_if_quiescent(status.epoch).await.unwrap();
    assert!(result.released && result.lease_released);
    assert!(fixture.live.lease.lock().unwrap().is_none());
    assert!(fixture.runtime.sessions.current(&fixture.id).is_err());
    let reopened = fixture
        .runtime
        .open(fixture.id.clone(), Some(true))
        .await
        .unwrap();
    let state = reopened.state().await.unwrap();
    assert_eq!(state.info.id, fixture.id);
    assert_eq!(PathBuf::from(state.info.cwd), fixture.temp.path());
    assert!(state.active_request.is_none());
    assert!(reopened.quiescence().unwrap().quiescent);
    reopened.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

struct GateCapture(Arc<Mutex<Option<UseGate>>>);
#[async_trait]
impl Component for GateCapture {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.0.lock().unwrap() = Some(scope.use_gate().await?);
        Ok(())
    }
}

#[tokio::test]
async fn plugin_uses_are_native_busy_and_inter_poll_callback_pulses_change_epoch() {
    let fixture = Fixture::new().await;
    let captured = Arc::new(Mutex::new(None));
    fixture
        .live
        .composition
        .mount(Arc::new(GateCapture(captured.clone())))
        .await
        .unwrap();
    let gate = captured.lock().unwrap().clone().unwrap();
    let initial = fixture.idle();
    let callback = gate.acquire().unwrap();
    assert!(!fixture.session.quiescence().unwrap().quiescent);
    fixture.refused(initial).await;
    drop(callback);
    let after = fixture.idle();
    assert!(after > initial);
    fixture.refused(initial).await;
    drop(gate.acquire().unwrap());
    assert!(fixture.idle() > after);
    fixture.close().await;
    assert!(gate.acquire().is_err());
}

struct CleanupBarrier {
    entered: Arc<tokio::sync::Notify>,
    release: CancellationToken,
}
#[async_trait]
impl Component for CleanupBarrier {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let entered = self.entered.clone();
        let release = self.release.clone();
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok(mimir_runtime::AppliedEffect::new((), move || async move {
                    entered.notify_one();
                    release.cancelled().await;
                    Ok(())
                }))
            }))
            .await?;
        Ok(())
    }
}

#[tokio::test]
async fn explicit_release_waits_for_cleanup_despite_borrowed_access() {
    let fixture = Fixture::new().await;
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = CancellationToken::new();
    fixture
        .live
        .composition
        .mount(Arc::new(CleanupBarrier {
            entered: entered.clone(),
            release: release.clone(),
        }))
        .await
        .unwrap();
    let borrowed = fixture.session.clone();
    let mut close = Box::pin(fixture.session.clone().release());
    assert!(
        futures::poll!(close.as_mut()).is_pending(),
        "owning close must await native cleanup even with borrowed access"
    );
    tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    assert!(fixture.live.lease.lock().unwrap().is_some());
    assert!(matches!(borrowed.state().await, Err(SessionError::Closed)));
    let mut repeated = Box::pin(borrowed.clone().release());
    assert!(futures::poll!(repeated.as_mut()).is_pending());
    release.cancel();
    let (first, second) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        futures::join!(close, repeated)
    })
    .await
    .unwrap();
    first.unwrap();
    second.unwrap();
    assert!(fixture.live.lease.lock().unwrap().is_none());
    assert!(fixture.live.host.lock().await.is_none());
    assert!(fixture.runtime.sessions.current(&fixture.id).is_err());
    borrowed.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn explicit_failed_release_retains_error_for_queued_and_later_calls() {
    let fixture = Fixture::new().await;
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = CancellationToken::new();
    fixture
        .live
        .composition
        .mount(Arc::new(CleanupBarrier {
            entered: entered.clone(),
            release: release.clone(),
        }))
        .await
        .unwrap();
    let session = fixture.session.clone();
    let close = tokio::spawn(async move { session.release().await });
    entered.notified().await;
    assert!(fixture.live.lease.lock().unwrap().is_some());
    let mut repeated = Box::pin(fixture.session.clone().release());
    assert!(futures::poll!(repeated.as_mut()).is_pending());
    tokio::time::advance(std::time::Duration::from_secs(31)).await;
    let error = close.await.unwrap().unwrap_err();
    assert!(fixture.live.lease.lock().unwrap().is_some());
    assert_eq!(repeated.await, Err(error.clone()));
    assert!(fixture.live.lease.lock().unwrap().is_some());
    assert!(fixture.live.host.lock().await.is_some());
    assert!(fixture.runtime.sessions.reserve(&fixture.id).is_err());
    assert_eq!(fixture.session.clone().release().await, Err(error.clone()));
    release.cancel();
    assert_eq!(fixture.session.clone().release().await, Err(error.clone()));
    assert!(fixture.live.lease.lock().unwrap().is_some());
    fixture.runtime.shutdown().await.unwrap();
    assert!(fixture.live.lease.lock().unwrap().is_none());
    assert!(fixture.live.host.lock().await.is_none());
    assert_eq!(fixture.session.clone().release().await, Err(error));
}

#[tokio::test(start_paused = true)]
async fn genuine_native_cleanup_timeout_retains_owner_and_lease_then_retries_same_retirement() {
    let fixture = Fixture::new().await;
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = CancellationToken::new();
    fixture
        .live
        .composition
        .mount(Arc::new(CleanupBarrier {
            entered: entered.clone(),
            release: release.clone(),
        }))
        .await
        .unwrap();
    let epoch = fixture.idle();
    let session = fixture.session.clone();
    let close = tokio::spawn(async move { session.close_if_quiescent(epoch).await });
    entered.notified().await;
    assert!(fixture.live.lease.lock().unwrap().is_some());
    assert!(fixture.runtime.sessions.get(&fixture.id).is_none());
    assert!(fixture.runtime.sessions.reserve(&fixture.id).is_err());
    tokio::time::advance(std::time::Duration::from_secs(31)).await;
    assert!(matches!(close.await.unwrap(), Err(SessionError::Failed(_))));
    assert!(
        fixture.live.lease.lock().unwrap().is_some(),
        "failed cleanup must not drop the real OS lease"
    );
    assert!(fixture.live.host.lock().await.is_some());
    assert!(fixture.runtime.sessions.reserve(&fixture.id).is_err());
    assert!(
        fixture.live.acquire_prompt().is_err(),
        "retry-only incarnation cannot admit new work"
    );
    release.cancel();
    let result = fixture.session.close_if_quiescent(epoch).await.unwrap();
    assert!(result.released && result.lease_released);
    assert!(fixture.live.lease.lock().unwrap().is_none());
    assert!(fixture.live.host.lock().await.is_none());
    let reopened = fixture
        .runtime
        .open(fixture.id.clone(), Some(true))
        .await
        .unwrap();
    assert!(reopened.quiescence().unwrap().quiescent);
    reopened.release().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn ambient_attachment_cannot_retire_an_owner() {
    let fixture = Fixture::new().await;
    let ambient = fixture.runtime.current(&fixture.id).unwrap();
    assert!(matches!(
        ambient.close_if_quiescent(fixture.idle()).await,
        Err(SessionError::Invalid(_))
    ));
    fixture.close().await;
}
